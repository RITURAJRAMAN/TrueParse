"""Recover missing CID Unicode from identical, locally embedded TrueType glyphs.

This operates at pdfminer's font boundary, before word segmentation. It never
guesses Unicode from a glyph ID, a font name, or the surrounding document text.
"""

import hashlib
import logging
from contextlib import ExitStack
from io import BytesIO

from fontTools.ttLib import TTFont, TTLibError
from pdfminer.pdffont import PDFUnicodeNotDefined
from pdfminer.pdfinterp import PDFResourceManager
from pdfminer.pdftypes import resolve1
from pdfminer.psparser import literal_name

logger = logging.getLogger(__name__)


def glyph_signature(font, name, ancestors=()):
    """Include referenced outlines, not just composite glyph instructions."""
    if name in ancestors or len(ancestors) >= 16:
        raise ValueError("Cyclic or excessively nested composite glyph")
    glyph = font["glyf"][name]
    digest = hashlib.sha256(glyph.compile(font["glyf"]))
    digest.update(repr(font["hmtx"].metrics[name]).encode("ascii"))
    if glyph.isComposite():
        for component in glyph.components:
            digest.update(glyph_signature(font, component.glyphName, (*ancestors, name)))
    return digest.digest()


class EmbeddedFontManager(PDFResourceManager):
    """Document-scoped font decoding; no global or installed-library patches."""

    def __init__(self):
        super().__init__()
        self._stack = ExitStack()
        self._programs = {}
        self._donors = {}
        self._wrapped = set()
        self._matches = {}
        self._bytes = 0
        self.page_number = 0
        self.recoveries = {}

    def close(self):
        self._stack.close()

    def register_page(self, page):
        self.page_number = page.page_number
        self._donors = {}
        # Register before interpreting any text, independent of font draw order.
        pending = [page.page_obj.resources]
        seen = set()
        while pending and len(seen) < 256:
            resources = resolve1(pending.pop())
            if not isinstance(resources, dict) or id(resources) in seen:
                continue
            seen.add(id(resources))
            fonts = resolve1(resources.get("Font", {}))
            for reference in fonts.values() if isinstance(fonts, dict) else ():
                spec = resolve1(reference)
                if not isinstance(spec, dict):
                    continue
                descendants = resolve1(spec.get("DescendantFonts", []))
                if descendants:
                    spec = resolve1(descendants[0])
                descriptor = resolve1(spec.get("FontDescriptor", {}))
                if not isinstance(descriptor, dict):
                    continue
                name = literal_name(descriptor.get("FontName"))
                stream = resolve1(descriptor.get("FontFile2"))
                if stream is not None:
                    self._donors.setdefault(name, {})[id(stream)] = stream
            objects = resolve1(resources.get("XObject", {}))
            for reference in objects.values() if isinstance(objects, dict) else ():
                obj = resolve1(reference)
                if hasattr(obj, "get") and obj.get("Resources") is not None:
                    pending.append(obj.get("Resources"))
        # A new page may introduce a donor for an already cached font.
        self._matches.clear()

    def _program(self, stream):
        key = id(stream)
        if key not in self._programs:
            self._programs[key] = None
            if self._bytes >= 128 * 1024 * 1024:
                return None
            try:
                data = stream.get_data()
                self._bytes += len(data)
                if len(data) > 16 * 1024 * 1024:
                    return None
                font = self._stack.enter_context(TTFont(BytesIO(data), lazy=True))
                if not all(tag in font for tag in ("glyf", "head", "hmtx")):
                    return None
                self._programs[key] = (font, hashlib.sha256(data).hexdigest())
            except (TTLibError, KeyError, ValueError, EOFError):
                logger.debug("Unusable embedded Unicode donor", exc_info=True)
        return self._programs[key]

    def _recover(self, descriptor, cid):
        stream = resolve1(descriptor.get("FontFile2"))
        if stream is None:
            return None
        key = (id(stream), cid)
        if key in self._matches:
            return self._matches[key]
        self._matches[key] = None
        source = self._program(stream)
        if source is None:
            return None
        font, source_hash = source
        order = font.getGlyphOrder()
        if not 0 <= cid < len(order):
            return None
        outline = glyph_signature(font, order[cid])
        metrics = font["hmtx"].metrics[order[cid]]
        identity = (font["head"].unitsPerEm, font["head"].fontRevision)
        name = literal_name(descriptor.get("FontName"))
        candidates = {}
        for donor_stream in self._donors.get(name, {}).values():
            donor = self._program(donor_stream)
            if donor is None:
                continue
            other, donor_hash = donor
            other_order = other.getGlyphOrder()
            if identity != (other["head"].unitsPerEm, other["head"].fontRevision):
                continue
            if cid >= len(other_order):
                continue
            if (
                glyph_signature(other, other_order[cid]) != outline
                or other["hmtx"].metrics[other_order[cid]] != metrics
            ):
                continue
            for code, glyph_name in (other.getBestCmap() or {}).items():
                if glyph_name == other_order[cid] and 0 <= code <= 0x10FFFF:
                    character = chr(code)
                    if character.isprintable() or character in (" ", "\u00a0"):
                        candidates.setdefault(character, donor_hash)
        # Space/NBSP aliases have the same token boundary. Other ambiguity is
        # not resolvable from outlines and must not silently choose a character.
        if candidates and set(candidates) <= {" ", "\u00a0"}:
            candidates = {" ": next(iter(candidates.values()))}
        if len(candidates) == 1:
            character, donor_hash = next(iter(candidates.items()))
            self._matches[key] = {
                "font_name": name,
                "cid": cid,
                "unicode": character,
                "source_font_sha256": source_hash,
                "donor_font_sha256": donor_hash,
                "glyph_sha256": outline.hex(),
            }
        return self._matches[key]

    def get_font(self, objid, spec):
        font = super().get_font(objid, spec)
        if (
            id(font) in self._wrapped
            or literal_name(spec.get("Subtype")) != "CIDFontType2"
            or literal_name(resolve1(spec.get("Encoding"))) != "Identity-H"
            or literal_name(resolve1(spec.get("CIDToGIDMap"))) != "Identity"
        ):
            return font
        self._wrapped.add(id(font))
        descriptor = resolve1(spec.get("FontDescriptor", {}))
        original = font.to_unichr

        def decode(cid):
            try:
                return original(cid)
            except PDFUnicodeNotDefined:
                try:
                    evidence = self._recover(descriptor, cid)
                except (TTLibError, KeyError, ValueError, EOFError, IndexError):
                    logger.debug("Embedded glyph recovery unavailable", exc_info=True)
                    evidence = None
                if evidence is None:
                    raise
                self.recoveries[(self.page_number, id(font), cid)] = {
                    "page_number": self.page_number,
                    **evidence,
                }
                return evidence["unicode"]

        font.to_unichr = decode
        return font
