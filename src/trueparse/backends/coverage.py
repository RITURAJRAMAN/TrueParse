"""Conservative omission diagnostics; these do not rewrite recognition output."""

import re
import unicodedata
from html import unescape

COMMON = frozenset(
    {
        "their",
        "there",
        "these",
        "those",
        "which",
        "where",
        "would",
        "could",
        "should",
        "through",
        "within",
        "other",
        "about",
        "being",
        "under",
    }
)


def significant_words(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"<[^>]*>", " ", text)
    return {
        word
        for word in re.findall(
            r"[^\W\d_]{5,}", unicodedata.normalize("NFKC", unescape(text)).casefold()
        )
        if word not in COMMON
    }


def suspected_omissions(native_page, recognized_markdown):
    if native_page.status == "failed" or any(
        issue.code == "CROPBOX_NOT_APPLIED" for issue in native_page.issues
    ):
        return []
    recognized = significant_words(recognized_markdown)
    findings = []
    for block in native_page.content_blocks:
        if "(cid:" in block.display_text:
            continue
        words = significant_words(block.display_text)
        if len(words) < 12:
            continue
        recall = len(words & recognized) / len(words)
        if recall < 0.6:
            findings.append(
                {
                    "kind": "suspected_omission",
                    "source_block_id": block.id,
                    "bbox": list(block.bbox),
                    "native_text": block.display_text,
                    "distinct_word_coverage": round(recall, 4),
                    "missing_terms": sorted(words - recognized),
                }
            )
    return findings
