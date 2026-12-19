"""Record text rendering modes while pdfminer interprets a native page."""

from pdfminer.pdfinterp import PDFPageInterpreter
from pdfplumber.page import PDFPageAggregatorWithMarkedContent


class VisibilityAggregator(PDFPageAggregatorWithMarkedContent):
    hidden_glyphs = 0

    def render_string(self, textstate, seq, ncs, graphicstate):
        previous = getattr(self, "_draws_text", True)
        self._draws_text = textstate.render not in (3, 7)
        try:
            return super().render_string(textstate, seq, ncs, graphicstate)
        finally:
            self._draws_text = previous

    def render_char(self, *args, **kwargs):
        advance = super().render_char(*args, **kwargs)
        if not self._draws_text:
            self.hidden_glyphs += 1
        return advance


def load_layout(page):
    device = VisibilityAggregator(
        page.pdf.rsrcmgr, pageno=page.page_number, laparams=page.pdf.laparams
    )
    PDFPageInterpreter(page.pdf.rsrcmgr, device).process_page(page.page_obj)
    # Reuse the interpreted page for pdfplumber's words, rules and tables.
    page._layout = device.get_result()
    return device.hidden_glyphs
