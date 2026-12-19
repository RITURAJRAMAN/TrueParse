import io

import pytest
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfgen.canvas import Canvas

from trueparse import Parser
from trueparse.exceptions import EncryptedDocumentError
from trueparse.geometry import crop_in_native_frame


def test_rotated_crop_uses_pdf_origin_and_user_unit():
    media = (-20, 10, 280, 410)
    crop = (10, 40, 200, 300)
    assert crop_in_native_frame(media, crop, 90, 2) == (60, 60, 580, 440)
    assert crop_in_native_frame(media, crop, 270, 2) == (220, 160, 740, 540)


def test_crop_and_non_painting_text_are_reported():
    output = io.BytesIO()
    canvas = Canvas(output, pagesize=(300, 300))
    canvas.setCropBox((60, 60, 250, 250))
    canvas.drawString(100, 100, "Inside")
    canvas.drawString(10, 100, "Out")
    hidden = canvas.beginText(100, 140)
    hidden.setTextRenderMode(3)
    hidden.textOut("OCR")
    canvas.drawText(hidden)
    canvas.save()
    with Parser() as parser:
        page = parser.parse(output.getvalue()).document.pages[0]
    assert page.crop_bbox == (60, 50, 250, 240)
    assert {word.text: word.crop_visibility for word in page.words} == {
        "Inside": "inside",
        "Out": "outside",
        "OCR": "inside",
    }
    assert {issue.code for issue in page.issues} >= {
        "NON_PAINTING_TEXT_PRESENT",
        "CROPBOX_NOT_APPLIED",
    }


def test_encrypted_pdf_has_distinct_input_error():
    target = io.BytesIO()
    canvas = Canvas(target, encrypt=StandardEncryption("fixture-password"))
    canvas.drawString(20, 50, "Test")
    canvas.save()
    with Parser() as parser, pytest.raises(EncryptedDocumentError):
        parser.parse(target.getvalue())
