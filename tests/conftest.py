import io

import pytest
from reportlab.pdfgen.canvas import Canvas


@pytest.fixture
def pdf_bytes():
    output = io.BytesIO()
    canvas = Canvas(output, pagesize=(612, 792), invariant=1)
    canvas.drawString(72, 720, "Revenue: (1,234.50) USD")
    canvas.showPage()
    canvas.drawString(72, 720, "Second page.")
    canvas.save()
    return output.getvalue()
