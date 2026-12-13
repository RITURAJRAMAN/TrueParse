from trueparse.backends.coverage import suspected_omissions
from trueparse.ir import Page, TextBlock


def source_page(text):
    return Page(
        index=0,
        width=600,
        height=800,
        rotation=0,
        content_blocks=[
            TextBlock(
                id="paragraph", raw_text=text, bbox=(10, 10, 200, 100), source_word_indices=[]
            )
        ],
    )


def test_substantial_omission_is_reported_without_rewriting_source():
    text = "Volatility political macroeconomic inflation spending liquidity sanctions compliance uncertainty customers delivery continuity outlook adverse international policies"
    page = source_page(text)
    assert suspected_omissions(page, "Technology innovation transformation software platforms")
    assert page.content_blocks[0].raw_text == text
    assert not suspected_omissions(page, text.upper())


def test_unmapped_text_and_short_fragments_are_not_authorities():
    assert not suspected_omissions(source_page("short heading"), "")
    assert not suspected_omissions(
        source_page(
            "(cid:7) Volatility political macroeconomic inflation spending liquidity sanctions compliance uncertainty customers delivery continuity outlook adverse international policies"
        ),
        "",
    )
