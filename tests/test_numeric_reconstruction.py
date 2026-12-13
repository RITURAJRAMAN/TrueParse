import copy

import pytest

from trueparse.reconstruction.numbers import reconstruct_numeric_line


def glyph(text, x, width=4.563, font="test-bold"):
    return {
        "text": text,
        "x0": x,
        "x1": x + width,
        "top": 10,
        "bottom": 19,
        "fontname": font,
        "size": 9,
    }


def fixture():
    # Synthetic geometry reproduces the observed zero-width 7, without copying PDF assets.
    left = [glyph("2", 100), glyph("7", 104.563, 0)]
    right = [glyph("5", 109.126)]
    words = [{"index": 0, "text": "27", "chars": left}, {"index": 1, "text": "5", "chars": right}]
    return words, left + right + [glyph("8", 200)]


def test_zero_width_digit_reconstruction_retains_evidence():
    words, chars = fixture()
    original = copy.deepcopy(words)
    text, edits = reconstruct_numeric_line(words, chars)
    assert text == "275"
    assert edits[0]["raw_text"] == "27 5"
    assert edits[0]["source_word_indices"] == [0, 1]
    assert words == original


@pytest.mark.parametrize("case", ["space", "column", "font", "normal_width", "rule", "baseline"])
def test_ambiguous_separators_are_preserved(case):
    words, chars = fixture()
    barriers = []
    if case == "space":
        chars.append(glyph(" ", 105, 2))
    elif case == "column":
        words[1]["chars"][0]["x0"] += 30
    elif case == "font":
        words[1]["chars"][0]["fontname"] = "different"
    elif case == "normal_width":
        words[0]["chars"][-1]["x1"] += 4.563
    elif case == "rule":
        barriers.append({"orientation": "v", "x0": 107, "top": 0, "bottom": 30})
    else:
        words[1]["chars"][0]["top"] += 5
    assert reconstruct_numeric_line(words, chars, barriers) == ("27 5", [])


def test_multiple_zero_width_fragments():
    chars = [
        glyph("3", 100),
        glyph("3", 104.563),
        glyph(",", 109.126, 0),
        glyph("7", 111.448, 0),
        glyph("7", 116.011, 0),
        glyph("0", 120.574),
    ]
    words = [
        {"index": 0, "text": "33,7", "chars": chars[:4]},
        {"index": 1, "text": "7", "chars": chars[4:5]},
        {"index": 2, "text": "0", "chars": chars[5:]},
    ]
    text, edits = reconstruct_numeric_line(words, chars)
    assert text == "33,770"
    assert len(edits) == 2
