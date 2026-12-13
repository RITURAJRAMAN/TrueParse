"""Maintainer checks must select current artifacts and create their own fixtures."""

import pytest

from tools.verification_support import current_wheel, recognition_image


def test_wheel_selection_ignores_older_builds(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="test-project"\nversion="2.0.0"\n', encoding="utf-8"
    )
    old = tmp_path / "test_project-1.0.0-py3-none-any.whl"
    old.touch()
    with pytest.raises(FileNotFoundError, match="current"):
        current_wheel(tmp_path, tmp_path)
    current = tmp_path / "test_project-2.0.0-py3-none-any.whl"
    current.touch()
    assert current_wheel(tmp_path, tmp_path) == current


def test_recognition_fixture_requires_no_previous_output():
    with recognition_image() as image:
        assert image.size == (800, 300)
        assert image.getextrema() != ((255, 255),) * 3
