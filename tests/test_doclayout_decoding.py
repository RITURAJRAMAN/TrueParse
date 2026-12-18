"""Optional detector tests: exercise the real upstream decoder without weights."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("doclayout_yolo")

from doclayout_yolo.utils.ops import v10postprocess  # noqa: E402

from trueparse.backends.doclayout import single_label_proposals  # noqa: E402


class UnapprovedCheckpointState:
    pass


def test_detector_rejects_unapproved_checkpoint_class(tmp_path):
    from trueparse.backends.inference import DocLayoutDetector
    from trueparse.backends.runtime import ModelProfile
    from trueparse.exceptions import BackendUnavailableError

    torch.save({"model": UnapprovedCheckpointState()}, tmp_path / "unsafe.pt")
    with pytest.raises(BackendUnavailableError, match="Unapproved checkpoint class"):
        DocLayoutDetector(ModelProfile(root=tmp_path, checkpoint="unsafe.pt"))


def test_restricted_loader_does_not_use_upstream_unrestricted_load(tmp_path, monkeypatch):
    from trueparse.backends.doclayout import SingleLabelYOLOv10

    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"fixture")
    calls = []

    class StopProbe(Exception):
        pass

    def probe(path, **kwargs):
        calls.append(kwargs)
        raise StopProbe()

    monkeypatch.setattr(torch, "load", probe)
    with pytest.raises(StopProbe):
        SingleLabelYOLOv10(str(checkpoint))
    assert calls == [{"map_location": "cpu", "weights_only": True}]


def test_detector_rejects_unlisted_class_in_known_namespace(tmp_path, monkeypatch):
    from trueparse.backends.inference import DocLayoutDetector
    from trueparse.backends.runtime import ModelProfile
    from trueparse.exceptions import BackendUnavailableError

    (tmp_path / "fixture.pt").touch()
    monkeypatch.setattr(
        torch.serialization,
        "get_unsafe_globals_in_checkpoint",
        lambda path: ["torch.nn.modules.activation.ReLU"],
    )
    with pytest.raises(BackendUnavailableError, match="Unapproved checkpoint class"):
        DocLayoutDetector(ModelProfile(root=tmp_path, checkpoint="fixture.pt"))


def test_detector_failure_does_not_mutate_global_environment(tmp_path, monkeypatch):
    import os

    from trueparse.backends.inference import DocLayoutDetector
    from trueparse.backends.runtime import ModelProfile
    from trueparse.exceptions import BackendUnavailableError

    monkeypatch.delenv("TORCH_FORCE_WEIGHTS_ONLY_LOAD", raising=False)
    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    with pytest.raises(BackendUnavailableError):
        DocLayoutDetector(ModelProfile(root=tmp_path, checkpoint="absent.pt"))
    assert "TORCH_FORCE_WEIGHTS_ONLY_LOAD" not in os.environ
    assert "YOLO_AUTOINSTALL" not in os.environ


def decode(raw):
    boxes, scores, labels = v10postprocess(raw.transpose(-1, -2), 3, 2)
    selected = scores[0] > 0.25
    return boxes[0][selected], scores[0][selected], labels[0][selected]


def fixture():
    return torch.tensor(
        [
            [
                [10, 20, 30],
                [10, 20, 30],
                [5, 5, 5],
                [5, 5, 5],
                [0.3944, 0.1, 0.01],
                [0.3605, 0.4912, 0.01],
            ]
        ]
    )


def test_upstream_pair_ranking_repeats_one_proposal_and_source_fix_prevents_it():
    raw = fixture()
    before, _, _ = decode(raw)
    assert before[:, 0].tolist() == [20, 10, 10]
    after, scores, labels = decode(single_label_proposals(raw))
    assert after[:, 0].tolist() == [20, 10]
    assert labels.tolist() == [1, 0]
    assert scores.tolist() == pytest.approx([0.4912, 0.3944])


def test_distinct_proposals_with_identical_geometry_are_not_suppressed():
    raw = fixture()
    raw[:, :4, 1] = raw[:, :4, 0]
    after, _, labels = decode(single_label_proposals(raw))
    assert len(after) == 2
    assert torch.equal(after[0], after[1])
    assert labels.tolist() == [1, 0]


def test_batched_class_selection_does_not_mutate_evidence_and_resolves_ties():
    raw = fixture().repeat(2, 1, 1)
    raw[1, 4:, 0] = 0.4
    original = raw.clone()
    selected = single_label_proposals(raw)
    assert torch.equal(raw, original)
    assert torch.equal(raw[:, :4], selected[:, :4])
    assert selected[1, 4, 0].item() == pytest.approx(0.4)
    assert selected[1, 5, 0].item() == 0


def test_invalid_raw_shape_is_rejected():
    with pytest.raises(ValueError, match="raw YOLOv10"):
        single_label_proposals(torch.zeros(1, 4, 10))
