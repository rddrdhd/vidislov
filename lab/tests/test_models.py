import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from vidislov_lab import models
from vidislov_lab.app import DEFAULT_MODEL
from vidislov_lab.models import Backend, ModelInfo, find_model, label, load_model, read_models
from vidislov_lab.nemo import NemoCtcTranscriber

ENTRY = {
    "id": "new",
    "name": "New",
    "backend": "whisper",
    "license": "MIT",
    "repo": "someone/new",
    "revision": "0" * 40,
    "download_mb": 5,
}


@pytest.fixture
def read(tmp_path):
    """Write entries to a file and read them as models."""

    def read(*entries):
        lines = []
        for entry in entries:
            lines.append("[[models]]")
            # repr of these simple strings and numbers is also valid TOML
            lines += [f"{key} = {value!r}" for key, value in entry.items() if value is not None]
        path = tmp_path / "models.toml"
        path.write_text("\n".join(lines), encoding="utf-8")
        return read_models(path)

    return read


def test_the_real_list_is_valid():
    real = read_models()
    assert find_model(real, DEFAULT_MODEL).id == DEFAULT_MODEL
    assert {"whisper-tiny", "whisper-base", "whisper-small"} <= set(real)


def test_a_whisper_model_needs_only_an_entry(read):
    assert read(ENTRY) == {"new": ModelInfo(**ENTRY)}


def test_unknown_id():
    with pytest.raises(ValueError, match="Unknown model 'nope'"):
        find_model(read_models(), "nope")


def test_duplicate_id(read):
    with pytest.raises(ValueError, match="already used"):
        read(ENTRY, {**ENTRY, "name": "Other"})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"backend": "nope"}, "unknown backend"),
        ({"revision": "main"}, "full commit hash"),
        ({"revision": None}, "full commit hash"),
        ({"download_mb": None}, "download_mb"),
        ({"folder": "models/new"}, "either repo or folder"),
        ({"repo": None}, "either repo or folder"),
        ({"license": None}, "license"),
        ({"licence": "MIT"}, "licence"),
    ],
)
def test_mistakes_in_an_entry_are_reported(read, change, message):
    with pytest.raises(ValueError, match=message):
        read({**ENTRY, **change})


def test_label_shows_size_and_whether_the_model_is_here(monkeypatch):
    model = ModelInfo(**ENTRY)
    monkeypatch.setattr(models, "local_files", lambda model: None)
    assert label(model) == "New (5 MB, not downloaded)"
    monkeypatch.setattr(models, "local_files", lambda model: Path("somewhere"))
    assert label(model) == "New (5 MB, downloaded)"


def test_local_folder(monkeypatch, tmp_path):
    folder = tmp_path / "ours-v1"
    model = ModelInfo(
        id="ours-v1", name="Ours", backend="whisper", license="MIT", folder=str(folder)
    )
    monkeypatch.setitem(models.BACKENDS, "whisper", Backend((), lambda path: path))
    assert "missing" in label(model)
    with pytest.raises(FileNotFoundError, match="ours-v1"):
        load_model(model, print)

    folder.mkdir()
    assert "missing" not in label(model)
    progress = []
    assert load_model(model, progress.append) == folder
    assert progress == ["Loading into memory"]


def test_nemo_files_get_the_names_onnx_asr_expects(monkeypatch, tmp_path):
    (tmp_path / "abc.int8.onnx").write_bytes(b"weights")
    (tmp_path / "abc.vocab").write_text("a 0\n<blk> 1\n", encoding="utf-8")
    seen = {}

    def fake_load(kind, path, **options):
        seen.update({file.name: file.read_bytes() for file in Path(path).iterdir()})
        return SimpleNamespace(recognize=lambda audio, sample_rate: " ahoj ")

    monkeypatch.setitem(sys.modules, "onnx_asr", SimpleNamespace(load_model=fake_load))
    model = NemoCtcTranscriber(tmp_path)
    assert set(seen) == {"model.int8.onnx", "vocab.txt"}
    assert seen["model.int8.onnx"] == b"weights"
    assert model.transcribe(np.zeros(16_000, dtype=np.float32)) == "ahoj"


def test_nemo_folder_without_a_model(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnx_asr", SimpleNamespace())
    with pytest.raises(FileNotFoundError, match="int8.onnx"):
        NemoCtcTranscriber(tmp_path)
