"""Hub downloads and local snapshots, without network access or optional dependencies."""

import io
import sys
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

from sparrow import Sparrow
from sparrow.hub import download_hub_checkpoint


def _mock_hub(monkeypatch, download):
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", SimpleNamespace(EntryNotFoundError=FileNotFoundError))


def test_hub_repo_named_checkpoint_and_explicit_selection(monkeypatch, tmp_path):
    repo = tmp_path / "sparrow-rdd2022"
    repo.mkdir()
    model = Sparrow("sparrow-nano", pretrained=False, num_classes=4, device="cpu", quiet=True)
    weights = model.save_pretrained(tmp_path / "export") / "model.safetensors"
    weights.rename(repo / "sparrow-rdd2022.safetensors")
    (repo / "scene-scores.pt").write_bytes(b"auxiliary data")
    calls = []

    def download(repo_id, filename):
        assert repo_id == "Solenvo/sparrow-rdd2022"
        calls.append(filename)
        if not (repo / filename).is_file():
            raise FileNotFoundError(filename)
        return str(repo / filename)

    _mock_hub(monkeypatch, download)
    for source in (repo, "Solenvo/sparrow-rdd2022"):
        loaded = Sparrow.from_pretrained(source, device="cpu", quiet=True)
        assert len(loaded.names) == 4
    assert calls[-1] == "sparrow-rdd2022.safetensors"
    calls.clear()
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        Sparrow.from_pretrained("Solenvo/sparrow-rdd2022", filename="missing.pt")
    assert calls == ["missing.pt"]
    with pytest.raises(ValueError, match="filename"):
        Sparrow.from_pretrained(repo, filename="../export/model.safetensors")


def test_hub_snapshot_preserves_safetensors_format(tmp_path):
    model = Sparrow("sparrow-nano", pretrained=False, num_classes=4, device="cpu", quiet=True)
    path = model.save_pretrained(tmp_path / "snapshot") / "model.safetensors"
    blob = path.rename(tmp_path / "blob")
    try:
        path.symlink_to(blob)
    except OSError:
        pytest.skip("This filesystem does not support symlinks")
    loaded = Sparrow.from_pretrained(path.parent, device="cpu", quiet=True)
    assert len(loaded.names) == 4


def test_hub_checkpoint_errors_are_not_hidden(monkeypatch, tmp_path):
    # Use Sparrow's built-in reader so the error is the same on every install.
    monkeypatch.setitem(sys.modules, "safetensors", None)
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"invalid")
    calls = []

    def download(repo_id, filename):
        calls.append(filename)
        return str(path)

    _mock_hub(monkeypatch, download)
    with pytest.raises(ValueError, match="truncated header"):
        Sparrow.from_pretrained("test/checkpoint", device="cpu", quiet=True)
    assert calls == ["model.safetensors"]


def test_public_hub_without_client(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setenv("SPARROW_CACHE_DIR", str(tmp_path))
    urls = []

    def open_url(req, timeout):
        urls.append(req.full_url)
        if not req.full_url.endswith(".pt") or "/sparrow-rdd2022/resolve/main/sparrow.pt" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, "Not found", {}, None)
        return io.BytesIO(b"checkpoint")

    monkeypatch.setattr(urllib.request, "urlopen", open_url)
    for repo in ("sparrow", "sparrow-rdd2022"):
        path = download_hub_checkpoint(f"Solenvo/{repo}")
        assert path.name == f"{repo}.pt" and path.read_bytes() == b"checkpoint"
        assert urls[-1] == f"https://huggingface.co/Solenvo/{repo}/resolve/main/{repo}.pt"
    urls.clear()
    assert download_hub_checkpoint("Solenvo/sparrow-rdd2022") == path
    assert not urls
    assert download_hub_checkpoint("Solenvo/sparrow", "sparrow-l.pt").name == "sparrow-l.pt"
    assert len(urls) == 1
    with pytest.raises(ValueError, match="filename"):
        download_hub_checkpoint("Solenvo/sparrow", "../elsewhere.pt")
    assert len(urls) == 1
