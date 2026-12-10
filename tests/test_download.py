"""Offline unit tests for dataset download & checksum helpers (M1-02)."""

import hashlib
import zipfile

import pytest

from nucseg.data import download


def test_verify_checksums_pass_fail_and_missing(tmp_path, monkeypatch):
    good = tmp_path / "good.bin"
    good.write_bytes(b"monuseg-ok")
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"corrupted")

    monkeypatch.setattr(
        download,
        "CHECKSUMS",
        {
            "good.bin": hashlib.md5(b"monuseg-ok").hexdigest().upper(),
            "bad.bin": hashlib.md5(b"expected").hexdigest(),
            "missing.bin": "0" * 32,
        },
    )

    assert download.verify_checksums(tmp_path) == {
        "good.bin": True,
        "bad.bin": False,
        "missing.bin": False,
    }


def test_download_dataset_unknown_raises(tmp_path):
    with pytest.raises(KeyError, match="Unknown dataset"):
        download.download_dataset("nonexistent", raw_root=tmp_path)


def test_download_dataset_empty_files_reports_manual_page(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(
        download.DATASETS,
        "dummy_empty",
        {"page": "https://example.org/manual-page", "files": []},
    )
    with pytest.raises(RuntimeError, match="manual-page"):
        download.download_dataset("dummy_empty", raw_root=tmp_path)
    assert "https://example.org/manual-page" in capsys.readouterr().out


def test_download_dataset_skips_existing_and_extracts_zip(tmp_path, monkeypatch):
    ds_dir = tmp_path / "toy"
    ds_dir.mkdir(parents=True)
    zip_path = ds_dir / "toy_train.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Wrapper/Images/a.txt", "hello")
        zf.writestr("Wrapper/._a.txt", "junk")
        zf.writestr("__MACOSX/Wrapper/._a.txt", "junk")

    zip_md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        download,
        "DATASETS",
        {
            "toy": {
                "page": "https://example.org/toy",
                "files": [
                    {
                        "filename": "toy_train.zip",
                        "url": "https://example.org/unreachable.zip",
                        "subdir": "train",
                        "strip_prefix": "Wrapper/",
                    }
                ],
            }
        },
    )
    monkeypatch.setattr(download, "CHECKSUMS", {"toy_train.zip": zip_md5})

    out = download.download_dataset("toy", raw_root=tmp_path, force=False)
    assert out == ds_dir
    assert (ds_dir / "train" / "Images" / "a.txt").read_text() == "hello"
    assert not (ds_dir / "train" / "__MACOSX").exists()
    assert not (ds_dir / "train" / "._a.txt").exists()


def test_monuseg_registry_has_files_and_checksums():
    files = download.DATASETS["monuseg"]["files"]
    assert len(files) == 2
    for entry in files:
        fname = entry["filename"]
        md5 = download.CHECKSUMS.get(fname, "")
        assert len(md5) == 32 and all(c in "0123456789abcdef" for c in md5.lower())
