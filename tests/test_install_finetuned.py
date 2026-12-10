"""T3-12: installing the fine-tuned model never touches HQ 3 or any file."""

import json

import pytest

from task3_uvr import install_finetuned
from task3_uvr.hq3_trainable import HQ3_SETTINGS
from task3_uvr.onnx_checks import uvr_hash


def write_model(folder, name, content, settings):
    path = folder / name
    path.write_bytes(content)
    (folder / "model_data").mkdir(exist_ok=True)
    (folder / "model_data" / f"{uvr_hash(path)}.json").write_text(json.dumps(settings, indent=4))
    return path


@pytest.fixture
def model(tmp_path):
    folder = tmp_path / "artifacts"
    folder.mkdir()
    return write_model(folder, "HQ3_ft.onnx", b"a fine-tuned HQ 3", HQ3_SETTINGS)


@pytest.fixture
def uvr_dir(tmp_path):
    mdx = tmp_path / "uvr" / "models" / "MDX_Net_Models"
    (mdx / "model_data").mkdir(parents=True)
    (mdx / "UVR-MDX-NET-Inst_HQ_3.onnx").write_bytes(b"the original HQ 3")
    (mdx / "model_data" / "model_data.json").write_text("{}")
    return tmp_path / "uvr"


def uvr_files(uvr_dir):
    return {
        str(p.relative_to(uvr_dir)): p.read_bytes()
        for p in uvr_dir.rglob("*")
        if p.is_file()
    }


def test_installs_the_model_with_hq3_settings_once(model, uvr_dir):
    before = uvr_files(uvr_dir)
    created = install_finetuned.install([model], uvr_dir)
    mdx = uvr_dir / "models" / "MDX_Net_Models"
    settings = mdx / "model_data" / f"{uvr_hash(model)}.json"
    assert created == [mdx / "HQ3_ft.onnx", settings]
    assert json.loads(settings.read_text()) == HQ3_SETTINGS
    after = uvr_files(uvr_dir)
    assert {k: after[k] for k in before} == before  # HQ 3 and model_data.json untouched
    assert install_finetuned.install([model], uvr_dir) == []


def test_refuses_settings_that_are_not_hq3s(tmp_path, uvr_dir):
    folder = tmp_path / "other"
    folder.mkdir()
    other = write_model(folder, "X.onnx", b"x", {**HQ3_SETTINGS, "compensate": 1.0})
    before = uvr_files(uvr_dir)
    with pytest.raises(SystemExit, match="expected settings"):
        install_finetuned.install([other], uvr_dir)
    assert uvr_files(uvr_dir) == before


def test_refuses_the_original_hq3(model, uvr_dir, monkeypatch):
    monkeypatch.setattr(install_finetuned, "HQ3_HASH", uvr_hash(model))
    before = uvr_files(uvr_dir)
    with pytest.raises(SystemExit, match="original HQ 3"):
        install_finetuned.install([model], uvr_dir)
    assert uvr_files(uvr_dir) == before


def test_a_different_file_with_the_same_name_stops_everything(model, uvr_dir):
    (uvr_dir / "models" / "MDX_Net_Models" / "HQ3_ft.onnx").write_bytes(b"something else")
    before = uvr_files(uvr_dir)
    with pytest.raises(SystemExit, match="nothing was installed"):
        install_finetuned.install([model], uvr_dir)
    assert uvr_files(uvr_dir) == before
