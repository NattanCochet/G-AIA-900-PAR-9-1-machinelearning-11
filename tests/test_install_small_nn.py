"""T3-09: installing a small network in UVR never replaces a file."""

import json

import pytest

from task3_uvr.install_small_nn import install
from task3_uvr.onnx_checks import uvr_hash
from task3_uvr.small_nn import uvr_settings, write_settings


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "artifacts" / "Small.onnx"
    path.parent.mkdir()
    path.write_bytes(b"a small network")
    write_settings(path, path.parent / "model_data")
    return path


@pytest.fixture
def uvr_dir(tmp_path):
    (tmp_path / "uvr" / "models" / "MDX_Net_Models" / "model_data").mkdir(parents=True)
    return tmp_path / "uvr"


def uvr_files(uvr_dir):
    return {
        str(p.relative_to(uvr_dir)): p.read_bytes()
        for p in uvr_dir.rglob("*")
        if p.is_file()
    }


def test_installs_the_model_and_its_settings_once(model, uvr_dir):
    assert len(install([model], uvr_dir)) == 2
    mdx = uvr_dir / "models" / "MDX_Net_Models"
    assert (mdx / "Small.onnx").read_bytes() == model.read_bytes()
    settings = mdx / "model_data" / f"{uvr_hash(model)}.json"
    assert json.loads(settings.read_text()) == uvr_settings()
    assert install([model], uvr_dir) == []  # already installed


@pytest.mark.parametrize("conflict", ["model", "settings"])
def test_a_different_existing_file_stops_everything(model, uvr_dir, conflict):
    mdx = uvr_dir / "models" / "MDX_Net_Models"
    existing = {
        "model": mdx / "Small.onnx",
        "settings": mdx / "model_data" / f"{uvr_hash(model)}.json",
    }[conflict]
    existing.write_bytes(b"something else")
    before = uvr_files(uvr_dir)
    with pytest.raises(SystemExit, match="nothing was installed"):
        install([model], uvr_dir)
    assert uvr_files(uvr_dir) == before


def test_refuses_settings_of_another_model(model, uvr_dir):
    settings = model.parent / "model_data" / f"{uvr_hash(model)}.json"
    settings.write_text(json.dumps({**uvr_settings(), "primary_stem": "Instrumental"}))
    with pytest.raises(SystemExit, match="settings"):
        install([model], uvr_dir)
    assert uvr_files(uvr_dir) == {}
