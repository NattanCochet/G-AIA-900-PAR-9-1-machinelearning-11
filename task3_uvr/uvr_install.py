"""Copy ONNX models and their settings into UVR's MDX-Net folder.

For each model this copies:
- the ONNX file to <UVR>/models/MDX_Net_Models/;
- its settings, <model folder>/model_data/<hash>.json, to
  <UVR>/models/MDX_Net_Models/model_data/. UVR finds them from the hash.

No existing file is ever replaced. Running it again is safe: files already
installed are left as they are, and a different file with the same name stops
the command before anything is copied. Used by install_small_nn (T3-09) and
install_finetuned (T3-12).
"""

import json
import sys
from pathlib import Path

from task3_uvr.mdx_inference import model_data_dir
from task3_uvr.onnx_checks import uvr_hash


def files_to_copy(model: Path, uvr_dir: Path, expected_settings: dict) -> dict[Path, Path]:
    """{source: destination} of the model and its settings, after checking
    that the settings are the expected ones."""
    if not model.is_file():
        sys.exit(f"Model not found: {model}")
    settings = model.parent / "model_data" / f"{uvr_hash(model)}.json"
    if not settings.is_file():
        sys.exit(f"No settings for {model.name}: {settings} is missing")
    if json.loads(settings.read_text()) != expected_settings:
        sys.exit(f"{settings} does not hold the expected settings {expected_settings}")
    hash_dir = model_data_dir(uvr_dir)
    return {model: hash_dir.parent / model.name, settings: hash_dir / settings.name}


def install(models: list[Path], uvr_dir: Path, expected_settings: dict) -> list[Path]:
    """Copy the files UVR lacks and return their destinations."""
    copies = {}
    for model in models:
        copies.update(files_to_copy(model, uvr_dir, expected_settings))
    # Check everything first, so that a conflict leaves UVR untouched.
    for source, destination in copies.items():
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            sys.exit(f"{destination} exists and is different: nothing was installed")
    created = []
    for source, destination in copies.items():
        if not destination.exists():
            with destination.open("xb") as f:  # "x" never replaces a file
                f.write(source.read_bytes())
            created.append(destination)
    return created
