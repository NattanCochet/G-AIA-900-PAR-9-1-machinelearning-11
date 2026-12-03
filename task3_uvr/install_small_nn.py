"""T3-09: install small networks in UVR's MDX-Net folder.

    uv run python -m task3_uvr.install_small_nn --uvr-dir <UVR> [<model>.onnx ...]

For each model (default: the two no-remix models of T3-08, the best on
validation), this copies:
- the ONNX file to <UVR>/models/MDX_Net_Models/;
- its settings, <model folder>/model_data/<hash>.json, to
  <UVR>/models/MDX_Net_Models/model_data/. UVR finds them from the hash.

No existing file is ever replaced. Running it again is safe: files already
installed are left as they are, and a different file with the same name stops
the command before anything is copied.
"""

import argparse
import json
import sys
from pathlib import Path

from task3_uvr.compare_gui import UVR_ENV_VAR, resolve_uvr_dir
from task3_uvr.mdx_inference import model_data_dir
from task3_uvr.onnx_checks import uvr_hash
from task3_uvr.small_nn import uvr_settings

ARTIFACTS_DIR = Path("task3_uvr") / "artifacts" / "small_nn"
DEFAULT_MODELS = (
    ARTIFACTS_DIR / "SmallMaskNet_musdb7_noremix.onnx",
    ARTIFACTS_DIR / "SmallMaskNet_musdb7_phone_noremix.onnx",
)


def files_to_copy(model: Path, uvr_dir: Path) -> dict[Path, Path]:
    """{source: destination} of the model and its settings, after checking
    that the settings are the small network's."""
    if not model.is_file():
        sys.exit(f"Model not found: {model}")
    settings = model.parent / "model_data" / f"{uvr_hash(model)}.json"
    if not settings.is_file():
        sys.exit(f"No settings for {model.name}: {settings} is missing")
    if json.loads(settings.read_text()) != uvr_settings():
        sys.exit(f"{settings} does not hold the small network's settings")
    hash_dir = model_data_dir(uvr_dir)
    return {model: hash_dir.parent / model.name, settings: hash_dir / settings.name}


def install(models: list[Path], uvr_dir: Path) -> list[Path]:
    """Copy the files UVR lacks and return their destinations."""
    copies = {}
    for model in models:
        copies.update(files_to_copy(model, uvr_dir))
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="*", type=Path, default=list(DEFAULT_MODELS))
    parser.add_argument("--uvr-dir", help=f"UVR clone (default: ${UVR_ENV_VAR})")
    args = parser.parse_args(argv)
    uvr_dir = resolve_uvr_dir(args.uvr_dir)
    created = install(args.models, uvr_dir)
    for model in args.models:
        print(f"{model.name} (hash {uvr_hash(model)}) is in UVR")
    print(f"{len(created)} files copied:", *(p.name for p in created))
    return 0


if __name__ == "__main__":
    sys.exit(main())
