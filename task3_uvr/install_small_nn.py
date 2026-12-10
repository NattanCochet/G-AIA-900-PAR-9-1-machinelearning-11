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
import sys
from pathlib import Path

from task3_uvr import uvr_install
from task3_uvr.compare_gui import UVR_ENV_VAR, resolve_uvr_dir
from task3_uvr.onnx_checks import uvr_hash
from task3_uvr.small_nn import uvr_settings

ARTIFACTS_DIR = Path("task3_uvr") / "artifacts" / "small_nn"
DEFAULT_MODELS = (
    ARTIFACTS_DIR / "SmallMaskNet_musdb7_noremix.onnx",
    ARTIFACTS_DIR / "SmallMaskNet_musdb7_phone_noremix.onnx",
)


def install(models: list[Path], uvr_dir: Path) -> list[Path]:
    """Copy the files UVR lacks and return their destinations."""
    return uvr_install.install(models, uvr_dir, uvr_settings())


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
