"""T3-12: install the fine-tuned HQ 3 in UVR's MDX-Net folder.

    uv run python -m task3_uvr.install_finetuned --uvr-dir <UVR> [<model>.onnx ...]

Default: run C of T3-11, the model chosen on validation, from
task3_uvr/artifacts/finetune/. Its settings, model_data/<hash>.json next to
the ONNX file, must be HQ 3's: compensate measured on validation stays at
1.022 (task3_uvr.measure_compensate).

Same copy as install_small_nn (task3_uvr.uvr_install): no existing file is
ever replaced, and a different file with the same name stops the command
before anything is copied. A model with HQ 3's own hash is refused, so HQ 3's
entry in UVR is never touched.
"""

import argparse
import sys
from pathlib import Path

from task3_uvr import uvr_install
from task3_uvr.compare_gui import UVR_ENV_VAR, resolve_uvr_dir
from task3_uvr.hq3_trainable import HQ3_HASH, HQ3_SETTINGS
from task3_uvr.measure_compensate import DEFAULT_MODEL
from task3_uvr.onnx_checks import uvr_hash


def install(models: list[Path], uvr_dir: Path) -> list[Path]:
    """Copy the files UVR lacks and return their destinations."""
    for model in models:
        if model.is_file() and uvr_hash(model) == HQ3_HASH:
            sys.exit(f"{model} is the original HQ 3, not a fine-tuned model")
    return uvr_install.install(models, uvr_dir, HQ3_SETTINGS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="*", type=Path, default=[DEFAULT_MODEL])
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
