"""T3-12: check the fine-tuned HQ 3 inside the UVR GUI, and write a listening file.

    uv run python -m task3_uvr.finetune_gui --gui-dir <folder with the GUI's WAVs>

On the phone version (musdb7_phone) of the test clip "Al James - Schoolboy
Facination", it runs the fine-tuned model (run C of T3-11) and the original
HQ 3 through task3_uvr.mdx_inference, as installed in UVR, and:

- compares each output with the GUI's (Model Test Mode names:
  1_mixture_<model>_(Instrumental|Vocals).wav), as task3_uvr.compare_gui
  does for HQ 3;
- measures the SDR of every output against the clip's own phone stems;
- writes task3_uvr/artifacts/listen_finetune/<clip> - phone - compare.wav
  (ignored by git): mixture, HQ 3 vocals, fine-tuned vocals, with 0.5 s of
  silence between them.

One test clip, to check the GUI and to listen: not for choosing a model.
The summary goes to results/task3/task3_finetune_gui.json. The models come from
--uvr-dir or ML_TEK5_UVR_DIR, the musdb7 folder from --data-dir or
ML_TEK5_MUSDB7_DIR.
"""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

from task3_uvr.check_data import resolve_data_dir
from task3_uvr.compare_gui import (
    GUI_STEM_LABELS,
    UVR_ENV_VAR,
    read_stereo,
    resolve_model,
    resolve_uvr_dir,
)
from task3_uvr.hq3_trainable import HQ3_HASH
from task3_uvr.listen_degraded import SR
from task3_uvr.mdx_inference import load_settings, model_data_dir, onnx_model, separate
from task3_uvr.measure_compensate import DEFAULT_MODEL
from task3_uvr.onnx_checks import package_versions
from task3_uvr.small_nn_data import dataset_dir
from task3_uvr.small_nn_gui import CLIP, HQ3, check_stem, with_gaps

DATASET = "musdb7_phone"
FINETUNED = DEFAULT_MODEL.stem
FINETUNED_HASH = "0df5b48dc3f0281d0f026fd53d63918d"
EXPECTED_HASHES = {HQ3: HQ3_HASH, FINETUNED: FINETUNED_HASH}
LISTEN_DIR = Path("task3_uvr") / "artifacts" / "listen_finetune"
RESULTS_PATH = Path("results/task3") / "task3_finetune_gui.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gui-dir", type=Path, required=True)
    parser.add_argument("--uvr-dir", help=f"UVR clone (default: ${UVR_ENV_VAR})")
    parser.add_argument("--data-dir", help="musdb7 folder")
    args = parser.parse_args(argv)
    uvr_dir = resolve_uvr_dir(args.uvr_dir)
    clip_dir = dataset_dir(resolve_data_dir(args.data_dir), DATASET) / CLIP
    mix = read_stereo(clip_dir / "mixture.wav")

    report = {
        "clip": CLIP,
        "dataset": DATASET,
        "versions": package_versions("onnxruntime", "torch", "numpy", "soundfile"),
        "models": {},
    }
    vocals = []
    for name in (HQ3, FINETUNED):
        path = resolve_model(name, uvr_dir)
        model_hash, settings = load_settings(path, model_data_dir(uvr_dir))
        if model_hash != EXPECTED_HASHES[name]:
            sys.exit(f"{path.name} in UVR has hash {model_hash}, expected {EXPECTED_HASHES[name]}")
        output = separate(mix, onnx_model(path, settings), settings)
        vocals.append(output["vocals"])
        stems = {}
        for stem, label in GUI_STEM_LABELS.items():
            gui_path = args.gui_dir / f"1_mixture_{name}_({label}).wav"
            if not gui_path.is_file():
                sys.exit(f"GUI output missing: {gui_path}")
            stems[stem] = check_stem(read_stereo(clip_dir / f"{stem}.wav"), output[stem], gui_path)
            e = stems[stem]
            d, f = e["pcm16_vs_gui"], e["float_vs_gui"]
            print(
                f"{name} {stem}: SDR pipeline {e['sdr_db']['pipeline']:.2f} dB, GUI "
                f"{e['sdr_db']['gui']:.2f} dB | vs GUI: float max {f['max_abs_diff']:.1e}, "
                f"16-bit max {d['max_abs_diff_lsb']:.0f} LSB on {d['samples_differing']} "
                f"samples, SDR {d['sdr_vs_gui_db']:.1f} dB"
            )
        report["models"][name] = {
            "model_hash": model_hash,
            "compensate": settings.compensate,
            "stems": stems,
        }

    LISTEN_DIR.mkdir(parents=True, exist_ok=True)
    listen = LISTEN_DIR / f"{Path(CLIP).name} - phone - compare.wav"
    sf.write(str(listen), with_gaps([mix, *vocals]).T, SR, subtype="PCM_16")
    report["listen_file"] = {
        "name": listen.name,
        "order": ["mixture", f"{HQ3} vocals", f"{FINETUNED} vocals"],
    }
    print("->", listen)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print("->", RESULTS_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
