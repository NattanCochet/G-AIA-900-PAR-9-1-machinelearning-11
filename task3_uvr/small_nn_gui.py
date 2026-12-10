"""T3-09: check the small networks inside the UVR GUI, and write excerpts.

    uv run python -m task3_uvr.small_nn_gui --gui-dir <folder with the GUI's WAVs>

On the test clip "Al James - Schoolboy Facination", clean (musdb7) and phone
(musdb7_phone), it runs the small network, the benchmark and HQ 3 through
task3_uvr.mdx_inference and:

- compares each output with the GUI's, for the runs made in the GUI
  (GUI_RUNS), as task3_uvr.compare_gui does for HQ 3;
- measures the SDR of every output against the dataset's own stems;
- writes task3_uvr/artifacts/listen_small_nn/<clip> - <clean|phone> -
  compare.wav (ignored by git): mixture, benchmark vocals, small-network
  vocals, HQ 3 vocals, with 0.5 s of silence between them.

The summary goes to results/task3/task3_small_nn_gui.json. The models come from
--uvr-dir or ML_TEK5_UVR_DIR, the musdb7 folder from --data-dir or
ML_TEK5_MUSDB7_DIR.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from task3_uvr.check_data import resolve_data_dir
from task3_uvr.compare_gui import (
    GUI_STEM_LABELS,
    UVR_ENV_VAR,
    as_pcm16,
    difference,
    read_stereo,
    resolve_model,
    resolve_uvr_dir,
)
from task3_uvr.listen_degraded import GAP_SECONDS, SR
from task3_uvr.mdx_inference import load_settings, model_data_dir, onnx_model, separate
from task3_uvr.onnx_checks import package_versions
from task3_uvr.sdr import sdr
from task3_uvr.small_nn_data import dataset_dir

CLIP = "test/Al James - Schoolboy Facination"
BENCHMARK = "Benchmark_CentreChannel"
HQ3 = "UVR-MDX-NET-Inst_HQ_3"
SMALL_NETS = {
    "musdb7": "SmallMaskNet_musdb7_noremix",
    "musdb7_phone": "SmallMaskNet_musdb7_phone_noremix",
}
LABELS = {"musdb7": "clean", "musdb7_phone": "phone"}
# Processed in the GUI: (dataset, model).
GUI_RUNS = {
    ("musdb7", SMALL_NETS["musdb7"]),
    ("musdb7", BENCHMARK),
    ("musdb7_phone", SMALL_NETS["musdb7_phone"]),
}
LISTEN_DIR = Path("task3_uvr") / "artifacts" / "listen_small_nn"
RESULTS_PATH = Path("results/task3") / "task3_small_nn_gui.json"


def with_gaps(waves: list[np.ndarray]) -> np.ndarray:
    """[2, N] waves joined with GAP_SECONDS of silence between them."""
    gap = np.zeros((2, int(GAP_SECONDS * SR)), dtype=np.float32)
    parts = []
    for wave in waves:
        parts += [wave, gap]
    return np.concatenate(parts[:-1], axis=1)


def check_stem(truth: np.ndarray, ours: np.ndarray, gui_path: Path | None) -> dict:
    """SDR against the ground truth and, if the GUI made this output, the
    difference with it."""
    entry = {"sdr_db": {"pipeline": sdr(truth, ours)}}
    if gui_path is not None:
        gui = read_stereo(gui_path)
        entry["sdr_db"]["gui"] = sdr(truth, gui)
        entry["gui_file"] = gui_path.name
        entry["float_vs_gui"] = difference(gui, ours)
        entry["pcm16_vs_gui"] = difference(gui, as_pcm16(ours))
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gui-dir", type=Path, required=True)
    parser.add_argument("--uvr-dir", help=f"UVR clone (default: ${UVR_ENV_VAR})")
    parser.add_argument("--data-dir", help="musdb7 folder")
    args = parser.parse_args(argv)
    uvr_dir = resolve_uvr_dir(args.uvr_dir)
    musdb7_dir = resolve_data_dir(args.data_dir)

    report = {
        "clip": CLIP,
        "versions": package_versions("onnxruntime", "torch", "numpy", "soundfile"),
        "datasets": {},
    }
    LISTEN_DIR.mkdir(parents=True, exist_ok=True)
    for dataset, small_net in SMALL_NETS.items():
        clip_dir = dataset_dir(musdb7_dir, dataset) / CLIP
        mix = read_stereo(clip_dir / "mixture.wav")
        vocals, models = [], {}
        for name in (BENCHMARK, small_net, HQ3):
            path = resolve_model(name, uvr_dir)
            model_hash, settings = load_settings(path, model_data_dir(uvr_dir))
            output = separate(mix, onnx_model(path, settings), settings)
            vocals.append(output["vocals"])
            stems = {}
            for stem, label in GUI_STEM_LABELS.items():
                gui_path = args.gui_dir / f"1_mixture_{name}_({label}).wav"
                truth = read_stereo(clip_dir / f"{stem}.wav")
                in_gui = (dataset, name) in GUI_RUNS
                stems[stem] = check_stem(
                    truth, output[stem], gui_path if in_gui else None
                )
            models[name] = {"model_hash": model_hash, "stems": stems}
            for stem, e in stems.items():
                line = f"{dataset} {name} {stem}: " + ", ".join(
                    f"{k} {v:.2f} dB" for k, v in e["sdr_db"].items()
                )
                if "pcm16_vs_gui" in e:
                    d, f = e["pcm16_vs_gui"], e["float_vs_gui"]
                    line += (
                        f" | vs GUI: float max {f['max_abs_diff']:.1e}, 16-bit max "
                        f"{d['max_abs_diff_lsb']:.0f} LSB on {d['samples_differing']} "
                        f"samples, SDR {d['sdr_vs_gui_db']:.1f} dB"
                    )
                print(line)
        report["datasets"][dataset] = models
        path = LISTEN_DIR / f"{Path(CLIP).name} - {LABELS[dataset]} - compare.wav"
        sf.write(str(path), with_gaps([mix, *vocals]).T, SR, subtype="PCM_16")
        print("->", path)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print("->", RESULTS_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
