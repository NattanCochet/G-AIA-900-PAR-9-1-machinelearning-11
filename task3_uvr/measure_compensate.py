"""T3-12: measure the compensate factor of an MDX-Net model on validation.

    uv run python -m task3_uvr.measure_compensate [--model <model>.onnx] \
        [--dataset musdb7_phone] [--data-dir <musdb7>]

UVR multiplies the model's primary stem by `compensate` (separate.py) and
takes the secondary stem as mixture - primary. Fine-tuning may change the
output scale, so the factor is measured again rather than copied from HQ 3.

Each validation clip runs through the model as in UVR, with compensate 1,
giving y. With s the true primary stem, the primary error at factor c is
s - c*y, of energy <s, s> - 2c <y, s> + c^2 <y, y>. The secondary stem is
mixture - c*y, so its error is c*y - t with t = mixture - (true secondary
stem). On musdb7, t = s exactly; on the degraded copies the stems were
written to 16-bit separately, so t and s differ by up to 1 LSB. These sums
give every clip's global SDR at any c, so a fine grid costs nothing.

The measured factor is the one that maximises the mean SDR over the clips
(grid 0.800-1.200, step 0.001). Also reported: the pooled least-squares
factor sum <y, s> / sum <y, y>, dominated by the loudest clips, and the
median of the per-clip best factors <y, s> / <y, y>.

The current factor comes from the model's settings
(<model folder>/model_data/<hash>.json). The summary goes to
results/task3/task3_finetune_compensate.json under the model's name and dataset.
Validation clips only: the test set is never used to choose the factor.
"""

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

from task3_uvr.check_data import resolve_data_dir
from task3_uvr.compare_gui import read_stereo
from task3_uvr.degradation import variant_dir
from task3_uvr.evaluate import split_clips
from task3_uvr.mdx_inference import STEM_NAMES, load_settings, onnx_model, separate
from task3_uvr.onnx_checks import machine_name, update_results
from task3_uvr.sdr import EPS, sdr

RESULTS_PATH = Path("results/task3") / "task3_finetune_compensate.json"
DEFAULT_MODEL = (
    Path("task3_uvr")
    / "artifacts"
    / "finetune"
    / "HQ3_ft_musdb7_phone_lr1e-06_steps2000_freeze-none_remix_s2000.onnx"
)
GRID = np.round(np.arange(0.8, 1.2005, 0.001), 3)


@dataclasses.dataclass(frozen=True)
class ClipSums:
    """Sums of one clip in float64: y the raw primary output, s the true
    primary stem, v the true secondary stem, t = mixture - v."""

    ys: float
    yy: float
    ss: float
    vv: float
    yt: float
    tt: float

    @classmethod
    def of(cls, y: np.ndarray, s: np.ndarray, v: np.ndarray, mix: np.ndarray) -> "ClipSums":
        y, s, v, mix = (np.asarray(a, dtype=np.float64) for a in (y, s, v, mix))
        t = mix - v
        return cls(*(float(np.sum(a * b)) for a, b in ((y, s), (y, y), (s, s), (v, v), (y, t), (t, t))))

    def error(self, c: float, stem: str) -> float:
        """Energy of s - c*y (primary) or of c*y - t (secondary)."""
        ys, ss = (self.ys, self.ss) if stem == "primary" else (self.yt, self.tt)
        return max(ss - 2 * c * ys + c * c * self.yy, 0.0)

    def sdr(self, c: float, stem: str) -> float:
        """Global SDR (task3_uvr.sdr) of the 'primary' or 'secondary' stem."""
        signal = self.ss if stem == "primary" else self.vv
        return float(10 * np.log10((signal + EPS) / (self.error(c, stem) + EPS)))

    @property
    def best(self) -> float:
        return self.ys / self.yy


def pooled_scale(clips: list[ClipSums]) -> float:
    """sum <y, s> / sum <y, y>: least squared error over all clips together."""
    return sum(c.ys for c in clips) / sum(c.yy for c in clips)


def best_mean_sdr_scale(clips: list[ClipSums], grid: np.ndarray = GRID) -> float:
    """The grid factor with the highest mean primary-stem SDR over the clips.
    On musdb7 the secondary stem gives the same factor (same error); on the
    degraded copies, nearly the same."""
    means = [np.mean([clip.sdr(c, "primary") for clip in clips]) for c in grid]
    return float(grid[int(np.argmax(means))])


def summary_at(clips: list[ClipSums], c: float, names: dict[str, str]) -> dict:
    out = {}
    for role, stem in names.items():
        values = [clip.sdr(c, role) for clip in clips]
        out[stem] = {"median_db": float(np.median(values)), "mean_db": float(np.mean(values))}
    return out


def measure(model: Path, clip_dirs: list[Path]) -> dict:
    model_hash, settings = load_settings(model, model.parent / "model_data")
    primary = STEM_NAMES[settings.primary_stem]
    secondary = "vocals" if primary == "accompaniment" else "accompaniment"
    names = {"primary": primary, "secondary": secondary}
    raw = dataclasses.replace(settings, compensate=1.0)
    run = onnx_model(model, raw)
    clips, max_check = [], 0.0
    for i, clip in enumerate(clip_dirs, 1):
        start = time.perf_counter()
        mix = read_stereo(clip / "mixture.wav")
        y = separate(mix, run, raw)[primary]
        s = read_stereo(clip / f"{primary}.wav")
        v = read_stereo(clip / f"{secondary}.wav")
        clips.append(ClipSums.of(y, s, v, mix))
        # The closed form must give what sdr() gives on the waveforms, in
        # float64 (in float32, c * y alone moves the SDR by up to ~1e-4 dB).
        c, y64 = settings.compensate, y.astype(np.float64)
        max_check = max(
            max_check,
            abs(clips[-1].sdr(c, "primary") - sdr(s, c * y64)),
            abs(clips[-1].sdr(c, "secondary") - sdr(v, mix - c * y64)),
        )
        print(f"  {i}/{len(clip_dirs)} {clip.name}: best c = {clips[-1].best:.4f}"
              f" ({time.perf_counter() - start:.1f} s)", flush=True)
    if max_check > 1e-6:
        sys.exit(f"closed-form SDR differs from sdr() by {max_check:.2e} dB")

    factors = {
        "current": settings.compensate,
        "best_mean_sdr": best_mean_sdr_scale(clips),
        "median_per_clip": float(np.median([clip.best for clip in clips])),
        "pooled_least_squares": pooled_scale(clips),
    }
    current = factors["current"]
    return {
        "model": model.stem,
        "uvr_hash": model_hash,
        "primary_stem": settings.primary_stem,
        "n_clips": len(clips),
        "factors": factors,
        "sdr_db": {name: summary_at(clips, c, names) for name, c in factors.items()},
        "change_vs_current_db": {
            name: {
                "median": float(np.median(
                    [clip.sdr(c, "primary") - clip.sdr(current, "primary") for clip in clips]
                )),
                "clips_better": int(sum(
                    clip.sdr(c, "primary") > clip.sdr(current, "primary") for clip in clips
                )),
            }
            for name, c in factors.items()
            if name != "current"
        },
        "per_clip_best": {d.name: clip.best for d, clip in zip(clip_dirs, clips, strict=True)},
        "closed_form_check_max_diff_db": max_check,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="musdb7_phone",
                        help="musdb7 or a degraded variant such as musdb7_phone")
    parser.add_argument("--data-dir", help="musdb7 folder (default: $ML_TEK5_MUSDB7_DIR)")
    args = parser.parse_args(argv)
    if not args.model.is_file():
        sys.exit(f"Model not found: {args.model}")
    data_dir = resolve_data_dir(args.data_dir)
    if args.dataset != data_dir.name:
        data_dir = variant_dir(data_dir, args.dataset.removeprefix(f"{data_dir.name}_"))
    summary = measure(args.model, split_clips(data_dir, "validation"))
    summary.update(dataset=args.dataset, split="validation", machine=machine_name())
    update_results(RESULTS_PATH, f"{args.model.stem} on {args.dataset}", summary)
    for name, c in summary["factors"].items():
        change = summary["change_vs_current_db"].get(name, {})
        print(f"  {name:22s} c = {c:.4f}  {summary['sdr_db'][name]}  {change}")
    print(f"Wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
