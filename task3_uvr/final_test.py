"""T3-13: final SDR on the test set of the models chosen on validation.

    uv run python -m task3_uvr.final_test choose-narrowband   # validation only
    uv run python -m task3_uvr.final_test measure             # test, missing pairs only
    uv run python -m task3_uvr.final_test report              # no model is run
    uv run python -m task3_uvr.final_test excerpts            # listening files

Models, on clean (musdb7), phone (musdb7_phone) and narrowband
(musdb7_narrowband) audio: the mixture reference, Benchmark_CentreChannel, the
no-remix small network (T3-08), HQ 3, and the fine-tuned HQ 3 (run C, T3-11).

- choose-narrowband: no small network was trained on narrowband audio. The
  clean-trained and phone-trained no-remix networks run on the 14 narrowband
  validation clips; as in T3-08, the higher median accompaniment SDR wins,
  and the paired comparison must agree. The choice goes to
  results/task3/task3_final_test.json.
- measure: runs only the (model, dataset) pairs that have no test rows yet: C
  on the three datasets and the chosen small network on narrowband. A pair
  with all its test rows is skipped, never recomputed; a pair with only some
  stops the command. Each finished pair is appended at once to
  results/task3/task3_sdr_clips.csv (and its medians to results/task3/task3_uvr.csv).
- report: reads the test rows, writes the summary to
  results/task3/task3_final_test.json and the figure results/task3/task3_final_test.png.
- excerpts: for the first 3 test clips in sorted order (chosen without their
  SDR), one file per clip and dataset in
  task3_uvr/artifacts/excerpts/final_test/ (ignored by git): mixture, HQ 3
  vocals, C vocals, small-network vocals, with 0.5 s of silence between them.

ONNX models run with --threads onnxruntime threads (default 2). C and the
small networks come from task3_uvr/artifacts/, HQ 3 from --uvr-dir or
ML_TEK5_UVR_DIR, the data from --data-dir or ML_TEK5_MUSDB7_DIR.
"""

import argparse
import csv
import datetime
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from common import log_result
from task3_uvr.check_data import resolve_data_dir
from task3_uvr.compare_gui import read_stereo, resolve_model, resolve_uvr_dir
from task3_uvr.evaluate import split_clips
from task3_uvr.listen_degraded import SR
from task3_uvr.mdx_inference import load_settings, model_data_dir, onnx_model, separate
from task3_uvr.measure_compensate import DEFAULT_MODEL as FINETUNED_PATH
from task3_uvr.onnx_checks import package_versions, update_results
from task3_uvr.sdr import EPS, sdr
from task3_uvr.small_nn_data import dataset_dir
from task3_uvr.small_nn_gui import with_gaps

CLIPS_CSV = Path("results/task3") / "task3_sdr_clips.csv"
SUMMARY_CSV = Path("results/task3") / "task3_uvr.csv"
RESULTS_PATH = Path("results/task3") / "task3_final_test.json"
FIGURE_PATH = Path("results/task3") / "task3_final_test.png"
EXCERPTS_DIR = Path("task3_uvr") / "artifacts" / "excerpts" / "final_test"
SMALL_NN_DIR = Path("task3_uvr") / "artifacts" / "small_nn"
COLUMNS = [
    "date", "dataset", "model", "model_hash", "variant", "split",
    "match_freq_cut", "clip", "stem", "sdr_db", "reference_energy", "seconds",
]
STEMS = ("vocals", "accompaniment")
DATASETS = {"musdb7": "clean", "musdb7_phone": "phone", "musdb7_narrowband": "narrowband"}
MIXTURE = "mixture"
BENCHMARK = "Benchmark_CentreChannel"
HQ3 = "UVR-MDX-NET-Inst_HQ_3"
FINETUNED = FINETUNED_PATH.stem
FINETUNED_HASH = "0df5b48dc3f0281d0f026fd53d63918d"
SMALL_NETS = {"musdb7": "SmallMaskNet_musdb7_noremix", "musdb7_phone": "SmallMaskNet_musdb7_phone_noremix"}
VARIANTS = {FINETUNED: "onnx", **{name: "noremix" for name in SMALL_NETS.values()}}
ROLES = ("mixture (reference)", "benchmark", "small network", "HQ 3", "fine-tuned HQ 3 (C)")
N_EXCERPT_CLIPS = 3


# -- pure functions (tested) ---------------------------------------------------
def pair_rows(rows: pd.DataFrame, dataset: str, model: str, split: str) -> pd.DataFrame:
    return rows[(rows["dataset"] == dataset) & (rows["model"] == model) & (rows["split"] == split)]


def is_measured(rows: pd.DataFrame, dataset: str, model: str, split: str, clips: list[str]) -> bool:
    """True if the pair has exactly one row per clip and stem, False if it has
    none. Anything else (some clips, duplicates) is an error: it must be
    looked at, not silently completed or recomputed."""
    found = pair_rows(rows, dataset, model, split)
    if found.empty:
        return False
    keys = list(zip(found["clip"], found["stem"], strict=True))
    if sorted(keys) != sorted((c, s) for c in clips for s in STEMS):
        raise ValueError(
            f"{model} on {dataset} {split}: {len(found)} rows, expected one per clip and "
            f"stem ({2 * len(clips)}); fix the CSV by hand before going on"
        )
    return True


def paired(after: dict[str, float], before: dict[str, float]) -> dict:
    """Per-clip change after - before, on the same clips."""
    if set(after) != set(before):
        raise ValueError("the two models were not measured on the same clips")
    diffs = np.array([after[c] - before[c] for c in sorted(after)])
    return {
        "median_difference_db": float(np.median(diffs)),
        "mean_difference_db": float(np.mean(diffs)),
        "n_improved": int(np.sum(diffs > 0)),
        "n_clips": len(diffs),
    }


def choose_small_net(scores: dict[str, dict[str, float]]) -> dict:
    """T3-08's rule between two models' validation accompaniment SDRs: the
    higher median wins; the paired comparison must agree."""
    (a, sa), (b, sb) = scores.items()
    winner, loser = (a, b) if np.median(list(sa.values())) >= np.median(list(sb.values())) else (b, a)
    comparison = paired(scores[winner], scores[loser])
    if comparison["median_difference_db"] < 0:
        raise ValueError(f"median and paired comparison disagree between {a} and {b}")
    return {
        "chosen": winner,
        "other": loser,
        "median_accompaniment_db": {m: float(np.median(list(s.values()))) for m, s in scores.items()},
        "paired_chosen_minus_other": comparison,
    }


def excerpt_clips(names: list[str], n: int = N_EXCERPT_CLIPS) -> list[str]:
    """The first n clips in sorted order: a choice that ignores their SDR."""
    return sorted(names)[:n]


def source_of(role: str, dataset: str) -> str:
    """The ticket whose run measured this test pair."""
    if role in ("mixture (reference)", "benchmark", "HQ 3"):
        return "T3-04" if dataset == "musdb7" else "T3-07"
    if role == "small network":
        return "T3-13" if dataset == "musdb7_narrowband" else "T3-08"
    return "T3-13"


# -- running models ----------------------------------------------------------------
def estimator(path: Path, settings, threads: int):
    """mix -> {'vocals', 'accompaniment'}, as UVR separates."""
    return functools.partial(separate, model=onnx_model(path, settings, threads), settings=settings)


def load(path: Path, threads: int):
    model_hash, settings = load_settings(path, path.parent / "model_data")
    return model_hash, estimator(path, settings, threads)


def small_net_path(name: str) -> Path:
    return SMALL_NN_DIR / f"{name}.onnx"


def run_pair(data_dir: Path, dataset: str, model: str, path: Path, split: str, threads: int):
    """Rows of one model on one dataset and split, and the total seconds."""
    model_hash, estimate = load(path, threads)
    if model == FINETUNED and model_hash != FINETUNED_HASH:
        sys.exit(f"{path} has hash {model_hash}, expected {FINETUNED_HASH}")
    clips = split_clips(dataset_dir(data_dir, dataset), split)
    rows, total, today = [], 0.0, datetime.date.today().isoformat()
    for i, clip in enumerate(clips, 1):
        mix = read_stereo(clip / "mixture.wav")
        start = time.perf_counter()
        out = estimate(mix)
        seconds = time.perf_counter() - start
        total += seconds
        for stem in STEMS:
            truth = read_stereo(clip / f"{stem}.wav")
            rows.append({
                "date": today, "dataset": dataset, "model": model, "model_hash": model_hash,
                "variant": VARIANTS[model], "split": split, "match_freq_cut": False,
                "clip": clip.name, "stem": stem, "sdr_db": sdr(truth, out[stem]),
                "reference_energy": float(np.sum(truth.astype(np.float64) ** 2)),
                "seconds": seconds,
            })
        print(f"  {model} {dataset} {split} {i}/{len(clips)} {clip.name}: {seconds:.1f} s", flush=True)
    return rows, total


def append_rows(rows: list[dict], total: float) -> None:
    """Append one finished pair to the per-clip CSV and its medians and means
    to the summary CSV. Existing lines are never rewritten."""
    with CLIPS_CSV.open(newline="") as f:
        if next(csv.reader(f)) != COLUMNS:
            sys.exit(f"{CLIPS_CSV}: unexpected columns")
    with CLIPS_CSV.open("a", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        for row in rows:
            writer.writerow([row[c] for c in COLUMNS])
    frame = pd.DataFrame(rows)
    first = rows[0]
    config = {
        "model": first["model"], "model_hash": first["model_hash"], "dataset": first["dataset"],
        "variant": first["variant"], "n_clips": frame["clip"].nunique(),
        "sdr": "global (MDX Challenge)", "eps": EPS, "match_freq_cut": False,
    }
    for stem in STEMS:
        values = frame.loc[frame["stem"] == stem, "sdr_db"]
        for stat, value in (("median", values.median()), ("mean", values.mean())):
            log_result(SUMMARY_CSV, task="task3_uvr", seed=0, split=first["split"],
                       metric=f"sdr_{stat}_{stem}", score=float(value),
                       duration_seconds=total, config=config)


def measure_if_missing(data_dir: Path, dataset: str, model: str, path: Path, split: str, threads: int) -> None:
    clips = [c.name for c in split_clips(dataset_dir(data_dir, dataset), split)]
    if is_measured(pd.read_csv(CLIPS_CSV, keep_default_na=False), dataset, model, split, clips):
        print(f"{model} on {dataset} {split}: already measured, not recomputed")
        return
    print(f"{model} on {dataset} {split}: measuring {len(clips)} clips", flush=True)
    rows, total = run_pair(data_dir, dataset, model, path, split, threads)
    append_rows(rows, total)
    acc = np.median([r["sdr_db"] for r in rows if r["stem"] == "accompaniment"])
    print(f"{model} on {dataset} {split}: done in {total:.0f} s, median accompaniment {acc:.2f} dB", flush=True)


def accompaniment(rows: pd.DataFrame, dataset: str, model: str, split: str) -> dict[str, float]:
    found = pair_rows(rows, dataset, model, split)
    found = found[found["stem"] == "accompaniment"]
    return dict(zip(found["clip"], found["sdr_db"].astype(float), strict=True))


def chosen_narrowband() -> str:
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    if "narrowband_small_network" not in results:
        sys.exit("Run choose-narrowband first.")
    return results["narrowband_small_network"]["chosen"]


def table_models(dataset: str, narrowband_small_net: str) -> dict[str, str]:
    small = SMALL_NETS.get(dataset, narrowband_small_net)
    return dict(zip(ROLES, (MIXTURE, BENCHMARK, small, HQ3, FINETUNED), strict=True))


# -- steps ---------------------------------------------------------------------
def choose_narrowband(data_dir: Path, threads: int) -> None:
    dataset = "musdb7_narrowband"
    for name in SMALL_NETS.values():
        measure_if_missing(data_dir, dataset, name, small_net_path(name), "validation", threads)
    rows = pd.read_csv(CLIPS_CSV, keep_default_na=False)
    choice = choose_small_net({n: accompaniment(rows, dataset, n, "validation") for n in SMALL_NETS.values()})
    choice.update(dataset=dataset, split="validation", rule="higher median accompaniment SDR (T3-08); paired comparison agrees")
    update_results(RESULTS_PATH, "narrowband_small_network", choice)
    print(json.dumps(choice, indent=2))


def measure(data_dir: Path, threads: int) -> None:
    small = chosen_narrowband()
    measure_if_missing(data_dir, "musdb7_narrowband", small, small_net_path(small), "test", threads)
    for dataset in DATASETS:
        measure_if_missing(data_dir, dataset, FINETUNED, FINETUNED_PATH, "test", threads)


def report(data_dir: Path) -> None:
    rows = pd.read_csv(CLIPS_CSV, keep_default_na=False)
    small = chosen_narrowband()
    summary = {"split": "test", "datasets": {}}
    for dataset, label in DATASETS.items():
        clips = [c.name for c in split_clips(dataset_dir(data_dir, dataset), "test")]
        models, per_clip = {}, {}
        for role, model in table_models(dataset, small).items():
            if not is_measured(rows, dataset, model, "test", clips):
                sys.exit(f"{model} on {dataset} test is not measured: run measure first")
            found = pair_rows(rows, dataset, model, "test")
            per_clip[role] = {
                stem: dict(zip(found.loc[found["stem"] == stem, "clip"],
                               found.loc[found["stem"] == stem, "sdr_db"].astype(float), strict=True))
                for stem in STEMS
            }
            models[role] = {
                "model": model,
                "model_hash": found["model_hash"].iloc[0],
                "source": source_of(role, dataset),
                "measured_on": sorted(found["date"].unique()),
                "median_db": {s: float(np.median(list(per_clip[role][s].values()))) for s in STEMS},
                "mean_db": {s: float(np.mean(list(per_clip[role][s].values()))) for s in STEMS},
            }
        summary["datasets"][dataset] = {
            "label": label,
            "n_clips": len(clips),
            "models": models,
            "c_minus_hq3": {s: paired(per_clip[ROLES[4]][s], per_clip["HQ 3"][s]) for s in STEMS},
        }
    summary["versions"] = package_versions("onnxruntime", "numpy", "pandas", "soundfile")
    update_results(RESULTS_PATH, "final", summary)
    plot(summary)
    for dataset, entry in summary["datasets"].items():
        for role, m in entry["models"].items():
            print(f"{entry['label']:10s} {role:20s} vocals {m['median_db']['vocals']:6.2f}  "
                  f"accompaniment {m['median_db']['accompaniment']:6.2f}  ({m['source']})")
        print(f"{entry['label']:10s} C - HQ 3: {entry['c_minus_hq3']}")
    print("->", RESULTS_PATH, FIGURE_PATH)


def plot(summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed order, one per model
    text, muted = "#191919", "#666666"
    datasets = list(summary["datasets"].values())
    fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=150)
    width = 0.16
    x = np.arange(len(datasets))
    for i, (role, color) in enumerate(zip(ROLES, colors, strict=True)):
        values = [d["models"][role]["median_db"]["accompaniment"] for d in datasets]
        pos = x + (i - 2) * width
        ax.bar(pos, values, width, color=color, edgecolor="white", linewidth=2, label=role, zorder=2)
        for p, v in zip(pos, values, strict=True):
            ax.annotate(f"{v:.2f}", (p, v), xytext=(0, 5 if v >= 0 else -5), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=13, color=text)
    ax.axhline(0, color=muted, linewidth=1, zorder=1)
    ax.set_xticks(x, [f"{d['label']}\n({d['n_clips']} test clips)" for d in datasets], fontsize=16, color=text)
    ax.tick_params(axis="y", labelsize=14, colors=muted)
    ax.set_xlabel("Audio of the test set", fontsize=16, color=text)
    ax.set_ylabel("Median accompaniment SDR (dB)", fontsize=16, color=text)
    ax.set_title("Final results on the test set", fontsize=20, color=text, pad=14)
    ax.grid(axis="y", color="#e5e5e5", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(muted)
    ax.spines["bottom"].set_color(muted)
    low = min(min(d["models"][r]["median_db"]["accompaniment"] for r in ROLES) for d in datasets)
    high = max(max(d["models"][r]["median_db"]["accompaniment"] for r in ROLES) for d in datasets)
    ax.set_ylim(min(0, low) - 1.5, high + 2)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH)
    plt.close(fig)


def excerpts(data_dir: Path, uvr_dir: Path, threads: int) -> None:
    small_nb = chosen_narrowband()
    hq3_path = resolve_model(HQ3, uvr_dir)
    hq3_settings = load_settings(hq3_path, model_data_dir(uvr_dir))[1]
    estimators = {
        HQ3: estimator(hq3_path, hq3_settings, threads),
        FINETUNED: load(FINETUNED_PATH, threads)[1],
        **{n: load(small_net_path(n), threads)[1] for n in {*SMALL_NETS.values(), small_nb}},
    }
    names = [c.name for c in split_clips(dataset_dir(data_dir, "musdb7"), "test")]
    clips = excerpt_clips(names)
    EXCERPTS_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for dataset, label in DATASETS.items():
        small = SMALL_NETS.get(dataset, small_nb)
        for clip in clips:
            mix = read_stereo(dataset_dir(data_dir, dataset) / "test" / clip / "mixture.wav")
            parts = [mix] + [estimators[m](mix)["vocals"] for m in (HQ3, FINETUNED, small)]
            path = EXCERPTS_DIR / f"{clip} - {label} - compare.wav"
            sf.write(str(path), with_gaps(parts).T, SR, subtype="PCM_16")
            written.append({"file": path.name, "order": ["mixture", HQ3, FINETUNED, small]})
            print("->", path, flush=True)
    update_results(RESULTS_PATH, "excerpts", {"clips": clips, "folder": str(EXCERPTS_DIR), "files": written})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["choose-narrowband", "measure", "report", "excerpts"])
    parser.add_argument("--data-dir", help="musdb7 folder (default: $ML_TEK5_MUSDB7_DIR)")
    parser.add_argument("--uvr-dir", help="UVR clone, for HQ 3 in the excerpts")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)
    if args.step == "choose-narrowband":
        choose_narrowband(data_dir, args.threads)
    elif args.step == "measure":
        measure(data_dir, args.threads)
    elif args.step == "report":
        report(data_dir)
    else:
        excerpts(data_dir, resolve_uvr_dir(args.uvr_dir), args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
