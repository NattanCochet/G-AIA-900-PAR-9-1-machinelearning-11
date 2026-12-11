# Task 3 · Ultimate Vocal Remover (UVR)

## Objective, data, inputs and outputs

- **Objective**: supervised source separation of a stereo music mixture
  into two stems, vocals and accompaniment. The model regresses the target
  stem's spectrogram (L1 on the spectrogram for the small network, L1 on the
  waveform for fine-tuning HQ 3) and is evaluated by global SDR in dB.
- **Data**: MUSDB18-7, 44100 Hz stereo 16-bit clips of 6.803 s (300,032
  samples per channel). The 94 official training clips are split by artist
  into 80 train and 14 validation clips; the 50 official test clips are kept
  for the final scores. The phone (`musdb7_phone`) and narrowband
  (`musdb7_narrowband`) copies apply a linear degradation to each stem; their
  degraded stems are the labels. See [Data (T3-03)](#data-t3-03),
  [Validation split](#validation-split) and
  [Degraded data (T3-06)](#degraded-data-t3-06).
- **Inputs**: the mixture's STFT, 4 channels (L-re, L-im, R-re, R-im) ×
  frequency bins × 256 frames: `[B, 4, 3072, 256]` for HQ 3 (n_fft 6144) and
  `[B, 4, 2048, 256]` for the small network (n_fft 4096).
- **Outputs**: the primary stem's spectrogram (Instrumental for HQ 3, Vocals
  for the small network and the benchmark); the secondary stem is
  mixture − primary. See [Inference](#inference-a-port-of-uvr-v56),
  [Small network from scratch (T3-08)](#small-network-from-scratch-t3-08) and
  [Fine-tuning HQ 3 (T3-10)](#fine-tuning-hq-3-on-degraded-audio-t3-10).
- **Evaluation**: global SDR per clip and stem, median over clips. Every
  choice is made on validation; the test set is used once, for the final
  scores. The mixture reference (the mixture as the estimate of both stems)
  is the score of doing nothing. See [SDR definition](#sdr-definition) and
  [Final results on the test set (T3-13)](#final-results-on-the-test-set-t3-13).

The findings are summed up in the [Conclusion](#conclusion) at the end.

## Installation

1. Clone UVR at tag v5.6 **outside this repository**:

   ```bash
   git clone --branch v5.6 --depth 1 https://github.com/Anjok07/ultimatevocalremovergui.git
   ```

2. Install the system dependencies. On Fedora, check which ffmpeg package is
   installed (`ffmpeg` from RPM Fusion or `ffmpeg-free` from Fedora):

   ```bash
   rpm -q ffmpeg ffmpeg-free
   ```

   Install one of them if neither is present.

3. Deactivate this repository's virtual environment, otherwise `uv` warns
   about `VIRTUAL_ENV`:

   ```bash
   deactivate
   ```

4. Copy the three files from `task3_uvr/uvr_env/` (`pyproject.toml`,
   `uv.lock`, `.python-version`) to the UVR root, then install and launch from
   there:

   ```bash
   cp task3_uvr/uvr_env/{pyproject.toml,uv.lock,.python-version} /path/to/ultimatevocalremovergui/
   cd /path/to/ultimatevocalremovergui
   uv sync
   uv run UVR.py
   ```

5. If UVR crashes at startup, apply the Wayland fix from
   [Known issues](#known-issues).

6. Download **UVR-MDX-NET Inst HQ 3** from the GUI download center.

7. For the benchmark model, copy the course's `project/uvr_my_models` folder
   to the UVR root, then run `1_create_benchmark_model.py`.

## Setup

- UVR v5.6 is cloned **outside this repository** and is not versioned here.
  It has its own `uv` environment on Python 3.10.
- Models go in `models/MDX_Net_Models/` at the UVR root:

  | Model | Source | Notes |
  | --- | --- | --- |
  | `UVR-MDX-NET-Inst_HQ_3.onnx` | GUI download center | Primary stem is **Instrumental** |
  | `Benchmark_CentreChannel.onnx` | Created by the course's `1_create_benchmark_model.py` | Use **Segment Size 256** |

- HQ 3's primary stem is the instrumental: the GUI shows
  "Instrumental Only / Vocals Only". Fine-tuning must therefore target the
  accompaniment, not the vocals.
- UVR names outputs after the input file, so running a second model
  overwrites the first model's stems. Enable
  **Settings > Additional Settings > Model Test Mode** to keep the model name
  in the output file names.

## Known issues

### Crash at startup on Fedora under Wayland

UVR crashes at startup with:

```
[xcb] Extra reply data still left in queue
```

The cause is the bundled `tkinterdnd2` drag-and-drop library. Plain Tk,
pyglet fonts and `screeninfo` work.

Fix: in `UVR.py`, line 83, set

```python
is_dnd_compatible = False
```

Drag and drop is then disabled; choose files with the **Select Input** and
**Select Output** buttons.

### Double-clicking a file in the "Selected Inputs" window

On Linux, UVR v5.6 tries to open the file's folder with macOS's `open`
command. Where that command is missing (Fedora, for example), the double-click
fails with `FileNotFoundError: 'open'`. This is harmless: processing is not
affected.

## Verification

Run on 2026-11-12, CPU only (Intel Core i7-1165G7, no CUDA), on the
7-second musdb7 test clip "Al James - Schoolboy Facination":

| Model | Time | Output stems |
| --- | --- | --- |
| UVR-MDX-NET Inst HQ 3 | 10 s | Vocals, Instrumental |
| Benchmark_CentreChannel (Segment Size 256) | < 1 s | Vocals, Instrumental |

## HQ 3 in PyTorch (T3-05)

Checks that HQ 3 can be converted with onnx2pytorch, trained for one step and
re-exported to a file UVR's onnxruntime 1.13.1 loads. The original model is
only read; its MD5 is checked before and after. Run from the repository root
(`<UVR>` is the UVR clone):

```bash
M=<UVR>/models/MDX_Net_Models/UVR-MDX-NET-Inst_HQ_3.onnx

# Steps 1-6, this repository's environment
uv run python -m task3_uvr.hq3_trainable check --model "$M"

# Load the re-exported model in UVR's environment (onnxruntime 1.13.1)
uv run --project <UVR> --no-sync python -m task3_uvr.check_onnxruntime_113 --model "$M"

# Copy it to UVR as HQ3_T3-05_step1.onnx and write its settings JSON
uv run python -m task3_uvr.hq3_trainable install --model "$M"
```

The re-exported model and its input/output go to `task3_uvr/artifacts/`
(not versioned). Results and exact library versions are in
`results/task3/task3_hq3_trainable.json`.

### Results

Run on 2026-11-12, CPU only (Intel Core i7-1165G7, 4 torch threads), torch
2.15.0, onnx 1.23.2, onnx2pytorch 0.6.0, onnxruntime 1.31.1 (and 1.13.1 for
the UVR check). The input is one random-noise spectrogram of shape
`[1, 4, 3072, 256]`, not real audio. "Identical" means the max absolute
difference is below 1e-4 times the largest absolute output (9.12).

| Step | Result |
| --- | --- |
| 1. Graph | Opset 13, IR 6, exported by PyTorch 1.9. 16,684,228 values in 220 initializers, of which 8,352 are BatchNorm running statistics. Operators: Relu 66, Conv 40, BatchNormalization 27, MatMul 22, Add 11, ConvTranspose 5, Mul 5, Transpose 2 |
| 2. Conversion | No error. 166 trainable tensors, 16,675,876 values: every weight except the BatchNorm statistics |
| 3. Parity, onnxruntime vs PyTorch | Max abs diff 8.0e-5 (relative 8.8e-6): identical |
| 4. Gradient step (L1 loss, Adam, lr 1e-5) | All 166 tensors get a non-zero gradient; all 166 change after the step |
| 5. Re-export (opset 17, IR 8) | 166 of 220 initializers differ from the original (the 54 BatchNorm statistics do not). PyTorch vs onnxruntime 1.31: max abs diff 7.0e-5 (relative 7.7e-6). onnxruntime 1.13.1 loads it: max abs diff 7.7e-5 (relative 8.5e-6) |
| 6. UVR settings | Hash `55657dd70583b0fedfba5f67df11d711`: compensate 1.022, dim_f 3072, dim_t 8 (256 frames), n_fft 6144, primary stem Instrumental |

The whole check takes about 40 s, with a peak memory of 6.7 GB (the backward
pass on one full-size spectrogram takes 13 s). The re-exported model is
installed in UVR as `HQ3_T3-05_step1.onnx`, hash
`fac837f566082189e25ab946a13e6d27`, with HQ 3's settings.

### Notes for fine-tuning (T3-10)

- **Keep BatchNorm in eval mode.** In train mode the output on the same input
  changes by 2.6 times the largest output value, because BatchNorm uses the
  batch's statistics instead of HQ 3's running averages.
- **Ignore the `_initializer_*` buffers.** onnx2pytorch keeps a copy of every
  original initializer as a buffer (16.7 M values). The forward pass uses the
  parameters; the export check confirms the updated weights are exported.
- **Export with opset 17 and the legacy exporter** (`dynamo=False`).
  onnxruntime 1.13.1 supports at most opset 17 and IR version 8. The legacy
  exporter is deprecated since PyTorch 2.9, so check it still exists in the
  Colab version, and rerun `check_onnxruntime_113` on every exported model.
- **One step moves the output a lot.** On the noise input, one Adam step at
  lr 1e-5 changed the output by up to 35% of its largest value. Use a small
  learning rate.
- **Give every fine-tuned model a new file name.** Its hash changes, so it
  needs its own `model_data/<hash>.json` with HQ 3's settings, and UVR
  caches hashes by file path until it restarts.

## Data (T3-03)

MUSDB18-7 is a free preview of MUSDB18 with one short excerpt per song. The
course's `0_download_data.py` downloads it and converts it to WAV **outside
this repository**, in the course project's `uvr_my_models/data/musdb7/`:

```
musdb7/
  train/<artist> - <title>/{mixture,vocals,accompaniment}.wav   94 clips
  test/<artist> - <title>/{mixture,vocals,accompaniment}.wav    50 clips
```

The course script builds `accompaniment.wav` as `mixture - vocals`. No audio
is versioned. The degraded copies (`musdb7_phone/`, `musdb7_narrowband/`)
are covered in [Degraded data (T3-06)](#degraded-data-t3-06).

### Check

Give the `musdb7` folder as an argument, or set `ML_TEK5_MUSDB7_DIR`:

```bash
export ML_TEK5_MUSDB7_DIR=<course project>/2_3_uvr/uvr_my_models/data/musdb7
uv run python -m task3_uvr.check_data
```

For every clip it checks that the three files exist, are 44100 Hz stereo and
have the same length. It reports the duration. It checks that
`mixture - vocals - accompaniment` stays within WAV rounding: a max absolute
residual of 1e-3 or less, and a residual energy of at most -60 dB relative to
the mixture. The audio is only read. The summary goes to
`results/task3/task3_data_check.json`, and the exit code is 1 on any anomaly.

Results on 2026-11-13:

| Split | Clips | Artists | Format | Duration per clip | Max abs residual | Anomalies |
| --- | --- | --- | --- | --- | --- | --- |
| train | 94 | 66 | 44100 Hz, stereo, 16-bit PCM | 6.803 s (300,032 samples) | 0 | none |
| test | 50 | 45 | 44100 Hz, stereo, 16-bit PCM | 6.803 s (300,032 samples) | 0 | none |

- The clips last 6.803 s, not the 7 s the dataset name suggests.
- The residual is exactly 0: subtracting two 16-bit signals gives a value
  that 16-bit PCM stores exactly, and no accompaniment sample was clipped.
- 4 training mixtures reach 16-bit full scale and are probably clipped in the
  source: Giselle - Moss, Jay Menon - Through My Eyes, Music Delta - Beatles
  and The Districts - Vermont. They are kept.

### Artists in both the official training and test sets

The official split does not separate artists. 4 artists have clips in both
training and test sets:

| Artist | Train | Test |
| --- | --- | --- |
| Hollow Ground | Left Blind | Ill Fate |
| Skelpolu | Human Mistakes, Together Alone | Resurrection |
| The Long Wait | Back Home To Blue | Dark Horses |
| Triviul | Angelsaint, Dorothy | Widow (as "Triviul feat. The Fiend") |

The official test set is left unchanged. Test scores may be slightly
optimistic for these 4 artists (5 of the 50 test clips).

### Validation split

The validation set is taken from the official **training** clips only. The
test set is never used for tuning.

```bash
uv run python -m task3_uvr.make_split            # --seed 0 --fraction 0.15
```

The script runs the data check again and writes nothing if any clip fails.
It groups clips by artist: the folder name before `" - "`, with `feat.` guests
and a trailing `(...)` removed, so `Triviul feat. The Fiend` counts as
`Triviul`. It sorts the artists and shuffles them with
`numpy.random.default_rng(0)`. It then adds whole artists, in that order,
while the validation set stays at or below `round(0.15 × 94) = 14` clips.
No artist is in both the training and validation lists.

| List | File | Clips | Artists |
| --- | --- | --- | --- |
| Training | `task3_uvr/splits/train.json` | 80 | 56 |
| Validation | `task3_uvr/splits/validation.json` | 14 (14.9%) | 10 |
| Test (official, unchanged) | `musdb7/test/` | 50 | 45 |

Two of the validation artists, Skelpolu and The Long Wait, also have clips in
the official test set.

## SDR evaluation (T3-04)

`task3_uvr/evaluate.py` measures the SDR of MDX-Net ONNX models on
MUSDB18-7 without the GUI. The issue calls the script `4_evaluate.py`;
`python -m` needs a valid module name, hence `evaluate.py`.

```bash
export ML_TEK5_MUSDB7_DIR=<course project>/2_3_uvr/uvr_my_models/data/musdb7
export ML_TEK5_UVR_DIR=<UVR>    # only read: models and model_data

uv run python -m task3_uvr.evaluate \
    --models UVR-MDX-NET-Inst_HQ_3 Benchmark_CentreChannel \
    --splits validation test
```

- `--models` takes ONNX paths, or names in `<UVR>/models/MDX_Net_Models/`.
- The mixture reference is always added, unless `--no-mixture` is given.
- Validation uses `task3_uvr/splits/validation.json`; test uses every clip in
  `musdb7/test/`.
- `--dataset` picks `musdb7` (default) or a degraded copy next to it,
  `musdb7_phone` or `musdb7_narrowband` (T3-06, T3-07).
- Per-clip rows go to `results/task3/task3_sdr_clips.csv`: dataset, model, hash,
  split, clip, stem, SDR, reference energy, separation time. Median and mean
  SDR per dataset, model, split and stem go to `results/task3/task3_uvr.csv`, with
  the dataset in the `config` column (rows written before T3-07 have none and
  are on `musdb7`).

**Use the validation split for model selection, early stopping and any
other tuning. The test scores are for final reporting only.**

### Inference: a port of UVR v5.6

`task3_uvr/mdx_inference.py` ports `SeperateMDX` (`separate.py`) and the
STFT of `lib_v5/tfc_tdf_v3.py`. It runs in this repository's environment:
onnxruntime 1.31.1 and torch 2.15 CPU, not UVR's 1.13.1.

- **Settings** are read from the model's hash, as UVR does: the MD5 of the
  file's last 10 MB, looked up in `model_data/<hash>.json`, then in
  `model_data.json`.
- **STFT**: hop 1024, periodic Hann window, `center=True`. Only the first
  `dim_f` bins go to the model, and bins 0–2 are zeroed. The inverse
  STFT puts the missing bins back as zeros.
- **Chunking**: `n_fft/2` zeros are added at the start, and zeros at the end
  up to whole chunks. A chunk is `1024 × (segment − 1)` samples. With
  overlap "Default" the step is `chunk − n_fft`, and chunks are cross-faded
  with a Hann window and a divider. The result is trimmed and cut to the
  input length. A 6.8 s clip takes 3 chunks.
- **Stems**: primary = model output × `compensate`; secondary = mixture −
  primary. CSV rows always use "vocals" and "accompaniment", whatever the
  model's primary stem (Instrumental for HQ 3, Vocals for the benchmark).
- **Supported settings**: segment size = `dim_t` (UVR then uses
  onnxruntime), overlap Default, batch size 1, no denoise, no pitch shift,
  no secondary model. Other settings raise an error. `margin` and `chunks`
  are assigned by UVR v5.6 but never read by `SeperateMDX.demix`.
- **Match Freq Cut** (`--match-freq-cut`, off by default): the secondary
  stem becomes the mixture sent through the STFT round trip without the
  model (overlap 0.02, no compensate) minus the primary stem. This removes
  the mixture's content below about 21 Hz from the secondary stem. On Al
  James that is −31 dB of the mixture's energy, mostly a DC offset of
  −0.0013. The reference GUI run had this option off (see below), so this
  path is **not checked against GUI output**. UVR's `data.pkl` showed it as
  on, but it was saved on 2026-11-12, before the 2026-11-13 reference run.

### SDR definition

The global SDR of the Music Demixing Challenge, per stem and clip:

    SDR = 10 log10((Σ s² + ε) / (Σ (s − ŝ)² + ε)),   ε = 1e-7

The sums run over both channels and all samples. A perfect estimate gives
about 10 log10(Σ s² / 1e-7) instead of infinity, and a silent stem with a
silent estimate gives 0 dB. Reasons for this choice:

- museval's SDR is the median over 1 s frames, so a 6.8 s clip would give
  only about 7 values.
- museval drops frames where the reference is silent, which vocals often
  are. The global SDR is always defined.
- It is cheap and has no dependencies.

The CSV's `reference_energy` column flags clips with almost silent vocals,
where the vocal SDR means little. The **mixture reference** uses the
mixture as the estimate of both stems. It gives the score of doing nothing,
so a model is only useful above it.

### Comparison with the GUI

`task3_uvr/compare_gui.py` runs the pipeline on the GUI's input and compares
the outputs. The reference run is HQ 3 on the test clip "Al James -
Schoolboy Facination", with Segment Size 256, Overlap Default, CPU, 16-bit
PCM output and no normalization:

```bash
uv run python -m task3_uvr.compare_gui --gui-dir <folder with the GUI's WAVs>
```

Results are in `results/task3/task3_gui_compare.json`. The clip has 300,032 × 2 =
600,064 samples per stem.

| Stem | Max abs diff, float output | Samples differing after 16-bit conversion | SDR vs GUI (16-bit) | SDR vs ground truth, GUI / pipeline |
| --- | --- | --- | --- | --- |
| Accompaniment (primary) | 3.07e-5 (1.0 LSB) | 693, by 1 LSB | 97.4 dB | 11.564 / 11.564 dB |
| Vocals (secondary) | 3.06e-5 (1.0 LSB) | 687, by 1 LSB | 96.3 dB | 10.447 / 10.447 dB |

The pipeline reproduces the GUI. The GUI writes 16-bit PCM, so a float
output differs from it by up to half an LSB, 1.5e-5. Once written as 16-bit
PCM the same way UVR does (`soundfile`, `PCM_16`), 99.9% of samples are
identical. The others are off by one LSB (3.05e-5). Floating-point
differences between onnxruntime 1.31.1 + torch 2.15 and UVR's onnxruntime
1.13.1 put those samples on the other side of a rounding boundary; T3-05
measured those runtime differences at about 1e-5 on this model. No sample
is above full scale, so clipping plays no part.

With Match Freq Cut on, the vocals differ from the GUI by up to 1.1e-2
(28 dB SDR against the GUI), which shows that the GUI run had it off.
Its SDR against the ground truth is 10.508 dB instead of 10.447 dB.

### Results

Run on 2026-11-13, CPU only (Intel Core i7-1165G7), onnxruntime 1.31.1,
torch 2.15.0, Match Freq Cut off. Median global SDR in dB per clip; the
means are in `results/task3/task3_uvr.csv`, the per-clip values in
`results/task3/task3_sdr_clips.csv`.

| Model | Split | Clips | Vocals | Accompaniment | Separation time |
| --- | --- | --- | --- | --- | --- |
| Mixture (reference) | validation | 14 | −3.83 | 3.83 | — |
| Benchmark_CentreChannel | validation | 14 | −3.92 | 0.27 | 1.4 s |
| UVR-MDX-NET Inst HQ 3 | validation | 14 | **10.57** | **14.26** | 168 s |
| Mixture (reference) | test | 50 | −4.49 | 4.49 | — |
| Benchmark_CentreChannel | test | 50 | −4.10 | 0.30 | 5.4 s |
| UVR-MDX-NET Inst HQ 3 | test | 50 | **10.15** | **14.66** | 547 s |

The full run (3 models × 64 clips) took 12 min 08 s, with a peak memory
of 3.0 GB. HQ 3 takes about 11 s per clip; the other two are negligible.

- **Mixture reference.** With the mixture as the estimate, the vocal SDR is
  10 log10(V/A) and the accompaniment SDR is 10 log10(A/V), where V and A
  are the stem energies. The two medians are therefore exact opposites. The
  vocals are about 4 dB quieter than the accompaniment.
- **HQ 3** improves on the mixture reference by about 14.5 dB on vocals and
  10 dB on accompaniment. It does better than the reference on all 64 vocal
  scores and on 63 of 64 accompaniment scores. The exception is
  "PR - Happy Daze" (test), whose vocals are almost silent: the mixture is
  already 22.0 dB from the accompaniment, and HQ 3 gets 19.6 dB.
- **Benchmark_CentreChannel** does worse than doing nothing on accompaniment
  (0.3 dB against 3.8–4.5 dB; better on only 2 of 64 clips). It takes the
  centre of the stereo image as vocals, so everything mixed centre, such as
  bass and kick, leaves the accompaniment. Its vocals are close to the
  mixture reference.
- **Near-silent vocals.** The two "PR - …" test clips have the lowest vocal
  energy (`reference_energy` 74 and 140, against 612 for the next one).
  Their vocal SDRs (HQ 3: −2.4 and 2.8 dB) say little about separation
  quality and pull the means down, which is why the medians are reported.
- **Validation and test are close** for HQ 3 (within 0.5 dB). As said above,
  later choices between models use the validation split only.

## Degraded data (T3-06)

Fine-tuning targets degraded audio: a song played in a room and recorded
with a phone. **The degraded stems are the new labels.** The task is to
separate a phone recording, not to restore the clean sound.

`task3_uvr/degradation.py` ports the course's `5_degrade_data.py` and
`src/degradation.py`. For each clip, one random draw of settings, seeded by
the clip name, gives a synthetic room reverb: exponentially decaying noise,
mixed with the dry signal in proportion `wet`. A 4th-order Butterworth
band-pass follows. The same chain, with the same settings and impulse
response, is applied to the vocals and to the accompaniment separately. The
mixture is their sum. One common gain per clip, at most 1, keeps the loudest
of the three files at or below 0.9. It was 1 for every clip of both
variants.

```
<course project>/2_3_uvr/uvr_my_models/data/
  musdb7/                 clean clips (T3-03)
  musdb7_phone/           made by the course script
  musdb7_narrowband/      made by task3_uvr.degradation
    {train,test}/<clip>/{mixture,vocals,accompaniment}.wav, degradation.json
```

### Commands

```bash
export ML_TEK5_MUSDB7_DIR=<course project>/2_3_uvr/uvr_my_models/data/musdb7

# Course dataset, from its own folder and with UVR's environment
cd <course project>/2_3_uvr/uvr_my_models
uv run --no-sync --project ../../external/ultimatevocalremovergui python 5_degrade_data.py
cd -

# This repository
uv run python -m task3_uvr.degradation make narrowband   # -> musdb7_narrowband/
uv run python -m task3_uvr.degradation verify phone      # recompute vs musdb7_phone/
uv run python -m task3_uvr.check_degraded phone narrowband
uv run python -m task3_uvr.listen_degraded listen        # -> task3_uvr/artifacts/listen/
uv run python -m task3_uvr.listen_degraded figure        # -> results/task3/task3_degradation_spectrograms.png
```

`--data-dir` replaces `ML_TEK5_MUSDB7_DIR`. A variant is written to
`<musdb7 parent>/musdb7_<variant>/`. Like the course script, `make` skips
clips that already have `degradation.json`, written last, so an interrupted
run can be resumed. It never overwrites the course's `musdb7_phone/`;
`--overwrite` redoes finished clips.

### Why the degradations must stay linear

The reverb is a convolution and the band-pass a linear filter, so
`degrade(vocals + accompaniment) = degrade(vocals) + degrade(accompaniment)`.
The degraded mixture is then exactly the sum of the degraded stems, which is
what makes those stems valid labels: a model given the degraded mixture can
reach them exactly. Noise, clipping or compression are not linear. Applied
to the mixture, they would make it differ from the sum of the stems by an
amount no label accounts for. Applied to each stem, they would give a
mixture that no single recording could produce. They are left out.

### Variants

One uniform draw per setting and clip, in this order:

| Setting | phone (course) | narrowband (new) |
| --- | --- | --- |
| Reverb decay `rt60` | 0.3–1.0 s | 0.8–1.5 s |
| Reverb share `wet` | 0.2–0.5 | 0.4–0.7 |
| Band-pass low cut | 100–300 Hz | 300 Hz (fixed) |
| Band-pass high cut | 3000–5000 Hz | 3400 Hz (fixed) |
| Seed | `[0, crc32(clip)]`, as the course | `[0, crc32(clip), crc32("narrowband")]` |

- **phone** is the course's "phone recording".
- **narrowband** is a phone call: the fixed 300–3400 Hz telephone band, in
  a larger, more reverberant room. Its seed adds the variant name, so its
  reverb is an independent draw rather than the phone one stretched.

Each `degradation.json` written by this repository holds the four settings,
the variant name, its ranges, the seed and the gain. The course's files hold
the four settings only.

### Checks

`verify phone` recomputes all 144 clips in memory and compares them with the
course files, as the 16-bit integers `soundfile` writes. Results are in
`results/task3/task3_degraded_data.json`, run on 2026-11-20:

- The settings in every `degradation.json` are identical.
- The audio differs by at most **1 LSB**, on 71,691 of 259,227,648 samples
  (0.03%). Before the 16-bit write, the floats differ by at most 9e-8
  (0.003 LSB) between UVR's environment (numpy 1.23.5, scipy 1.11.4) and
  this one (numpy 2.5.4, scipy 1.18.1). Those few samples sit on a rounding
  boundary.

`check_degraded` compares each degraded copy with `musdb7`. It checks:

- the same clip names, split by split;
- 44100 Hz, stereo, and the clean clip's length;
- `degradation.json` present, with the settings;
- `|mixture − vocals − accompaniment| ≤ 2 LSB`. Each file is rounded to
  16 bits on its own, so up to 1.5 LSB is expected;
- no sample at 16-bit full scale.

| Variant | Split | Clips | Anomalies | Max residual | Max peak | Median level drop: mixture / vocals / accompaniment |
| --- | --- | --- | --- | --- | --- | --- |
| phone | train | 94 | none | 1 LSB | 0.822 | 5.5 / 3.1 / 7.1 dB |
| phone | test | 50 | none | 1 LSB | 0.633 | 5.7 / 2.9 / 8.0 dB |
| narrowband | train | 94 | none | 1 LSB | 0.652 | 6.8 / 3.7 / 9.1 dB |
| narrowband | test | 50 | none | 1 LSB | 0.617 | 7.5 / 3.7 / 10.3 dB |

The level drop is `10 log10(clean energy / degraded energy)` per clip. The
accompaniment loses more than the vocals, because the band-pass removes the
bass and the highs. **Going by these medians, the vocals are therefore 4–5 dB
(phone) and 5–7 dB (narrowband) louder relative to the accompaniment than in
the clean mixtures**, which changes the mixture reference of T3-07.

![Mixture spectrograms: clean, phone and narrowband](../results/task3/task3_degradation_spectrograms.png)

### Validation split

The degraded copies keep the clip names, so `task3_uvr/splits/train.json`
and `task3_uvr/splits/validation.json` apply to them unchanged. The same
artists stay out of training, and the test set is still never used for
tuning.

## Reference scores (T3-07)

HQ 3, the benchmark and the mixture reference on the two degraded datasets,
next to the clean scores of T3-04 (not rerun). On degraded data **the labels
are the degraded stems**. These scores are the baseline for every later
model (T3-08 small network, T3-10 fine-tuning).

```bash
export ML_TEK5_MUSDB7_DIR=<course project>/2_3_uvr/uvr_my_models/data/musdb7
export ML_TEK5_UVR_DIR=<UVR>

for dataset in musdb7_phone musdb7_narrowband; do
    uv run python -m task3_uvr.evaluate \
        --models UVR-MDX-NET-Inst_HQ_3 Benchmark_CentreChannel \
        --splits validation test --dataset $dataset
done
uv run python -m task3_uvr.reference_scores   # -> results/task3/task3_reference_scores.json, task3_reference_sdr.png
uv run python -m task3_uvr.make_excerpts      # -> task3_uvr/artifacts/excerpts/
```

Run on 2026-11-27, same machine and versions as T3-04 (CPU only, Intel Core
i7-1165G7, onnxruntime 1.31.1, torch 2.15.0, Match Freq Cut off). Each
dataset took about 11 min (phone 11 min 18 s, narrowband 10 min 25 s), with
a peak memory of 3.0 GB. After the run, the 384 clean rows of
`results/task3/task3_sdr_clips.csv` are identical to T3-04's, and Al James (clean,
test) is still 10.447 dB on vocals and 11.564 dB on accompaniment.

### Median SDR

Median global SDR per clip, in dB, against each dataset's own stems.
Validation has 14 clips, test 50.

| Model | Split | Vocals: clean | phone | narrowband | Accomp.: clean | phone | narrowband |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mixture (reference) | validation | −3.83 | 0.92 | 2.39 | 3.83 | −0.92 | −2.39 |
| Benchmark_CentreChannel | validation | −3.92 | 1.30 | 1.51 | 0.27 | 0.21 | −0.72 |
| UVR-MDX-NET Inst HQ 3 | validation | **10.57** | **10.47** | **8.60** | **14.26** | **8.82** | **6.08** |
| Mixture (reference) | test | −4.49 | 0.35 | 1.52 | 4.49 | −0.35 | −1.52 |
| Benchmark_CentreChannel | test | −4.10 | 0.60 | 0.95 | 0.30 | 0.04 | −0.57 |
| UVR-MDX-NET Inst HQ 3 | test | **10.15** | **9.08** | **6.65** | **14.66** | **8.25** | **5.52** |

The means and per-clip values are in `results/task3/task3_uvr.csv` and
`results/task3/task3_sdr_clips.csv`. `results/task3/task3_reference_scores.json` holds
the medians, drops and gains below.

### Drop of HQ 3 on degraded data

Median over clips of (clean SDR − degraded SDR), paired by clip, in dB. In
brackets, the number of clips whose SDR drops.

| Degraded dataset | Split | Vocals | Accompaniment |
| --- | --- | --- | --- |
| phone | validation | 0.53 (10/14) | 5.74 (14/14) |
| phone | test | 1.06 (41/50) | 6.35 (50/50) |
| narrowband | validation | 1.44 (12/14) | 7.57 (14/14) |
| narrowband | test | 3.29 (44/50) | 8.81 (50/50) |

The raw vocal SDR barely moves on phone. That is because the task got
easier for vocals, not because HQ 3 copes: the vocals are louder relative to
the accompaniment in degraded data. The median per-clip change of the mixture
reference's vocal SDR, 10 log10(V/A), is +4.8 dB on phone and +6.3 dB on
narrowband (test). Raw SDR across datasets compares different tasks; the gain
over the mixture below does not.

### Gain over the mixture reference

Median over clips of (model SDR − mixture SDR on the same dataset), in dB.
In brackets, the number of clips above the mixture.

| Model | Dataset | Split | Vocals | Accompaniment |
| --- | --- | --- | --- | --- |
| HQ 3 | clean | validation | +14.26 (14/14) | +10.57 (14/14) |
| HQ 3 | phone | validation | +8.82 (14/14) | +10.47 (14/14) |
| HQ 3 | narrowband | validation | +6.08 (13/14) | +8.60 (14/14) |
| HQ 3 | clean | test | +14.66 (50/50) | +10.15 (49/50) |
| HQ 3 | phone | test | +8.25 (50/50) | +9.08 (49/50) |
| HQ 3 | narrowband | test | +5.52 (47/50) | +6.65 (49/50) |
| Benchmark | clean | validation | +0.27 (11/14) | −3.92 (0/14) |
| Benchmark | phone | validation | +0.21 (9/14) | +1.30 (10/14) |
| Benchmark | narrowband | validation | −0.72 (4/14) | +1.51 (10/14) |
| Benchmark | clean | test | +0.30 (44/50) | −4.10 (2/50) |
| Benchmark | phone | test | +0.04 (26/50) | +0.60 (29/50) |
| Benchmark | narrowband | test | −0.57 (16/50) | +0.95 (37/50) |

**The gain on one stem equals the raw SDR of the other stem.** Both models
write the secondary stem as mixture − primary, so the vocal and accompaniment
errors are the same signal `e` (with opposite signs). With stem energies V and
A and error energy E:

    SDR_vocals − SDR_mixture,vocals = 10 log10(V/E) − 10 log10(V/A) = 10 log10(A/E) = SDR_accompaniment

and the other way round, up to ε. This holds per clip and therefore for the
medians: in the tables, HQ 3's vocal gain on clean test (+14.66) is its
accompaniment SDR (14.66). The gain table is thus not new information.
It still says the useful thing plainly: **measured against what doing nothing
gives, HQ 3's vocals lose a median 6.35 dB per clip on phone and 8.81 dB on
narrowband (test; medians 14.66 → 8.25 → 5.52 dB)**, much more than the 1.06
and 3.29 dB the raw vocal SDR suggests. Those per-clip values are the
accompaniment drops of the table above. Any later model must share this structure (secondary = mixture −
primary) for the identity to hold; otherwise report both tables.

- **HQ 3** stays well above the mixture reference on every dataset, on 47 to
  50 of 50 test clips per stem. It degrades gracefully, more on narrowband
  (300–3400 Hz, more reverb) than on phone.
- **Benchmark_CentreChannel** stays within about 1.5 dB of doing nothing on
  degraded data. Its clean accompaniment loss (−4 dB) disappears, probably
  because the band-pass removes most of the centred bass and kick that it
  wrongly takes out of the accompaniment (not measured here).

### "Before" values for T3-10

Fine-tuning (T3-10) selects models on the **validation** split. Its "before"
values are those of the original HQ 3 on the degraded validation clips:

| Dataset | Split | HQ 3 vocals | HQ 3 accompaniment | Mixture reference vocals | Mixture reference accompaniment |
| --- | --- | --- | --- | --- | --- |
| phone | validation (14 clips) | **10.47** | **8.82** | 0.92 | −0.92 |
| narrowband | validation (14 clips) | **8.60** | **6.08** | 2.39 | −2.39 |

The clean validation scores (10.57 / 14.26 dB) are the values fine-tuning
must not lose too much of. The test rows above are for final reporting only.

### Figure

![SDR per clip on the test split, by model and dataset](../results/task3/task3_reference_sdr.png)

One box per model and dataset, 50 test clips each; the box is the
interquartile range, the line the median, the whiskers 1.5 × IQR. The
outliers near −22 dB (mixture and benchmark) and the two low HQ 3 points on
clean vocals are the two "PR - …" clips with almost silent vocals (see T3-04).

### Audio excerpts

`task3_uvr.make_excerpts` writes, for three test clips and each dataset,
`task3_uvr/artifacts/excerpts/<dataset>/<clip>/` (ignored by git): the
mixture, the true vocals and accompaniment, and the HQ 3 and benchmark
outputs as 16-bit WAV. `excerpts/compare/<clip>.wav` plays the clean
mixture, then HQ 3's vocals on clean, phone and narrowband, 0.5 s apart.
`excerpts/index.md` lists every file with its SDR (equal to the CSV values).
The clips are chosen from the CSV:

| Clip | Why | HQ 3 vocals: clean / phone / narrowband |
| --- | --- | --- |
| Al James - Schoolboy Facination | reference clip of T3-04 | 10.45 / 9.39 / 7.11 dB |
| Speak Softly - Like Horses | largest HQ 3 vocal drop, clean → phone | 9.06 / 2.97 / 4.45 dB |
| Triviul feat. The Fiend - Widow | loudest vocals in clean data (+0.43 dB vs accompaniment) | 11.49 / 11.03 / 11.13 dB |

- **Speak Softly** is an outlier: its 6.1 dB vocal drop on phone is the
  largest by far (the next is 3.9 dB). Its phone settings are not extreme
  (rt60 0.67 s, wet 0.31, 288–3887 Hz), and HQ 3 does better on its
  narrowband version.
- On 9 of 50 test clips, HQ 3's raw vocal SDR is higher on phone than on
  clean, by up to 3.4 dB ("Cristina Vane - So Easy"). This is the louder
  relative vocals again: on the same clips, the gain over the mixture still
  drops.

## Small network from scratch (T3-08)

The subject asks for a small network (a few layers at most), trained from
scratch, added to the GUI and compared with the benchmark, on several
datasets, possibly with data augmentation. A poor result is acceptable if it
is analysed.

### Model

`SmallMaskNet` (`task3_uvr/small_nn.py`) has **37,746 parameters**, about
440 times fewer than HQ 3 (16.7 M). It follows UVR's MDX-Net contract: input
`[B, 4, 2048, 256]` (L-re, L-im, R-re, R-im), output the vocal spectrogram
with the same shape. UVR computes the accompaniment as mixture − vocals.

| Step | Layer | Output | Parameters |
| --- | --- | --- | --- |
| 1 | Magnitude of each channel, then `log1p` | `[B, 2, 2048, 256]` | 0 |
| 2 | Conv 3×3, 2 → 16, plus a learned bias per frequency bin, ReLU | `[B, 16, 2048, 256]` | 304 + 32,768 |
| 3 | Conv 3×3, dilation 2, 16 → 16, ReLU | same | 2,320 |
| 4 | Conv 3×3, dilation 4, 16 → 16, ReLU | same | 2,320 |
| 5 | Conv 1×1, 16 → 2, sigmoid: one mask per channel | `[B, 2, 2048, 256]` | 34 |
| 6 | Each mask multiplies the real and imaginary parts of its channel | `[B, 4, 2048, 256]` | 0 |

The receptive field is 15 bins × 15 frames, about 160 Hz × 350 ms.

Why a mask on the magnitude:

- **The output can only remove energy.** The mask lies in [0, 1], so each
  bin of the estimate is a fraction of the mixture's. A network this small
  cannot produce a spectrogram from scratch: values span several orders of
  magnitude, and real and imaginary parts swing in sign from bin to bin.
  Deciding which bins are vocal is easier. At initialisation the mask is
  about 0.5 everywhere, already a sensible estimate.
- **`log1p` of the magnitude** compresses that range before the
  convolutions, which see levels in decibel-like steps.
- **The mixture's phase is kept.** This is also the method's ceiling: where
  vocals and accompaniment overlap in a bin, no mask recovers the vocal phase.
- **A bias per frequency bin.** A convolution treats every frequency the
  same; vocals do not. The 32,768 bias values, most of the model, let each
  bin start from its own prior. The model is still convolutional in time.
- **Both channels go into the first convolution**, so the masks can use the
  stereo position, the benchmark's only cue: vocals are usually centred.

Only `Conv`, `Relu`, `Sigmoid`, `Mul`, `Add`, `Sqrt`, `Log`, `Slice` and
`Concat` reach the ONNX graph (opset 17, IR 8). UVR's onnxruntime 1.13.1
loads the export and matches PyTorch within 1.1e-5 (relative 5e-7).

### Data

- **Training**: the 80 clips of `task3_uvr/splits/train.json`, from the
  chosen dataset (`--dataset musdb7`, `musdb7_phone` or `musdb7_narrowband`).
  The labels are that dataset's own stems. All clips are loaded in memory
  (about 0.4 GB). Each step draws `--batch-size` chunks of 261,120 samples
  (5.9 s, one UVR chunk) from the 6.8 s clips.
- **`--remix`** (on by default): the vocals of one random clip over the
  accompaniment of another, each at its own random position. This gives
  80 × 80 pairs of songs instead of 80, as in the course's `make_batch`.
  **`--no-remix`**: one clip, one position, its real mixture. *This differs
  from the course*, whose `make_batch` draws the vocals and the
  accompaniment at independent positions even with `remix=False`, which is
  already a remix within the song.
- **Validation loss**: 2 fixed chunks per clip of the 14 clips in
  `task3_uvr/splits/validation.json` (seed 1234, never remixed), so 28
  chunks. Every run and every evaluation uses the same audio.
- **SDR**: the 14 validation clips and the 50 test clips, measured once after
  training. The test set never influences training or the choice of steps.

Every random draw for the batches comes from one `random.Random(seed)`. Its
state is saved in the checkpoint.

### Loss and optimisation

**L1 on the spectrogram**, not on the waveform: the mean absolute difference
between the output and the STFT of the true vocals, over the four channels.
Real and imaginary parts are compared, so phase errors count. The 3 lowest
bins of the target are zeroed, as UVR zeroes them in the input: the model
cannot act on them. The loss is in linear STFT amplitude, so loud
low-frequency bins dominate it. Adam, learning rate 1e-3, no schedule.

### Commands

Run from the repository root, with `ML_TEK5_MUSDB7_DIR` set (see
[Data (T3-03)](#data-t3-03)).

```bash
# End-to-end check on CPU (about 20 s): 20 steps of batch 2 on 4 training and
# 2 validation clips, a stop and resume at step 10, ONNX export, SDR on 2
# validation and 2 test clips. Outputs only in task3_uvr/artifacts/smoke/.
uv run python -m task3_uvr.train_small_nn --smoke

# One run
uv run python -m task3_uvr.train_small_nn --dataset musdb7_phone --no-remix \
    --steps 4000 --batch-size 8 --checkpoint <dir>/SmallMaskNet_musdb7_phone_noremix.pt

# Resume after an interruption: same command plus --resume. The settings that
# define the run (dataset, remix, batch size, lr, seed) must be the same;
# --steps may be larger, to train longer.
uv run python -m task3_uvr.train_small_nn ... --resume

# UVR's onnxruntime 1.13.1 loads the export and matches PyTorch
uv run --project <UVR> --no-sync python -m task3_uvr.check_onnx_io \
    --model task3_uvr/artifacts/small_nn/SmallMaskNet_musdb7_remix.onnx

# All loss curves in one figure
uv run python -m task3_uvr.plot_small_nn <dir>/SmallMaskNet_*_log.csv
```

Other options: `--seed`, `--lr`, `--device` (`auto` takes CUDA if there is
one), `--eval-every` (100), `--checkpoint-every` (500), `--stop-after N` (save
and stop after N steps in this session), `--sdr-splits` (none to skip the
SDR).

`--resume` continues exactly where the checkpoint stopped. The model,
optimiser, RNG states and data generator come back, and log rows written
after the checkpoint are dropped. On CPU a resumed run gives the same
weights and losses as an uninterrupted one (`tests/test_small_nn.py`). On a
GPU the batches are the same, but cuDNN may differ in the last bits. Without
`--resume`, an existing checkpoint is an error. With `--resume` and no
checkpoint, training starts from step 0, so the Colab cells always pass it.

Outputs of a run:

| File | Content | Versioned |
| --- | --- | --- |
| `<checkpoint>.pt` | Model, optimiser, RNG and data-generator state | no |
| `<checkpoint>_log.csv` | Step, mean training loss since the previous row, validation loss, training time | no |
| `<artifacts>/SmallMaskNet_<dataset>_<variant>.onnx` | Model for UVR (default `task3_uvr/artifacts/small_nn/`) | no |
| `<artifacts>/model_data/<hash>.json` | Its UVR settings: compensate 1.0, dim_f 2048, dim_t 8, n_fft 4096, primary stem Vocals | no |
| `<artifacts>/SmallMaskNet_..._io.npz` | One input and PyTorch's output, for `check_onnx_io` | no |
| `results/task3/task3_sdr_clips.csv` | Per-clip SDR, with `dataset`, `model` and `variant` (`remix`, `noremix`) | yes |
| `results/task3/task3_uvr.csv` | Median and mean SDR per split and stem, final training and validation loss | yes |
| `results/task3/task3_small_nn_loss_<dataset>_<variant>.png` | Loss curves of the run | yes |

The SDR goes through `task3_uvr.mdx_inference`, the UVR v5.6 port, with the
settings read back from the model's hash, as UVR does. Installing the model
in the GUI (T3-09) means copying the ONNX file to
`<UVR>/models/MDX_Net_Models/` and its JSON to `model_data/`.

### Colab

`task3_uvr/colab_train.ipynb` builds on `common/colab_remote_gpu_setup.ipynb`
and is shared with T3-10. It checks the GPU, mounts Drive, clones `BRANCH`
with the `GITHUB_TOKEN` secret and installs the task 3 packages as SETUP-05
does. It then unzips the data to `/content/data` and sets
`ML_TEK5_MUSDB7_DIR`. There is one cell per T3-08 run. Checkpoints, logs and
ONNX files go to `ml_tek5_checkpoints/task3/small_nn/` on Drive. Results
CSVs and figures are copied to `ml_tek5_checkpoints/task3/results/`
after every run.

The data comes from one archive, made locally and uploaded once:

```bash
uv run python -m task3_uvr.pack_data   # -> <musdb7 parent>/ml_tek5_task3_data.zip
```

It holds `musdb7/`, `musdb7_phone/`, `musdb7_narrowband/` (train and test)
and `splits/`, which is 1,586 files. It is **1.39 GB** (1.56 GB of WAV;
deflate saves only 11% on audio). Packing takes about 50 s. The script
checks the clip counts and every CRC, and refuses to write inside the
repository.

### Time per run

The smoke test takes 18 s in total, 0.58 s per step at batch 2 (CPU,
Intel Core i7-1165G7). At batch 8 a step takes **2.5 s on this CPU**:
batch drawing, STFT, forward and backward, measured over 10 steps. The
convolutions take about 126 GFLOP per step. A T4 offers 8 TFLOPS in FP32,
but batch drawing stays on the CPU and 16-channel convolutions use the GPU
poorly. Assuming a **conservative factor of 10**, a step takes about
0.25 s on a T4:

| Steps | Training on a T4 (estimate) | Plus validation, export, SDR on 64 clips |
| --- | --- | --- |
| 2,000 | 8 min | about 10 min |
| 4,000 | 17 min | about 20 min |
| 8,000 | 33 min | about 37 min |

The log's `train_seconds` column gives the real figure after the first 100
steps.

**CPU learning check** (2026-11-27, same CPU, not versioned): 300 steps of
batch 8 on musdb7 with remix, 14 min. The validation loss fell from 0.468
(step 10, measured in the batch-8 timing run) to 0.322 at step 300, and it
was still falling. The training loss stayed at the validation loss's level,
so there is no overfitting yet. Validation SDR after those 300 steps: vocals
**2.10 dB**, accompaniment **6.21 dB** (medians, 14 clips). That beats the
mixture reference (−3.83 / 3.83) and the benchmark (−3.92 / 0.27), and is far
below HQ 3 (10.57 / 14.26). Learning rate 1e-3 is therefore stable.

**Recommended: 4,000 steps per run** (32,000 chunks, about 20 min on a T4),
the Colab notebook's default. If the validation curve is still falling at
the end, raise `STEPS` and rerun the cell: the run resumes from its final
checkpoint.

### Results

Four runs of 4,000 steps (batch 8, seed 0) on a Colab GPU, about 15 min of
training each. Median global SDR in dB against each dataset's own stems, so
that the rows compare within one dataset. The reference rows come from T3-07
(`results/task3/task3_reference_scores.json`). With accompaniment = mixture −
vocals, **the gain of one stem over the mixture reference equals the raw SDR
of the other stem**, as T3-07 showed: both stems have the same error signal.
The accompaniment column is therefore also the vocal gain over doing nothing.

| Dataset | Model | Validation vocals | Validation accompaniment | Test vocals | Test accompaniment |
| --- | --- | --- | --- | --- | --- |
| musdb7 | Mixture (reference) | −3.83 | 3.83 | −4.49 | 4.49 |
| musdb7 | Benchmark_CentreChannel | −3.92 | 0.27 | −4.10 | 0.30 |
| musdb7 | HQ 3 | 10.57 | 14.26 | 10.15 | 14.66 |
| musdb7 | SmallMaskNet, remix | 3.28 | 7.57 | 3.50 | 8.44 |
| musdb7 | **SmallMaskNet, no remix** | **4.09** | **8.18** | 4.06 | 8.94 |
| musdb7_phone | Mixture (reference) | 0.92 | −0.92 | 0.35 | −0.35 |
| musdb7_phone | Benchmark_CentreChannel | 1.30 | 0.21 | 0.60 | 0.04 |
| musdb7_phone | HQ 3 | 10.47 | 8.82 | 9.08 | 8.25 |
| musdb7_phone | SmallMaskNet, remix | 4.74 | 3.24 | 4.07 | 3.57 |
| musdb7_phone | **SmallMaskNet, no remix** | **5.80** | **3.76** | 4.74 | 4.26 |

Variants are compared on validation only. The test columns are there for
reporting.

![Training and validation loss of the four runs](../results/task3/task3_small_nn_losses.png)

**The small network beats the benchmark on every validation clip**, on both
datasets, but stays far below HQ 3: by 6 dB on the accompaniment of clean
audio, by 5 dB on phone audio.

**Training without remix is better.** It beats remix on 13 of the 14
validation clips on musdb7 (median difference +0.62 dB) and on 12 of 14 on
musdb7_phone (+0.43 dB). T3-09 therefore uses the no-remix models. Possible
reasons, not tested separately:

- **Remixed songs are not realistic.** The vocals and accompaniment come from
  different songs, so they share neither key, tempo nor level. On
  musdb7_phone they also come from two different simulated rooms. The
  validation clips are real songs.
- **There is little overfitting to fix.** Remix adds variety, which helps a
  model that memorises its training songs. With 37,746 parameters, this one
  is more likely limited by its size.

The losses agree: averaged over the last 10 evaluations, remix has a lower
training loss than no remix but a higher validation loss, on both datasets.
There is one run per variant, so the size of the gap is uncertain.

Over the last 1,000 steps the validation loss was still falling slowly in
every run except musdb7 with remix, so longer runs might gain a little more.

## Fine-tuning HQ 3 on degraded audio (T3-10)

`task3_uvr/finetune.py` fine-tunes `UVR-MDX-NET-Inst_HQ_3` on one degraded
dataset and measures the validation SDR before and after, on that dataset
and on clean musdb7 (to check that it does not forget).

### Method

- **Model**: HQ 3's ONNX file, converted with onnx2pytorch (T3-05). The
  script refuses any other file (UVR hash
  `55657dd70583b0fedfba5f67df11d711`), because it uses HQ 3's settings:
  n_fft 6144, dim_f 3072, 256 frames, compensate 1.022.
- **Input**: the spectrogram UVR gives HQ 3 (`mdx_inference.model_input`,
  shared with inference). One training example is one UVR chunk of
  261,120 samples (5.9 s), at a random position in one of the 80 clips of
  `splits/train.json`.
- **Target: the accompaniment.** HQ 3's primary stem is Instrumental. The
  target is the dataset's own accompaniment, so for `musdb7_phone` it is
  the phone-degraded accompaniment.
- **Loss**: L1 in the time domain between compensate × iSTFT(output) and
  the accompaniment. This is the primary stem as UVR computes it for one
  chunk, before overlap-add. UVR's vocals are mixture − primary, so the
  vocal error is the same signal with the opposite sign: the loss trains
  both stems.
- **BatchNorm stays in eval mode** for the whole run, with HQ 3's running
  statistics (T3-05: train mode changes the output by 2.6 times its
  largest value). Every step checks it.
- **Optimisation**: Adam, lr **1e-6** after a linear warmup over 100 steps,
  gradient norm clipped to 1. On the smoke test, one step at 1e-6 moved
  the output by 0.5% of its largest value. `--freeze encoder` or
  `--freeze all-but-last-N` trains fewer layers.
- **Validation**: every 100 steps, the L1 loss and the per-chunk
  accompaniment SDR on 2 fixed chunks per validation clip (seed 1234), on
  the dataset and on clean musdb7.
- **End of the run**: export to
  `HQ3_ft_<dataset>_<tag>_s<steps>.onnx` (opset 17, legacy exporter
  `dynamo=False`). Each export has its own file name and hash, with
  `model_data/<hash>.json` holding HQ 3's settings. The script then checks
  parity with PyTorch in onnxruntime, then in onnxruntime 1.13.1 (UVR's).
  Last, it measures the global SDR on the 14 validation clips with the UVR
  port, in onnxruntime, as T3-04 and T3-07 did. The test SDR is measured
  only with `--report-test`.

### Commands

Run from the repository root, with `ML_TEK5_MUSDB7_DIR` and
`ML_TEK5_UVR_DIR` set. The script finds HQ 3 in
`<UVR>/models/MDX_Net_Models/` and onnxruntime 1.13.1 in
`<UVR>/.venv/bin/python`; `--model` and `--ort113-python` override them.

```bash
# CPU check, about 2 min and 6 GB. Run it alone, under a memory cap, so that
# running out of memory stops the command and not the editor.
systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=2G \
    uv run python -m task3_uvr.finetune --smoke

# One run (GPU)
uv run python -m task3_uvr.finetune --dataset musdb7_phone \
    --steps 2000 --batch-size 2 --device cuda --artifacts-dir <dir>

# Resume after an interruption: same command plus --resume
uv run python -m task3_uvr.finetune ... --resume

# Before/after table again, from results/task3/task3_sdr_clips.csv
uv run python -m task3_uvr.finetune_report --model HQ3_ft_musdb7_phone_lr1e-06_s2000
```

Other options: `--lr`, `--warmup-steps`, `--freeze`, `--remix`, `--seed`,
`--tag`, `--eval-every` (100), `--checkpoint-every` (250), `--stop-after N`,
`--no-sdr`, `--sdr-backend torch` (PyTorch weights on the GPU, faster; then
the original HQ 3 is also measured in PyTorch), `--report-test`. A run is
named after the settings that change the model, for example
`HQ3_ft_musdb7_phone_lr1e-06`. `--resume` refuses a checkpoint saved with
other settings.

Outputs of a run:

| File | Content | Versioned |
| --- | --- | --- |
| `<artifacts>/HQ3_ft_<run>.pt` | Model, optimiser, scheduler, RNG and data-generator state (267 MB) | no |
| `<artifacts>/HQ3_ft_<run>_log.csv` | Step, learning rate, training loss and gradient norm since the previous row, validation loss and SDR on the dataset and on clean musdb7 | no |
| `<artifacts>/HQ3_ft_<run>_s<steps>.onnx` | Fine-tuned model for UVR (67 MB) | no |
| `<artifacts>/model_data/<hash>.json` | Its UVR settings, HQ 3's | no |
| `results/task3/task3_sdr_clips.csv` | Per-clip SDR, `variant` `onnx` (or `torch`) | yes |
| `results/task3/task3_uvr.csv` | Median and mean SDR, final losses | yes |
| `results/task3/task3_finetune_before_after.csv` | Before/after table | yes |
| `results/task3/task3_finetune.json` | Run summary: settings, export checks, weight change, medians | yes |
| `results/task3/task3_finetune_loss_<run>.png` | Loss curves | yes |

### Smoke test

`--smoke` checks the whole pipeline on CPU with as little memory as
possible: 2 torch threads, batch 1, one training step, one training clip
and one validation clip. It runs in four phases, with `gc.collect()`
between them and the peak RSS of each:

1. **lr 0, forward only** (`torch.no_grad()`, no optimiser): on one
   validation chunk, the converted model's output must match HQ 3 in
   onnxruntime. The training estimate must match UVR's inference path for
   that chunk.
2. **One step at lr 1e-6**, then the checkpoint. All 166 tensors must
   change; the BatchNorm statistics must not.
3. **Resume** in a new trainer: same step, same weights.
4. **End of a run**: export, parity, onnxruntime 1.13.1, settings JSON, SDR
   of HQ 3 and of the export on one validation clip (phone and clean), and
   the before/after table.

Result on 2026-11-27 (Intel Core i7-1165G7, 15 GB RAM, torch 2.15.0,
onnx2pytorch 0.6.0, onnxruntime 1.31.1 and 1.13.1): **passed**, 124 s in
total.

| Phase | Time | Peak RSS |
| --- | --- | --- |
| 1. lr 0, forward | 10 s | 2.7 GB |
| 2. One training step (19 s for the step) | 44 s | 5.4 GB |
| 3. Resume | 0.4 s | 1.4 GB |
| 4. Export and SDR | 69 s | 5.9 GB |
| onnxruntime 1.13.1 check (subprocess) | | 3.7 GB |

Whole command (`/usr/bin/time -v`): 6.0 GB. The lr-0 output matches
onnxruntime to 9.2e-7 of its largest value. The exported model matches
PyTorch to 6.7e-7, and 7.5e-7 in onnxruntime 1.13.1. After one step the SDR
moves by +0.003 dB on phone and +0.006 dB on clean (one clip each): the
step only checks the plumbing, not learning.

An earlier smoke (two runs of 2 steps, two exports, SDR on 2 clips) also
passed, but it took 7 min and 6.2 GB with 4 threads. A second heavy
command next to it ran a 15 GB laptop out of memory, hence the cap above.

### GPU settings and time

One training step at batch 1 peaks at 5.4 GB on CPU with 2 threads (6.7 GB
with 4 threads in T3-05), most of it activations. **Batch 2** should fit
on a 16 GB GPU (T4, P100, L4), and batch 4 on a 40 GB A100. The log line at
the end of each session gives `CUDA peak`; `task3_finetune.json` stores it
as `cuda_peak_gb`.

Estimate for **2,000 steps of batch 2 on a T4**, not measured: the step
time assumes the GPU is about 25 times faster than 2 CPU threads (18.7 s
per step of batch 1). Check it against the log's `train_seconds` after the
first 100 steps:

| Part | Estimate |
| --- | --- |
| Training, about 1.5 s per step | 50 min |
| Validation every 100 steps (56 chunks each time) | 4 min |
| Checkpoints every 250 steps (267 MB to Drive) | 2 min |
| SDR in onnxruntime on CPU: 14 clips × (HQ 3 on phone, fine-tuned on phone and clean), about 25 s per clip on 2 vCPUs | 18 min |
| **Total** | **about 1 h 15 min** |

The clean musdb7 rows of the original HQ 3 are already in
`results/task3/task3_sdr_clips.csv`, so they are not measured again. The phone
rows are measured on the first run; their medians must match T3-07
(10.47 / 8.82). If they do not, the script prints a warning.

2,000 steps of batch 2 draw 4,000 chunks from 80 clips of 6.8 s, which is
about 50 passes over the training audio. If the validation loss is still
falling at the end, raise `--steps`: the run resumes from its checkpoint.

### Colab

Section 8 of `task3_uvr/colab_train.ipynb`:

1. Upload `UVR-MDX-NET-Inst_HQ_3.onnx` once to
   `ml_tek5_checkpoints/task3/models/`. The data zip from T3-08 is already
   in `ml_tek5_checkpoints/task3/`.
2. Push the branch that `BRANCH` names in section 3 of the notebook.
3. Runtime: T4 GPU. Run sections 1-5, then section 8: the first cell checks
   the model file and the GPU. The second installs onnxruntime 1.13.1 in a
   Python 3.10 environment with `uv`. The third defines `finetune()`
   (batch 2, or 4 on a GPU with more than 30 GB).
4. Run the `finetune("musdb7_phone")` cell. After a disconnect, rerun
   sections 1-5 and the same cell: it resumes from the last checkpoint.
5. Copy `ml_tek5_checkpoints/task3/results/` into the local `results/` and
   commit it. Checkpoints and ONNX files stay on Drive.

### Kaggle

Kaggle works as a fallback when Colab's GPU quota runs out: 30 GPU hours a
week, sessions of up to 12 hours. The notebook's Drive cells do not apply:

- **Accelerator**: "GPU T4 x2" (the script uses one GPU). Prefer it to
  the P100, whose compute capability 6.0 recent PyTorch builds may no
  longer support.
- **Internet**: on, in the notebook settings (it needs a phone-verified
  account), for `git clone` and `pip`.
- **Token**: Add-ons > Secrets > `GITHUB_TOKEN`, then
  `from kaggle_secrets import UserSecretsClient` and
  `UserSecretsClient().get_secret("GITHUB_TOKEN")` instead of
  `google.colab.userdata`.
- **Data**: upload `ml_tek5_task3_data.zip` and
  `UVR-MDX-NET-Inst_HQ_3.onnx` as one private Kaggle dataset. Kaggle
  unpacks the zip; the dataset appears read-only under
  `/kaggle/input/<dataset>/`. Set `ML_TEK5_MUSDB7_DIR` to its `musdb7`
  folder and pass `--model` with the ONNX path; skip the unzip cell.
- **Outputs**: only `/kaggle/working/` (20 GB) survives, and only in a
  committed run ("Save Version" > "Save & Run All"). Run the whole notebook
  that way, with `--artifacts-dir /kaggle/working/finetune`. At the end,
  copy `results/task3/task3_*` to `/kaggle/working/results/`. A 2,000-step run
  fits in one 12-hour session, so resuming across sessions is not needed.
- **onnxruntime 1.13.1**: same `uv` cell as on Colab (Kaggle's Python is
  newer than 3.10).

### Results

One run on musdb7_phone on a Colab GPU: lr 1e-6, batch 2, 2,000 steps, 64 min
of training (1.9 s per step) and 10.8 GB of GPU memory at peak. The exported
model passes the onnxruntime 1.13.1 check.

Global SDR on the 14 validation clips, in dB, against each dataset's own
stems. "Before" is the original HQ 3, with the same medians as in T3-07. Two
differences are reported because they do not say the same thing: between the
two medians, and the median over clips of each clip's own change (paired).

| Data | Stem | HQ 3 (before) | Fine-tuned on musdb7_phone | Difference of medians | Paired difference, median (mean) | Clips improved |
| --- | --- | --- | --- | --- | --- | --- |
| musdb7_phone | vocals | 10.47 | 10.89 | +0.43 | +0.10 (+0.77) | 10/14 |
| musdb7_phone | accompaniment | 8.82 | **9.26** | +0.45 | +0.10 (+0.77) | 10/14 |
| musdb7 (clean) | vocals | 10.57 | 10.46 | −0.11 | +0.01 (+0.17) | 8/14 |
| musdb7 (clean) | accompaniment | 14.26 | 14.20 | −0.06 | +0.01 (+0.17) | 8/14 |

![Training and validation loss of the fine-tuning](../results/task3/task3_finetune_loss_HQ3_ft_musdb7_phone_lr1e-06.png)

**On phone audio, the gain comes from a few clips.** The median accompaniment
SDR rises by 0.45 dB, but the typical clip gains only 0.10 dB. Five clips
carry the gain: Giselle - Moss (+5.4 dB), Sweet Lights - You Let Me Down
(+2.1), Young Griffo - Pennies (+1.4), Alexander Ross - Velvet Curtain (+1.2)
and Skelpolu - Human Mistakes (+0.8). The other nine change by at most
0.31 dB, up or down.

**On clean audio, the model forgets almost nothing.** The accompaniment median
falls by 0.06 dB. No clip loses more than 0.4 dB, and two gain more than 1 dB.

**The gain is made in the first 200 steps, then plateaus.** Three quarters of
the total drop in phone validation loss happens by step 200, and the
validation SDR barely moves afterwards. This run alone does not explain why.
T3-11 tests two hypotheses:

- **The learning rate is too low.** At 1e-6 the weights may barely move after
  the first steps.
- **There are too few training clips** (80), so more steps on the same audio
  bring nothing new.

To rebuild the table with `finetune_report`, the per-clip CSV needs the
original HQ 3 on musdb7_phone. Those rows come from T3-07 (PR #26).

For reference, HQ 3 on `musdb7_narrowband` (T3-07): vocals 8.60,
accompaniment 6.08. Choose settings on validation only. Report the test SDR
once, for the final model.

## Exploring fine-tuning settings (T3-11)

In T3-10, the gain on phone audio was made in the first 200 steps, then
stopped. T3-11 tests two possible reasons:

- **lr 1e-6 is too low** (runs A and B use 1e-5);
- **there are too few training clips** (run C turns remix on, which makes new
  mixtures from the same 80 clips).

### Runs

All runs train on `musdb7_phone` with batch 2 and a 100-step warmup. They are
in section 9 of `task3_uvr/colab_train.ipynb`, one cell per run. Each run's
settings are in its name, for example
`HQ3_ft_musdb7_phone_lr1e-05_steps1000_freeze-none_noremix`, so no run
overwrites another.

Median accompaniment SDR in dB on the 14 validation clips. The change in
brackets is against the original HQ 3. "Clips improved" counts the clips
whose SDR is higher than with the original HQ 3.

| Run | lr | Steps | Frozen | Remix | Training time | Phone | Clean | Phone clips improved | Clean clips improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original HQ 3 | | | | | | 8.82 | 14.26 | | |
| T3-10 | 1e-6 | 2,000 | none | off | 64 min | 9.26 (+0.45) | 14.20 (−0.06) | 10/14 | 8/14 |
| A | 1e-5 | 1,000 | none | off | 28 min | 9.24 (+0.42) | 14.08 (−0.19) | 8/14 | 4/14 |
| B | 1e-5 | 1,000 | encoder | off | 18 min | 9.09 (+0.28) | 14.06 (−0.20) | 9/14 | 4/14 |
| **C** | 1e-6 | 2,000 | none | on | 56 min | **9.33 (+0.51)** | 14.20 (−0.06) | **11/14** | 6/14 |

The training time is measured (`train_seconds` in `task3_finetune.json`). It
counts the training steps only, without validation, checkpoints, export or
SDR.
All runs used one Colab GPU, but **the GPU model was not recorded**, and the
step time differs between sessions (1.9 s per step for T3-10, 1.7 s for A
and C). GPU memory at peak was 10.8 GB, and 7.1 GB for B. The issue asks for
at least 4 variants: T3-10, A, B and C. Every exported model passes the
onnxruntime 1.13.1 check.

### Choosing the best model

On validation only; the test set is never used to choose.

1. Discard the runs whose clean accompaniment drops by more than about 0.2 dB
   from the original HQ 3 (14.26 dB).
2. Among the others, take the highest phone accompaniment SDR.
3. If two runs are close, prefer the one that improves more clips: in T3-10, a
   few clips carried the gain.

The last cell of section 9 prints this comparison. The test SDR is measured
once, for the chosen model.

### Results

Rule 1 keeps every run: A (−0.19 dB) and B (−0.20 dB) are right at the
limit, T3-10 and C lose 0.06 dB. Rule 2 picks **C**, which also improves the
most phone clips (11/14), so rule 3 agrees.

The medians hide how close the runs are. Below, each run is compared with
T3-10 clip by clip: the median over the 14 validation clips of each clip's
change in accompaniment SDR, in dB, with the mean in brackets.

| Run | Phone vs T3-10 | Phone clips better than T3-10 | Clean vs T3-10 | Clean clips better than T3-10 |
| --- | --- | --- | --- | --- |
| A (lr 1e-5) | −0.03 (−0.03) | 6/14 | −0.11 (+0.02) | 4/14 |
| B (lr 1e-5, encoder frozen) | −0.17 (−0.22) | 5/14 | −0.13 (−0.18) | 3/14 |
| C (remix) | +0.03 (+0.05) | 8/14 | +0.15 (+0.24) | 10/14 |

![Training and validation loss of run A](../results/task3/task3_finetune_loss_HQ3_ft_musdb7_phone_lr1e-05_steps1000_freeze-none_noremix.png)

![Training and validation loss of run B](../results/task3/task3_finetune_loss_HQ3_ft_musdb7_phone_lr1e-05_steps1000_freeze-encoder_noremix.png)

![Training and validation loss of run C](../results/task3/task3_finetune_loss_HQ3_ft_musdb7_phone_lr1e-06_steps2000_freeze-none_remix.png)

**"lr 1e-6 is too low" is not supported.** At lr 1e-5, A does not beat
T3-10 on phone audio (−0.03 dB, better on 6 of 14 clips) and it hurts clean
audio: only 4 of 14 clean clips improve on the original HQ 3. Its phone
validation loss is lowest around steps 200-400, then rises a little, so a
larger lr reaches the same plateau and then drifts.

**Freezing the encoder does not protect clean audio.** B loses as much on
clean audio as A (4 of 14 clips improved), and its phone median is the lowest
of the four runs (9.09 dB). It does save about a third of the GPU memory (7.1 GB instead of 10.8 GB) and of
the time per step (1.1 s instead of 1.7 s).

**"Too few training clips" is only weakly supported.** Remix (C) gives the
best phone median, but clip by clip it only ties T3-10 on phone audio
(+0.03 dB, better on 8 of 14 clips). Its clearest benefit is on clean audio:
+0.15 dB over T3-10, better on 10 of 14 clips. Its validation loss also
flattens after about 400 steps, as in T3-10.

**The differences are small.** Clip by clip, no run differs from T3-10 by
more than 0.2 dB (median), on 14 clips and with one run per setting, so these
trends are suggestive, not proven.

**Remix hurt the small network trained from scratch (T3-08) but helps
fine-tuning**, mostly by protecting clean audio. One possible reason, not
tested: HQ 3 has already learned real songs, so the unrealistic remixed
songs add variety without having to teach the model what a song sounds
like.

### Chosen model for T3-12

Run C: `HQ3_ft_musdb7_phone_lr1e-06_steps2000_freeze-none_remix_s2000.onnx`,
UVR hash `0df5b48dc3f0281d0f026fd53d63918d`, with HQ 3's settings in
`model_data/0df5b48dc3f0281d0f026fd53d63918d.json`. The ONNX file and its
settings are on Drive in `ml_tek5_checkpoints/task3/finetune/`; T3-12 uses a
local copy in `task3_uvr/artifacts/finetune/` (git-ignored). Its test SDR is
measured once, in T3-13.

## Small network in the GUI (T3-09)

The two no-remix models of T3-08, the best on validation, run in UVR like any
other MDX-Net model.

### Install

```bash
uv run python -m task3_uvr.install_small_nn --uvr-dir <UVR>
```

This copies each ONNX file to `<UVR>/models/MDX_Net_Models/` and its settings
to `model_data/<hash>.json`, where UVR finds them from the model's hash. It
never replaces a file: if a different file with the same name exists, it stops
before copying anything. To install other models, give their ONNX paths.

### Process a clip

1. Start UVR. If it was open during the install, restart it.
2. Choose the process method **MDX-Net** and the model.
3. Set **Segment Size 256** and **Overlap Default**, with **GPU Conversion**
   off, WAV output and **PCM_16**.
4. Turn on **Settings > Additional Settings > Model Test Mode**. Every clip's
   input is called `mixture.wav`, so the model name keeps the outputs apart.
5. Select the input and the output folder, then **Start Processing**.

### Comparison with the pipeline and the other models

Run on the test clip "Al James - Schoolboy Facination", clean and phone:

```bash
uv run python -m task3_uvr.small_nn_gui --gui-dir <folder with the GUI's WAVs>
```

**The small networks work the same inside UVR.** On the same input, the GUI's
16-bit output differs from our pipeline's by at most 1 LSB, on at most 80 of
the 600,064 samples of a stem. The benchmark's output is identical.

SDR in dB against the dataset's own stems, on this one test clip (for
illustration, not for choosing a model). The HQ 3 rows, and the benchmark on
phone audio, come from our pipeline; the other rows were also made in the GUI
and have the same SDR to 0.01 dB.

| Audio | Model | Vocals | Accompaniment | Also made in the GUI |
| --- | --- | --- | --- | --- |
| Clean | Benchmark_CentreChannel | −0.46 | 0.65 | yes |
| Clean | SmallMaskNet, no remix | 3.43 | 4.55 | yes |
| Clean | HQ 3 | 10.45 | 11.56 | T3-04 |
| Phone | Benchmark_CentreChannel | 2.13 | 0.16 | no |
| Phone | SmallMaskNet (phone), no remix | 5.19 | 3.22 | yes |
| Phone | HQ 3 | 9.39 | 7.42 | no |

The numbers are in `results/task3/task3_small_nn_gui.json`.

### What one hears

`task3_uvr/artifacts/listen_small_nn/` (not versioned) has one "compare" file
per clip, with 0.5 s of silence between the parts: the mixture, then the vocals
of the benchmark, of the small network and of HQ 3.

These are the subjective impressions of one listener, on one clip.

**Clean file:**

1. Mixture: fine.
2. Benchmark vocals: quieter than the mixture. The voice and the instruments
   both start to sound a little muffled, and the instruments are still audible.
3. Small-network vocals: much more muffled, as if the singer were in another
   room, and the instruments are almost inaudible.
4. HQ 3 vocals: no instruments audible, and almost as loud as the benchmark
   part. Since the instruments are gone, the voice stands out.

**Phone file:** every part sounds worse than in the clean file, and
instruments can be heard in all of them.

- Instruments, from loudest to quietest: mixture, benchmark, HQ 3, small
  network. The small network leaves the fewest instruments here, but it sounds
  the worst.
- Overall listening quality follows the same order, best first: mixture,
  benchmark, HQ 3, small network.

**Overall preference, both files:** mixture, then benchmark vocals, then HQ 3
vocals, then small-network vocals.

#### Why the ear and the SDR disagree

By SDR, HQ 3 beats the small network, which beats the benchmark. By ear, the
benchmark comes first and the small network last.

The global SDR puts two kinds of error in one number: **interference**
(instruments left in) and **artifacts** (a damaged voice). The benchmark leaves
instruments in but keeps the voice much clearer. The small network's mask
removes more of them but muffles the voice, which the ear tolerates badly. This
is why the subject asks for audio excerpts in addition to a score.

A possible extension is museval, whose SIR (interference) and SAR (artifacts)
would separate the two. It was not run here.

## Fine-tuned model in the GUI (T3-12)

The model chosen in T3-11, run C
(`HQ3_ft_musdb7_phone_lr1e-06_steps2000_freeze-none_remix_s2000.onnx`, UVR
hash `0df5b48dc3f0281d0f026fd53d63918d`), runs in UVR like any other MDX-Net
model. It is already exported to ONNX (T3-10's `finetune`) and passes the
onnxruntime 1.13.1 check.

### Compensate

UVR multiplies the model's output by `compensate` (1.022 for HQ 3).
Fine-tuning may change the output's scale, so the factor is measured again,
on the 14 validation clips:

```bash
uv run python -m task3_uvr.measure_compensate --dataset musdb7_phone
uv run python -m task3_uvr.measure_compensate --dataset musdb7
uv run python -m task3_uvr.measure_compensate --dataset musdb7 --model <UVR>/models/MDX_Net_Models/UVR-MDX-NET-Inst_HQ_3.onnx
```

The model runs as in UVR with compensate 1. Both stems' SDR then has a
closed form in the factor, so a fine grid costs nothing. The factor measured
is the one with the **highest mean SDR over the clips**. Two others are
reported: the median of each clip's best factor, and the pooled
least-squares factor, which the loudest clips dominate.

Median accompaniment SDR in dB at each factor; in brackets, the median over
clips of each clip's change from 1.022, and the clips that improve.

| Model, audio | 1.022 | Best mean SDR | Median of the clips' best | Pooled least squares |
| --- | --- | --- | --- | --- |
| C, phone | 9.33 | 0.991: 9.30 (+0.004, 7/14) | 1.002: 9.32 (+0.011, 8/14) | 0.945: 9.14 (−0.112, 5/14) |
| C, clean | 14.20 | 1.015: 14.21 (+0.004, 9/14) | 1.017: 14.21 (+0.004, 9/14) | 1.007: 14.21 (−0.007, 5/14) |
| HQ 3, clean | 14.26 | 1.016: 14.27 (+0.000, 7/14) | 1.019: 14.26 (+0.001, 10/14) | 1.000: 14.25 (−0.034, 4/14) |

On HQ 3 the method finds 1.016-1.019, close to UVR's 1.022, which supports
it. For C, every factor tried changes the SDR by at most 0.03 dB, and 1.022
keeps the best phone median. **Compensate stays at 1.022**, so C's settings
are exactly HQ 3's, the value it was trained with (the loss uses
compensate × output). The numbers are in
`results/task3/task3_finetune_compensate.json`.

### Install

```bash
uv run python -m task3_uvr.install_finetuned --uvr-dir <UVR>
```

It copies the ONNX file from `task3_uvr/artifacts/finetune/` and its settings
(`model_data/<hash>.json`) with the same rules as `install_small_nn` (shared
code: `task3_uvr/uvr_install.py`). No file is ever replaced, the settings must
be HQ 3's, and a model with HQ 3's own hash is refused. In our UVR folder, it
added exactly these two files; the other 23, HQ 3 and `model_data.json`
included, are byte for byte the same.

### Process a clip

As for the small network (T3-09): MDX-Net, Segment Size 256, Overlap Default,
GPU Conversion off, WAV PCM_16, Model Test Mode on. The input is
`musdb7_phone/test/Al James - Schoolboy Facination/mixture.wav`, processed
once with `HQ3_ft_musdb7_phone_lr1e-06_steps2000_freeze-none_remix_s2000` and
once with UVR-MDX-NET Inst HQ 3, into one output folder outside the
repository.

### Comparison with the pipeline and HQ 3

```bash
uv run python -m task3_uvr.finetune_gui --gui-dir <folder with the GUI's WAVs>
```

**The fine-tuned model works the same inside UVR.** For both models, the
GUI's 16-bit output differs from our pipeline's by at most 1 LSB, on at most
591 of the 600,064 samples of a stem (SDR against the GUI ≥ 90 dB). The GUI
gives the same SDR as the pipeline to 0.01 dB.

SDR in dB against the clip's own phone stems, on this one test clip (for
illustration, not for choosing a model):

| Audio | Model | Vocals | Accompaniment |
| --- | --- | --- | --- |
| Phone | HQ 3 | 9.39 | 7.42 |
| Phone | Fine-tuned (C) | **9.54** | **7.57** |

The fine-tuned model gains 0.15 dB on both stems, in line with its
validation gain. The HQ 3 row matches T3-09's. The numbers are in
`results/task3/task3_finetune_gui.json`.

### What one hears

`task3_uvr/artifacts/listen_finetune/Al James - Schoolboy Facination - phone -
compare.wav` (not versioned) has, with 0.5 s of silence between the parts:

1. the phone mixture;
2. HQ 3 vocals;
3. fine-tuned (C) vocals.

- All three parts sound somewhat muffled. The mixture (part 1) is less
  muffled than parts 2 and 3.
- HQ 3 vocals (part 2) and C vocals (part 3): no instruments can be heard in
  the background, except very slightly for a very short moment at the end of
  part 2.
- Apart from that, parts 2 and 3 sound almost identical.

On this clip, C is 0.15 dB above HQ 3 by SDR, and the two sound almost the
same.

## Final results on the test set (T3-13)

The models chosen on validation, on the 50 test clips of clean (musdb7),
phone (musdb7_phone) and narrowband (musdb7_narrowband) audio.

**The test set was used once, after the choices.** Each (model, dataset) pair
was measured on the test set once, and every choice was made on validation,
never on test: no remix for the small network (T3-08), the narrowband small
network (below), and run C with its compensate (T3-11, T3-12). One test clip,
"Al James - Schoolboy Facination", also served to check the GUI (T3-04, T3-09,
T3-12), never to choose.

### Where each test number comes from

| Measured in | Pairs |
| --- | --- |
| T3-04 (2026-11-13) | mixture, benchmark and HQ 3 on clean audio |
| T3-07 (2026-11-27, PR #26) | mixture, benchmark and HQ 3 on phone and narrowband audio |
| T3-08 (2026-11-27) | the no-remix small networks on clean and phone audio |
| T3-13 (2026-12-07) | C on the three datasets, the small network on narrowband audio |

The T3-07 rows (600 per-clip rows) were copied unchanged from PR #26's
`results/task3/task3_sdr_clips.csv`, with an empty `variant`; they were not
recomputed. `final_test measure` computes only the pairs that have no test rows
and refuses a pair that has only some.

### Narrowband small network (validation)

No small network was trained on narrowband audio. The two no-remix networks
ran on the 14 narrowband validation clips, with T3-08's rule (higher median
accompaniment SDR, and the paired comparison must agree):

| Small network | Median accompaniment SDR (dB) |
| --- | --- |
| SmallMaskNet_musdb7_noremix (clean-trained) | 1.12 |
| **SmallMaskNet_musdb7_phone_noremix** (phone-trained) | **2.81** |

The phone-trained network is better by +2.02 dB (paired median; mean +1.79),
on 12 of the 14 clips. Only it ran on narrowband test.

### Results

Median global SDR in dB on the 50 test clips, against each dataset's own
stems. The small network is the no-remix one trained on clean audio for
clean data, and the phone-trained one for phone and narrowband data.

| Audio | Model | Vocals | Accompaniment | Measured in |
| --- | --- | --- | --- | --- |
| clean | mixture (reference) | −4.49 | 4.49 | T3-04 |
| clean | benchmark | −4.10 | 0.30 | T3-04 |
| clean | small network (musdb7_noremix) | 4.06 | 8.94 | T3-08 |
| clean | HQ 3 | 10.15 | 14.66 | T3-04 |
| clean | fine-tuned HQ 3 (C) | 10.03 | 14.59 | T3-13 |
| phone | mixture (reference) | 0.35 | −0.35 | T3-07 |
| phone | benchmark | 0.60 | 0.04 | T3-07 |
| phone | small network (musdb7_phone_noremix) | 4.74 | 4.26 | T3-08 |
| phone | HQ 3 | 9.08 | 8.25 | T3-07 |
| phone | fine-tuned HQ 3 (C) | 9.58 | 8.96 | T3-13 |
| narrowband | mixture (reference) | 1.52 | −1.52 | T3-07 |
| narrowband | benchmark | 0.95 | −0.57 | T3-07 |
| narrowband | small network (musdb7_phone_noremix) | 4.53 | 2.98 | T3-13 |
| narrowband | HQ 3 | 6.65 | 5.52 | T3-07 |
| narrowband | fine-tuned HQ 3 (C) | 7.74 | 6.36 | T3-13 |

![Median accompaniment SDR of each model on the test set, by audio](../results/task3/task3_final_test.png)

### C against HQ 3, clip by clip

Median over the 50 test clips of each clip's change in SDR, C minus HQ 3, in
dB (mean in brackets). The vocals and the accompaniment give the same
differences: both stems share the same error signal.

| Audio | Paired C − HQ 3, median (mean) | Clips improved |
| --- | --- | --- |
| clean | −0.04 (−0.02) | 20/50 |
| phone | +0.22 (+0.62) | 42/50 |
| narrowband | +0.36 (+0.79) | 45/50 |

The numbers are in `results/task3/task3_final_test.json` (models with their hashes,
sources, medians and means, the paired comparison, package versions).

### How to reproduce

```bash
uv run python -m task3_uvr.final_test choose-narrowband   # validation only
uv run python -m task3_uvr.final_test measure             # test: missing pairs only
uv run python -m task3_uvr.final_test report              # JSON and figure, no model run
uv run python -m task3_uvr.final_test excerpts            # listening files
```

`measure` and `excerpts` run onnxruntime with 2 threads (`--threads`). On our
laptop, under `systemd-run --user --scope -p MemoryMax=9G`, C took about 13 s
per clip and 11 min per dataset, with a 3 GB memory peak. Run again, `measure`
skips every pair already measured.

### Excerpts

`task3_uvr/artifacts/excerpts/final_test/` (not versioned) has one file per
clip and audio: the mixture, then HQ 3 vocals, C vocals and small-network
vocals, with 0.5 s of silence between the parts. Each part is the whole
6.8 s clip. The clips are the first three test clips in sorted order, chosen
without looking at their SDR:

| Clip | Files |
| --- | --- |
| AM Contra - Heart Peripheral | `… - clean - compare.wav`, `… - phone - compare.wav`, `… - narrowband - compare.wav` |
| Al James - Schoolboy Facination | same three |
| Angels In Amplifiers - I'm Alright | same three |

The small network is the same one as in the table for each audio. HQ 3 ran
again on these clips to make the audio only; no SDR was computed from it.

### What one hears

Parts: 1 mixture, 2 HQ 3 vocals, 3 C vocals, 4 small-network vocals.

**Al James - Schoolboy Facination**

- Clean: 1 perfect. 2 no instruments, slightly quieter. 3 no instruments,
  slightly quieter than part 2. 4 very quiet, but all the elements can be
  heard.
- Phone: 1 good. 2 slightly quieter, no instruments. 3 similar to part 2.
  4 quieter than the others, instruments audible in the background.
- Narrowband: 1 slightly better than part 4 of the clean file. 2 no
  instruments, slightly quieter, and it cuts out at the word
  "classification". 3 no instruments, slightly quieter than part 2, and it
  cuts out at "classification". 4 very quiet, percussion barely audible.

**AM Contra - Heart Peripheral**

- Clean: 1 perfect. 2 no instruments, slightly quieter. 3 similar to part 2.
  4 very quiet, but all the elements can be heard.
- Phone: 1 between the clean and narrowband files. 2 no instruments.
  3 similar to part 2. 4 quiet, instruments barely audible.
- Narrowband: 1 can be heard reasonably well. 2 no instruments, slightly
  quieter. 3 similar to part 2. 4 very quiet, instruments barely audible.

**Angels In Amplifiers - I'm Alright**

- Clean: 1 perfect. 2 no instruments, slightly quieter. 3 similar to part 2.
  4 very quiet, but all the elements can be heard.
- Phone: 1 between the clean and narrowband files. 2 no instruments.
  3 similar to part 2. 4 quiet, instruments barely audible.
- Narrowband: 1 can be heard reasonably well. 2 no instruments, slightly
  quieter. 3 similar to part 2. 4 very quiet, instruments barely audible.

**Overall**

- My listening preference is clean, then phone, then narrowband.
- In general, parts 2 and 3 seem quieter than part 1. They probably are
  slightly quieter, because the instruments are gone, so the song feels less
  powerful.
- HQ 3 (part 2) and C (part 3) sound similar on every file.

### Conclusion

- **Degradation hurts HQ 3.** Its median accompaniment SDR on test falls from
  14.66 dB (clean) to 8.25 dB (phone) and 5.52 dB (narrowband).
- **The small network trained from scratch** (37,746 parameters) beats the
  mixture reference and the benchmark on every audio type, on both stems, but
  stays 2.5 to 5.7 dB of accompaniment below HQ 3 (8.94 vs 14.66 clean, 4.26
  vs 8.25 phone, 2.98 vs 5.52 narrowband). By ear it muffles the voice (T3-09)
  and sounds very quiet (T3-13); see "Why the ear and the SDR disagree".
- **Fine-tuning HQ 3 on phone audio (run C)** is level with HQ 3 on clean
  audio (paired median −0.04 dB, 20/50 clips improved) and better on phone
  (+0.22 dB, 42/50) and narrowband audio (+0.36 dB, 45/50), although it never
  saw narrowband audio in training. The gains are small: under 1 dB between
  medians (+0.71 phone, +0.84 narrowband). By ear, HQ 3 and C sound similar
  on every excerpt.
- **Limits:** one source model (HQ 3); fine-tuning on phone audio only, so
  the degradation variant was not compared for fine-tuning (T3-11); full
  MUSDB18 or another source model not tried; only 14 validation clips; the
  global SDR mixes interference and artifacts (SIR and SAR not measured); one
  listener, on 6.8 s clips.
