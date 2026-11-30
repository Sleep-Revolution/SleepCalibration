# SleepCalibration

Code to calibrate the sleep-stage predictions of an ensemble of classifiers (the `1S` single-channel ensemble shipped in `model/model_1S.pickle`) using an ensemble MLP (`EnsMLP`) with a probit / ZOI-based calibration head. The data preparation is done on the public [Sleep-EDF Expanded (Sleep-EDFx)](https://physionet.org/content/sleep-edfx/1.0.0/) dataset.

> **Status:** the code is being cleaned up. Some steps below do not yet run end to end. See [Known limitations](#known-limitations) before running anything.

---

## Pipeline overview

```
PhysioNet Sleep-EDFx (EDF files)
  │
  ├─ 1. Download ........ .config/sleepedfx/sleepedfx.py            → *_signal.edf / *_hypno.edf
  │
  ├─ 2. Features ........ .config/sleepedfx/edf_extract_transform_csv.py
  │                                                                  → one feature CSV per recording (in /data/)
  │
  ├─ 3. Ensemble preds .. inference.py  (+ model/model_1S.pickle)   → /results/sleepedfX/<patient_id>.csv
  │                                                                    (features + per-member stage probabilities)
  │
  └─ 4. Calibration ..... train.py  (+ .config/sleepedfx/preprocess.py, config.json)
                                                                     → EnsMLP checkpoints, scaler.pkl, TensorBoard logs
```

`inference.py` does **not** run the calibration model. It runs the pre-trained `1S` ensemble on the extracted features and produces the per-member probabilities (the "hypnodensity") that `train.py` then uses to learn the calibration.

---

## Repository layout

```
.
├── train.py                       # Step 4: trains the calibration model (EnsMLP / NNCbinf)
├── inference.py                   # Step 3: runs the 1S ensemble, writes per-patient hypnodensity CSVs
├── run.sh                         # Example train.py call (paths must be adapted, see Step 4)
├── requirements.txt
├── model/
│   └── model_1S.pickle            # Pre-trained 1S ensemble (sklearn pipelines, one per stage x channel)
├── .config/sleepedfx/
│   ├── sleepedfx.py               # Sleep-EDFx downloader / EDF + hypnogram loader (MNE, pyedflib, Ray)
│   ├── edf_extract_transform_csv.py # Feature extraction (tsflex, tsfresh, yasa, antropy)
│   ├── preprocess.py              # load(): builds X, y for train.py from the hypnodensity CSV
│   └── config.json                # Training configuration passed to train.py
├── src/
│   ├── model/calibration/
│   │   ├── ensmlp.py              # EnsMLP model
│   │   └── zoimlp.py              # NNCbinf model (late / early fusion variants)
│   └── utils/
│       ├── zoi.py                 # compute_c_alpha_a_b: ZOI parameters of the ensemble outputs
│       └── keras_crps_loss.py     # CRPS loss
├── data/                          # (empty) place for feature CSVs
└── figures/
```

---

## Installation

TensorFlow 2.15 and `train.py` (which uses the `imp` module) need **Python 3.10 or 3.11**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The data-preparation scripts in `.config/sleepedfx/` need extra packages that are not yet in `requirements.txt`:

```bash
pip install mne pyedflib tsflex tsfresh yasa antropy "ray[data]" beautifulsoup4 requests tqdm matplotlib
```

---

## Step 1: Download Sleep-EDFx

`SleepEDFx` (in `.config/sleepedfx/sleepedfx.py`) scrapes the PhysioNet `sleep-cassette` listing and downloads each recording as two files into `repo`:

- `<ID>_signal.edf`: PSG signals (`EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal`, `EMG submental`, …)
- `<ID>_hypno.edf`: hypnogram annotations (`Sleep stage W/1/2/3/4/R/?`, `Movement time`)

```python
import sys; sys.path.insert(0, ".config/sleepedfx")
from sleepedfx import SleepEDFx

scorers = SleepEDFx(download=True, repo="/data/SleepEDFX")
id_files, signal_files, hypno_files = scorers.get_IDS("/data/SleepEDFX")
edf, hypno = scorers.loads(signal_files[0], hypno_files[0])   # MNE Raw + events array
```

Stage mapping used when building labels (AASM): `W=0, N1=1, N2=2, N3=3 (stages 3 and 4 merged), REM=4`. `Movement time` and `?` epochs are removed, and only the sleep period ±30 min of wake is kept.

If you prefer, download the dataset manually from PhysioNet (`wget -r -N -c -np https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/`) and rename the files to the `<ID>_signal.edf` / `<ID>_hypno.edf` convention.

---

## Step 2: Feature extraction

`edf_extract_transform_csv.py` computes per-epoch features with **tsflex**:

- `process_signals(ch_names=[...])` builds the `FeatureCollection`:
  - time-domain features: std, IQR, skew, kurtosis, zero crossings, Hjorth mobility/complexity, Higuchi and Petrosian FD, permutation entropy
  - tsfresh features: aggregated FFT (centroid, variance, skew, kurtosis), Fourier entropy, binned entropy
  - windows of **30 s, 60 s and 90 s**, stride 30 s
- `featureExtraction(...)` adds context by shifting features: 30 s features at −1 min, −30 s, +30 s, +1 min, and 60 s / 90 s features shifted by 30 s.

Each output CSV (one per recording) is expected to contain:

| Column | Content |
|---|---|
| `EEG…`, `EEG__2…`, `EOG…` | Features of the 1st EEG, 2nd EEG and EOG channel. `inference.py` renames these prefixes to the channel names the `1S` model was trained on (`C4-M1`, `C3-M2`, `E1-M2`). |
| `label` | Sleep stage (0–4) |
| `psg_file` | Path of the source recording |
| `patient_id` | Subject identifier |
| `Invalid` | Epoch validity flag |

Put the CSVs in `/data/` (the folder `inference.py` reads from).

---

## Step 3: Run the ensemble (`inference.py`)

```bash
python inference.py --nameModel 1S --dataset_name SleepEDFX
```

| Argument | Meaning |
|---|---|
| `--nameModel` | Name of the run (used for the results folder) |
| `--dataset_name` | Dataset name (currently unused) |

Paths are currently **hard-coded** (absolute):

| Path | Use |
|---|---|
| `/data/*.csv` | input feature CSVs (each robust-scaled) |
| `/model/model_1S.pickle` | ensemble, indexed as `model["1S"][stage][channel]["model"]` |
| `/results/sleepedfX/<patient_id>.csv` | output, one file per patient |

For each stage `s` in `sleep-wake, sleep-n1, sleep-n2, sleep-n3, sleep-rem` and each ensemble member `k`, the output CSV gets a column `<s>_1S_<k>` with the member's probability for that stage, next to the original features. A classification report of member 1 is printed to the console.

To run it from the repo without root paths, either create symlinks (`/data`, `/model`, `/results`) or edit the paths at the top of `main()` in `inference.py`.

---

## Step 4: Train the calibration model (`train.py`)

```bash
python train.py \
  --nameModel  "1S_sleep-wake" \
  --path_data  "/results/sleepedfX/hypnoRawPred.csv" \
  --path_save  "./logs/1S_sleep-wake" \
  --config_path        ".config/sleepedfx/config.json" \
  --preproscript_path  ".config/sleepedfx/preprocess.py"
```

`run.sh` contains the same call with the paths of the original environment; adapt it as above.

| Argument | Meaning |
|---|---|
| `--nameModel` | Name used in checkpoint file names |
| `--path_data` | CSV with the ensemble predictions (output of Step 3, all patients concatenated into one file) |
| `--path_save` | Output folder: checkpoints, `scaler.pkl`, TensorBoard logs |
| `--config_path` | JSON training config (see below) |
| `--preproscript_path` | Python file exposing `load(...)` (and optionally `preprocess(X, y, **configprepro)`) that returns `X` (list of DataFrames) and `y` |

### What `preprocess.load` builds

1. Reads `path_data` and drops rows with NaNs.
2. Takes the ensemble columns for the target stage (`<SleepStage>_<nameEns>_<k>`) and computes, per epoch, the ZOI parameters `c, alpha, a, b` (`src/utils/zoi.py`) plus the mean and std across members, the **ensemble features**.
3. Takes the signal features for the channels `F4-M1, F3-M2, C4-M1, C3-M2, O1-M2, O2-M1, E1-M2, E2-M1`, the **signal features**.
4. Keeps the recordings listed in the CV split file (`train_Names + eval_Names`).
5. Target `y` = column `<SleepStage>_Raw`.

`train.py` then MinMax-scales each input block, saves the scalers to `scaler.pkl`, builds `EnsMLP` and trains it with early stopping.

### `config.json`

```json
{
  "EnsembleFeatures": 1,
  "SignalFeatures": 1,
  "typemodel": "EnsMLP",          // "EnsMLP" (only supported value for now)
  "calibration": 1,               // 1: probit calibration head + per-output losses, 0: plain classifier
  "configtraining": {             // passed to model.fit
    "batch_size": 64,
    "epochs": 100,
    "validation_split": 0.2,
    "verbose": 1
  },
  "configload": {                 // passed to preprocess.load
    "pathcv": "../../0.json",     // CV split file (see below)
    "SleepStage": "sleep-wake",   // stage to calibrate: sleep-wake | sleep-n1 | sleep-n2 | sleep-n3 | sleep-rem
    "nameEns": "1S",              // ensemble name (column infix)
    "EnsembleFeatures": 1,        // use ZOI / mean / std ensemble features
    "SignalFeatures": 1           // use the EEG/EOG signal features
  }
}
```

(Comments are for documentation only; JSON does not allow them.)

Optional keys read by `train.py`: `earlystoppingpatience` (default 10), `typefusion` (`"Latefusion"`, `"Earlyfusion"` or `null`, for `NNCbinf`), `configprepro` (kwargs for `preprocess`).

### CV split file

`pathcv` points to a JSON file listing the recordings to use, for example:

```json
{
  "train_Names": ["path/to/4001", "path/to/4002"],
  "eval_Names":  ["path/to/4011"]
}
```

The last path component of each entry is matched against the numeric `psg_file` id.

### Outputs

```
<path_save>/
├── model.<epoch>-<val_loss>-<val_probit_accuracy>.keras   # calibration=1
├── model.<epoch>-<val_loss>-<val_accuracy>.keras          # calibration=0
├── scaler.pkl                                             # list of fitted MinMaxScalers
└── train/, validation/                                    # TensorBoard logs
```

```bash
tensorboard --logdir ./logs/1S_sleep-wake
```

---

## Known limitations

The following issues are known and will be fixed in the code. Until then, the steps above describe the **intended** workflow.

1. **Python version:** `train.py` uses `imp`, which was removed in Python 3.12.
2. **`train.py` / `preprocess.load` signature:** `train.py` calls `load(path_data, **configload)`, but `load` takes only `**kwargs`. `load` also references `scorers.kwargs` before `scorers` is defined.
3. **Calibration targets:** `train.py` builds the loss dict with `{...} + {...}` (dict addition), which raises a `TypeError` when `calibration=1`.
4. **`train.py` control flow:** the `typefusion` branch is nested inside the `EnsMLP` branch, and `model.fit` is called a second time on the unscaled `X` at the end.
5. **Feature extraction:** `featureExtraction` in `edf_extract_transform_csv.py` uses an undefined `df_feats` and does not yet save the CSV.
6. **Import path:** `preprocess.py` imports `edf_extract_transform_csv` and `sleepedfx` as top-level modules, so `.config/sleepedfx` must be on `sys.path`.
7. **`inference.py` paths:** input, model and output paths are absolute (`/data`, `/model`, `/results`). It creates `/results/f{args.nameModel}/` literally (the `f` prefix is missing) but writes to `/results/sleepedfX/`. Files after the first are re-read unscaled.
8. **Data contract between Step 3 and Step 4:** `inference.py` writes one CSV per patient with a `label` column, but `preprocess.load` reads a single CSV and needs a `<SleepStage>_Raw` column. Signal-feature channel names (`C4-M1`, …) also differ from the Sleep-EDFx channels (`Fpz-Cz`, `Pz-Oz`, `EOG horizontal`).
9. **CV split:** the file referenced by `pathcv` is not included in the repository.
10. **`run.sh`:** it points to `./config.json`, `./preprocess.py` and `../hypnoRawPred10s.csv`, which do not match the repository layout.
11. **`sleepedfx.py` download:** when the target folder already exists, `files_signal` / `files_hypno` are used before being defined.
12. **Dependencies:** the data-preparation packages are missing from `requirements.txt`.

---

## Data

Sleep-EDF Expanded: Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE-BME 47(9):1185-1194 (2000). Goldberger A, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215-e220 (2000).
