# ECG Rhythm and Conduction Abnormality

Reference implementation of a 12-lead ECG model that detects 20 rhythm and conduction
classes. The task is multi-label: the model outputs an independent probability for each
class, and one ECG can carry several labels.

| label | class |
|---|---|
| `SR` | Sinus rhythm |
| `AF` | Atrial fibrillation |
| `AFL` | Atrial flutter |
| `PSVT` | Paroxysmal supraventricular tachycardia |
| `VT` | Ventricular tachycardia |
| `AIVR` | Accelerated idioventricular rhythm |
| `SND` | Sinus node dysfunction |
| `WPW` | Wolff–Parkinson–White pattern |
| `AVB1` | First-degree atrioventricular block |
| `AVB2` | Second-degree atrioventricular block |
| `AVB3` | Third-degree atrioventricular block |
| `PR` | Paced rhythm |
| `VER` | Ventricular escape rhythm |
| `JR` | Junctional rhythm |
| `VPC` | Ventricular premature complex |
| `APC` | Atrial premature complex |
| `LBBB` | Left bundle branch block |
| `RBBB` | Right bundle branch block |
| `LAFB` | Left anterior fascicular block |
| `LPFB` | Left posterior fascicular block |

## Method

- **Architecture:** 1D squeeze-and-excitation ResNet-34 (`1D-SE-ResNet34`). The shared
  backbone extracts features from each of the 12 leads independently; the lead features are
  averaged and passed to a linear classifier for the final predictions.
- **Objective:** multi-label binary cross-entropy. No class-imbalance correction is applied.
- **Input:** signals are expected to be already preprocessed; the loader only z-scores each
  lead. The model is fully convolutional over time, so the input length is not fixed.
- **Optimization:** AdamW with a cosine annealing schedule. `config.yaml` defaults to a
  learning rate of 1 × 10⁻³ and a weight decay of 1 × 10⁻⁴.
- **Operating thresholds:** one per class, chosen on the validation split to maximize the
  Youden index (sensitivity + specificity − 1).

The class names and the number of outputs are read from the dataset metadata.

## Install

```bash
pip install -r requirements.txt
```

Datasets and trained weights are **not distributed** (clinical data). See
[Data format](#data-format) for the expected inputs.

## Training

Edit `config.yaml` (or override on the command line) so `data.datasets` points at your
curated files, then:

```bash
python train.py                       # uses config.yaml defaults
python train.py training.lr=3e-4 model.arch=resnet18   # dotlist overrides
```

The best checkpoint (by validation macro AUC) and the resolved config are written to
`outputs/<experiment.name>/`.

## Evaluation

By default `evaluate.py` runs on the validation split (the `val` rows) of the run's
config. Point `--csv` / `--metadata` at a separate curated dataset to run **external
validation** over all of its rows.

```bash
python evaluate.py outputs/<run>                           # single model, validation split
python evaluate.py outputs/runA outputs/runB               # ensemble (mean of sigmoids)
python evaluate.py outputs/<run> \
    --csv  /path/to/external/curated_cases.csv \
    --metadata /path/to/external/metadata.json \
    --thresholds outputs/<run>/evaluation_val_single/thresholds.json   # external validation set
```

The external dataset's `labels` must match the model's; set any labels it lacks to `-1` so
they are excluded from the metrics. Classes without both positive and negative cases are
excluded from the macro averages. Each run writes `metrics.json`, `predictions_gt.csv`,
`predictions.npy`, and `targets.npy` under the first run directory.

Evaluating the validation split also writes `thresholds.json` and reports sensitivity and
specificity at those thresholds; because the thresholds are chosen on the same data, these
two values can be optimistic. Pass the file with `--thresholds` to apply the fixed thresholds
to an external dataset, using thresholds from the same run or ensemble. Without it, only
AUROC and AUPRC are reported.

## Data format

Each dataset is a `curated_cases.csv` + `metadata.json` pair; signals are external `.npy`
files. Rows with `split == "val"` form the validation set and `split == "train"` rows are
used for training; any other value (e.g. `test`) is excluded from both.

**`metadata.json`**

```json
{
  "name": "my_dataset",
  "root_path": "/abs/path/to/dataset",
  "labels": [
    "SR", "AF", "AFL", "PSVT", "VT", "AIVR", "SND",
    "WPW", "AVB1", "AVB2", "AVB3", "PR", "VER", "JR",
    "VPC", "APC", "LBBB", "RBBB", "LAFB", "LPFB"
  ]
}
```

**`curated_cases.csv`** — one row per exam:

| column | description |
|---|---|
| `patient_id`, `exam_id` | identifiers |
| `signal_sub_path` | path to the `.npy`, relative to `root_path` |
| `split` | `train` or `val` (other values, e.g. `test`, are excluded) |
| one column per label | `1` present, `0` absent, `-1` unknown (excluded from loss and metrics) |

**Signals** — `.npy` array of shape `(12, T)`, leads in the canonical order
`I, II, III, aVR, aVL, aVF, V1–V6`, already preprocessed. All signals in
a dataset should share the same length `T`.

## Tests

```bash
pip install pytest
pytest
```

## License

This code is released under the [Apache License 2.0](LICENSE). Trained model weights and
clinical datasets are not distributed with this repository.
