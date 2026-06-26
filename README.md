# CNN Arrhythmia Classification

1D convolutional neural network workflow for classifying ECG beats from the MIT-BIH Arrhythmia Database.

## Project Layout

```text
.
├── data/
│   ├── raw/          # local MIT-BIH WFDB records, ignored by git
│   └── processed/    # generated X.npy/y.npy arrays, ignored by git
├── models/           # trained checkpoints, ignored by git
├── src/
│   ├── arrhythmia_classifier/
│   │   ├── audit.py
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── model.py
│   │   ├── train.py
│   │   └── verify.py
│   ├── build_dataset.py
│   ├── data_audit.py
│   ├── train_cnn.py
│   └── verify_beat.py
└── requirements.txt
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the MIT-BIH Arrhythmia Database WFDB files here:

```text
data/raw/mit-bih-arrhythmia-database-1.0.0/
```

## Workflow

Validate beat extraction on one record:

```powershell
python src/verify_beat.py
```

Build the processed NumPy dataset:

```powershell
python src/build_dataset.py
```

Audit class balance and sample quality:

```powershell
python src/data_audit.py
```

Train and save the CNN checkpoint:

```powershell
python src/train_cnn.py
```

The model checkpoint is written to `models/ecg_cnn.pth`.

## Classes

| ID | MIT-BIH label | Description |
| --- | --- | --- |
| 0 | N | Normal beat |
| 1 | L | Left bundle branch block beat |
| 2 | R | Right bundle branch block beat |
| 3 | V | Premature ventricular contraction |
| 4 | A | Atrial premature beat |

