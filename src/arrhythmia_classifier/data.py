from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import wfdb

from arrhythmia_classifier.config import (
    HALF_WINDOW,
    LABEL_MAP,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RECORDS,
    WINDOW,
)


def extract_beats(signal: np.ndarray, annotation, label_map: dict[str, int] | None = None):
    """Extract fixed-length ECG beats centered on annotated R-peaks."""
    labels = label_map or LABEL_MAP
    beats, targets = [], []

    for r_peak, symbol in zip(annotation.sample, annotation.symbol):
        if symbol not in labels:
            continue

        start = r_peak - HALF_WINDOW
        end = r_peak + HALF_WINDOW
        if start < 0 or end > len(signal):
            continue

        beat = signal[start:end]
        if len(beat) != WINDOW:
            continue

        beats.append(beat)
        targets.append(labels[symbol])

    return np.asarray(beats), np.asarray(targets)


def load_record(record_id: str, raw_dir: Path = RAW_DATA_DIR):
    """Load a WFDB record and annotations from the raw MIT-BIH directory."""
    record_path = raw_dir / record_id
    record = wfdb.rdrecord(str(record_path))
    annotation = wfdb.rdann(str(record_path), "atr")
    signal = record.p_signal[:, 0]
    return signal, annotation


def build_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    records: list[str] | None = None,
):
    """Build and save X.npy/y.npy from MIT-BIH records."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_records = records or RECORDS

    X_all, y_all = [], []
    print("\nBuilding ECG dataset\n")

    for record_id in selected_records:
        print(f"Processing record {record_id}...")
        try:
            signal, annotation = load_record(record_id, raw_dir=raw_dir)
        except Exception as exc:
            print(f"  Failed to load {record_id}: {exc}")
            continue

        X, y = extract_beats(signal, annotation)
        print(f"  Beats extracted: {len(X)}")

        if len(X):
            X_all.append(X)
            y_all.append(y)

    if not X_all:
        raise RuntimeError(f"No beats were extracted from {raw_dir}")

    X_all = np.vstack(X_all)
    y_all = np.hstack(y_all)

    np.save(output_dir / "X.npy", X_all)
    np.save(output_dir / "y.npy", y_all)

    print("\nDataset saved")
    print("X shape:", X_all.shape)
    print("y shape:", y_all.shape)
    print("Class distribution:", dict(sorted(Counter(y_all).items())))

    return X_all, y_all


def load_processed_dataset(processed_dir: Path = PROCESSED_DATA_DIR):
    """Load preprocessed X.npy/y.npy arrays."""
    X_path = processed_dir / "X.npy"
    y_path = processed_dir / "y.npy"
    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing processed dataset in {processed_dir}. Run `python src/build_dataset.py` first."
        )

    return np.load(X_path), np.load(y_path)

