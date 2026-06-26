import random

import matplotlib.pyplot as plt
import numpy as np

from arrhythmia_classifier.config import HALF_WINDOW, LABEL_MAP, WINDOW
from arrhythmia_classifier.data import extract_beats, load_record


LABELS = list(LABEL_MAP.keys())


def inspect_single_beat(signal, annotation, index):
    print("\nSingle beat debug")
    print("Signal length:", len(signal))
    print("Annotation count:", len(annotation.sample))
    print("Selected index:", index)

    r_peak = annotation.sample[index]
    start = r_peak - HALF_WINDOW
    end = r_peak + HALF_WINDOW

    print("R peak position:", r_peak)
    print("Start:", start)
    print("End:", end)

    if start < 0 or end > len(signal):
        print("Invalid beat window; skipping")
        return

    beat = signal[start:end]
    print("Beat shape:", beat.shape)

    if len(beat) == 0:
        print("Empty beat")
        return

    plt.figure(figsize=(10, 4))
    plt.plot(beat, label="ECG Beat")
    plt.axvline(HALF_WINDOW, color="red", linestyle="--", label="R-peak center")
    plt.title(f"Beat Inspection | Label: {annotation.symbol[index]}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_beats_by_class(X, y):
    fig, axes = plt.subplots(len(LABELS), 1, figsize=(10, 12))
    y = np.array(y)

    for i, label in enumerate(LABELS):
        ax = axes[i]
        class_id = LABEL_MAP[label]
        class_beats = X[y == class_id]
        print(f"Class {label}: {len(class_beats)} beats")

        if len(class_beats) < 2:
            ax.set_title(f"{label} (not enough data)")
            continue

        for beat in random.sample(list(class_beats), min(5, len(class_beats))):
            ax.plot(beat, alpha=0.6)

        ax.set_title(f"Class {label}")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def verify(record_id: str = "100"):
    print(f"\nLoading record {record_id} for validation...\n")
    signal, annotation = load_record(record_id)
    X, y = extract_beats(signal, annotation)

    print(f"Extracted beats: {len(X)}")
    print("\nClass distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for class_id, count in zip(unique, counts):
        print(f"{class_id}: {count}")

    print("\nUnique annotation symbols in record:")
    print(set(annotation.symbol))

    valid_indices = [
        i
        for i in range(len(annotation.sample))
        if HALF_WINDOW <= annotation.sample[i] < len(signal) - HALF_WINDOW
        and annotation.symbol[i] in LABELS
    ]

    print("\nValid beats found:", len(valid_indices))
    if not valid_indices:
        print("No valid beats found. Stop.")
        return

    mid_index = valid_indices[len(valid_indices) // 2]
    print("\nInspecting valid beat...")
    inspect_single_beat(signal, annotation, index=mid_index)

    print("\nPlotting class overlays...\n")
    plot_beats_by_class(X, y)

