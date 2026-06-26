from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from arrhythmia_classifier.data import load_processed_dataset


def audit(show_plots: bool = True):
    X, y = load_processed_dataset()

    print("\nDataset loaded")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print("\nClass distribution")
    for label, count in sorted(Counter(y).items()):
        print(f"Class {label}: {count}")

    print("\nStatistics")
    print("Mean value:", np.mean(X))
    print("Std deviation:", np.std(X))
    print("Min value:", np.min(X))
    print("Max value:", np.max(X))

    print("\nData quality")
    print("NaN values:", np.isnan(X).sum())
    print("Inf values:", np.isinf(X).sum())

    expected_shape = X.shape[1]
    bad_shapes = np.sum([len(sample) != expected_shape for sample in X])
    print("\nShape check")
    print("Expected shape:", expected_shape)
    print("Bad samples:", bad_shapes)

    print("\nNormalization check")
    print("Per-sample mean (approx):", np.mean(np.mean(X, axis=1)))
    print("Per-sample std (approx):", np.mean(np.std(X, axis=1)))

    if not show_plots:
        return

    print("\nRandom sample inspection")
    for _ in range(3):
        idx = np.random.randint(0, len(X))
        plt.figure(figsize=(10, 3))
        plt.plot(X[idx])
        plt.title(f"Sample {idx} | Class {y[idx]}")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    print("\nVisual inspection by class")
    unique_labels = np.unique(y)
    fig, axes = plt.subplots(len(unique_labels), 1, figsize=(10, 2 * len(unique_labels)))
    if len(unique_labels) == 1:
        axes = [axes]

    for i, label in enumerate(unique_labels):
        idx = np.where(y == label)[0]
        print(f"Class {label}: {len(idx)} samples")
        samples = np.random.choice(idx, size=min(3, len(idx)), replace=False)

        for sample_idx in samples:
            axes[i].plot(X[sample_idx], alpha=0.6)

        axes[i].set_title(f"Class {label}")
        axes[i].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

