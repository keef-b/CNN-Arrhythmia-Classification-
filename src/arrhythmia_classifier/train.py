from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn, optim

from arrhythmia_classifier.config import MODEL_PATH, PROCESSED_DATA_DIR
from arrhythmia_classifier.data import load_processed_dataset
from arrhythmia_classifier.model import ECGCNN


def train(
    processed_dir: Path = PROCESSED_DATA_DIR,
    model_path: Path = MODEL_PATH,
    epochs: int = 10,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    show_plots: bool = True,
):
    X, y = load_processed_dataset(processed_dir)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    X = X.astype(np.float32)
    X = X[:, np.newaxis, :]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    print("Train:", X_train.shape)
    print("Val:", X_val.shape)
    print("Test:", X_test.shape)

    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train).long()
    X_val = torch.tensor(X_val)
    y_val = torch.tensor(y_val).long()
    X_test = torch.tensor(X_test)
    y_test_tensor = torch.tensor(y_test).long()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECGCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for i in range(0, len(X_train), batch_size):
            xb = X_train[i : i + batch_size].to(device)
            yb = y_train[i : i + batch_size].to(device)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i in range(0, len(X_val), batch_size):
                xb = X_val[i : i + batch_size].to(device)
                yb = y_val[i : i + batch_size].to(device)
                val_loss += criterion(model(xb), yb).item()

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(X_test.to(device))
        preds = torch.argmax(preds, dim=1).cpu().numpy()

    print("\nClassification Report:")
    print(classification_report(y_test_tensor.numpy(), preds))

    cm = confusion_matrix(y_test_tensor.numpy(), preds)
    if show_plots:
        plt.figure(figsize=(6, 5))
        plt.imshow(cm, cmap="Blues")
        plt.title("Confusion Matrix")
        plt.colorbar()
        plt.tight_layout()
        plt.show()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved as {model_path}")

    return model

