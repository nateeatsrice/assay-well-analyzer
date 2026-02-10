"""
Train a CNN classifier on extracted well features to predict well status
(positive / negative / empty).

Logs experiments, metrics, and model artifacts to MLflow — consistent with the
pattern used in the fraud-detection project.

Usage
-----
    python src/ml/train.py --data_dir data/processed --experiment_name assay_classifier
"""

import argparse
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ── Model ────────────────────────────────────────────────────────────────────
class WellClassifier(nn.Module):
    """Simple feedforward network for well feature classification."""

    def __init__(self, n_features: int, n_classes: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        layers = []
        in_dim = n_features
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(0.3)])
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ── Training loop ────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * X_batch.size(0)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    n = len(all_labels)
    return total_loss / n, np.array(all_preds), np.array(all_labels)


# ── Main ─────────────────────────────────────────────────────────────────────
FEATURE_COLS = ["mean_intensity", "std_intensity", "max_intensity", "min_intensity", "area", "circularity", "snr"]


def main():
    parser = argparse.ArgumentParser(description="Train well classifier with MLflow tracking.")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--experiment_name", type=str, default="assay_classifier")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load data ────────────────────────────────────────────────────────
    data_path = Path(args.data_dir) / "well_features.csv"
    df = pd.read_csv(data_path)

    if "label" not in df.columns:
        raise ValueError("well_features.csv must contain a 'label' column.  Run the CV pipeline with metadata first.")

    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)
    X = df[FEATURE_COLS].values

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.seed, stratify=y)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    n_features = X_train.shape[1]
    n_classes = len(le.classes_)

    # ── MLflow experiment ────────────────────────────────────────────────
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run():
        mlflow.log_params({
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "n_features": n_features,
            "n_classes": n_classes,
            "train_size": len(train_ds),
            "test_size": len(test_ds),
            "classes": list(le.classes_),
        })

        model = WellClassifier(n_features, n_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        best_f1 = 0.0
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_preds, val_labels = evaluate(model, test_loader, criterion, device)
            val_f1 = f1_score(val_labels, val_preds, average="weighted")

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_f1_weighted": val_f1,
            }, step=epoch)

            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch:03d}  train_loss={train_loss:.4f}  val_f1={val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_state = model.state_dict().copy()

        # Restore best and save
        model.load_state_dict(best_state)
        _, final_preds, final_labels = evaluate(model, test_loader, criterion, device)

        report = classification_report(final_labels, final_preds, target_names=le.classes_)
        print("\n" + report)
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_metric("best_val_f1", best_f1)

        # Save model
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        torch.save(model.state_dict(), model_dir / "best_model.pt")
        mlflow.pytorch.log_model(model, "model")

    print(f"\nBest weighted F1: {best_f1:.4f}")
    print(f"Model saved to models/best_model.pt")


if __name__ == "__main__":
    main()
