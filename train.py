"""
Train the 1D CNN on Kepler light curves.
Uses class-weighted BCE loss because planets are extremely rare.
Reports precision, recall, F1 (the metrics that matter).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from tqdm import tqdm

from preprocess import prepare_dataset
from model import build_model


def get_loaders(data: dict, batch_size: int = 64):
    def make(X, y, shuffle=False):
        ds = TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y.astype(np.float32)),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    return (
        make(data["X_train"], data["y_train"], shuffle=True),
        make(data["X_val"], data["y_val"]),
        make(data["X_test"], data["y_test"]),
    )


def evaluate(model, loader, device, threshold: float = 0.5):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(yb.numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= threshold).astype(int)

    metrics = {
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "n_pos": int(labels.sum()),
        "n_total": int(len(labels)),
    }
    return metrics, probs, labels


def train(
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    pos_weight_multiplier: float = 1.0,
    save_dir: str = "models",
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Preparing dataset…")
    data = prepare_dataset()
    train_loader, val_loader, test_loader = get_loaders(data, batch_size)

    # Class weight: inverse frequency of the positive class
    n_pos = data["class_counts"]["train_pos"]
    n_neg = data["class_counts"]["train_neg"]
    pos_weight = torch.tensor([n_neg / max(n_pos, 1) * pos_weight_multiplier], device=device)
    print(f"Positive weight: {pos_weight.item():.1f}  (pos={n_pos}, neg={n_neg})")

    model = build_model(n_timesteps=data["n_timesteps"], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    history = []
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for xb, yb in pbar:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            pbar.set_postfix(loss=loss.item())

        scheduler.step()
        avg_loss = running_loss / len(train_loader.dataset)

        val_metrics, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": avg_loss, **val_metrics})

        print(
            f"Epoch {epoch:02d}  loss={avg_loss:.4f}  "
            f"val_P={val_metrics['precision']:.3f}  "
            f"val_R={val_metrics['recall']:.3f}  "
            f"val_F1={val_metrics['f1']:.3f}  "
            f"val_AUC={val_metrics['roc_auc']:.3f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "n_timesteps": data["n_timesteps"],
                    "val_metrics": val_metrics,
                    "epoch": epoch,
                },
                os.path.join(save_dir, "best_model.pt"),
            )
            print(f"  → saved best model (F1={best_f1:.3f})")

    # Final test evaluation with best model
    ckpt = torch.load(os.path.join(save_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_metrics, test_probs, test_labels = evaluate(model, test_loader, device)

    print("\n===== TEST SET =====")
    print(f"Precision : {test_metrics['precision']:.4f}")
    print(f"Recall    : {test_metrics['recall']:.4f}")
    print(f"F1        : {test_metrics['f1']:.4f}")
    print(f"ROC-AUC   : {test_metrics['roc_auc']:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print(np.array(test_metrics["confusion_matrix"]))
    print("\nClassification report:")
    print(classification_report(test_labels, (test_probs >= 0.5).astype(int), target_names=["No Planet", "Planet"]))

    results = {
        "history": history,
        "test_metrics": test_metrics,
        "best_val_f1": best_f1,
        "class_counts": data["class_counts"],
    }
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save a few example curves for the UI
    np.savez_compressed(
        os.path.join(save_dir, "examples.npz"),
        X_test=data["X_test"][:50],
        y_test=data["y_test"][:50],
        probs=test_probs[:50],
    )
    print(f"\nArtifacts written to {save_dir}/")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
