"""Memory-friendly training on downsampled curves."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

from model import ExoplanetCNN

def main():
    device = "cpu"
    data = np.load("data/prepared.npz")
    X, y = data["X_train"], data["y_train"]
    Xte, yte = data["X_test"], data["y_test"]
    T = int(data["T"])

    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    def to_loader(Xa, ya, shuffle=False, bs=32):
        # (N, T) -> (N, 1, T)
        tX = torch.from_numpy(Xa[:, None, :].astype(np.float32))
        ty = torch.from_numpy(ya.astype(np.float32))
        return DataLoader(TensorDataset(tX, ty), batch_size=bs, shuffle=shuffle)

    train_loader = to_loader(Xtr, ytr, shuffle=True)
    val_loader = to_loader(Xval, yval)
    test_loader = to_loader(Xte, yte, bs=64)

    model = ExoplanetCNN(n_timesteps=T, channels=(16, 32, 64, 128), fc_dim=64, dropout=0.3).to(device)
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    print(f"pos_weight={pos_weight.item():.1f}  train pos={n_pos} neg={n_neg}  T={T}")

    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

    def eval_loader(loader):
        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for xb, yb in loader:
                p = torch.sigmoid(model(xb.to(device))).cpu().numpy()
                probs.append(p)
                labels.append(yb.numpy())
        probs = np.concatenate(probs)
        labels = np.concatenate(labels)
        preds = (probs >= 0.5).astype(int)
        return {
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "f1": float(f1_score(labels, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
            "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        }, probs, labels

    best_f1 = -1
    history = []
    Path("models").mkdir(exist_ok=True)

    for epoch in range(1, 21):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
        sched.step()
        avg = total / len(train_loader.dataset)
        vm, _, _ = eval_loader(val_loader)
        history.append({"epoch": epoch, "loss": avg, **vm})
        print(f"Ep {epoch:02d} loss={avg:.4f}  P={vm['precision']:.3f} R={vm['recall']:.3f} F1={vm['f1']:.3f} AUC={vm['roc_auc']:.3f}")
        if vm["f1"] >= best_f1:
            best_f1 = vm["f1"]
            torch.save({"model_state": model.state_dict(), "n_timesteps": T, "val_metrics": vm, "epoch": epoch,
                        "channels": (16, 32, 64, 128), "fc_dim": 64}, "models/best_model.pt")
            print("  saved")

    ckpt = torch.load("models/best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    tm, probs, labels = eval_loader(test_loader)
    print("\n=== TEST ===")
    print(f"P={tm['precision']:.4f} R={tm['recall']:.4f} F1={tm['f1']:.4f} AUC={tm['roc_auc']:.4f}")
    print(np.array(tm["confusion_matrix"]))
    print(classification_report(labels, (probs >= 0.5).astype(int), target_names=["No Planet", "Planet"]))

    with open("models/results.json", "w") as f:
        json.dump({"history": history, "test_metrics": tm, "best_val_f1": best_f1}, f, indent=2)
    print("Done.")

if __name__ == "__main__":
    main()
