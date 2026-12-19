#!/usr/bin/env python3
"""Train / evaluate the landmark sequence classifier (BiGRU or TCN).

    python train_landmark_model.py --model gru
    python train_landmark_model.py --model tcn

Uses the partner's fixed grouped split (train/validation/test folders), selects
the checkpoint by *validation* macro-F1 and measures the test set exactly once.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from asl_med import features as F
from asl_med.models import build_model
from asl_med.paths import LANDMARKS_STABILIZED_DIR, OUTPUT_ROOT


class SeqDataset(Dataset):
    def __init__(self, seqs, c2i, train: bool, t: int, seed: int) -> None:
        self.seqs, self.c2i, self.train, self.t = seqs, c2i, train, t
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i):
        s = self.seqs[i]
        f = F.augment(s.frames, self.rng) if self.train else s.frames
        x = F.add_velocity(F.resample(f, self.t))
        return torch.from_numpy(x.astype(np.float32)), self.c2i[s.label]


def evaluate(model, loader, device, loss_fn=None):
    model.eval()
    ys, ps, tot = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if loss_fn is not None:
                tot += loss_fn(out, y).item() * len(y)
            ps += out.argmax(1).tolist()
            ys += y.tolist()
    return np.array(ys), np.array(ps), tot / max(1, len(ys))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stabilized-dir", type=Path, default=LANDMARKS_STABILIZED_DIR)
    ap.add_argument("--model", choices=["gru", "tcn"], default="gru")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--frames", type=int, default=F.DEFAULT_T)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device("cpu")
    out_dir = args.out or (OUTPUT_ROOT / "experiments" / f"landmark_{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = list(F.CORE_CLASSES)
    c2i = {c: i for i, c in enumerate(classes)}
    data = F.load_split(args.stabilized_dir, classes)
    print({k: len(v) for k, v in data.items()})

    ds_tr = SeqDataset(data["train"], c2i, True, args.frames, args.seed)
    ds_va = SeqDataset(data["validation"], c2i, False, args.frames, args.seed)
    ds_te = SeqDataset(data["test"], c2i, False, args.frames, args.seed)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=64)
    dl_te = DataLoader(ds_te, batch_size=64)

    counts = np.bincount([c2i[s.label] for s in data["train"]], minlength=len(classes))
    weights = torch.tensor((counts.sum() / (len(classes) * counts)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    plain_loss = nn.CrossEntropyLoss()

    model = build_model(args.model, 2 * F.FRAME_DIM, len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    print(f"model={args.model} params={n_params:,}")

    best_f1, best_epoch, history = -1.0, 0, []
    ckpt = out_dir / "best_model.pt"
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tl = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(y)
        sched.step()
        yv, pv, vl = evaluate(model, dl_va, device, plain_loss)
        vf1 = f1_score(yv, pv, average="macro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": tl / len(ds_tr), "val_loss": vl,
                        "val_acc": float(accuracy_score(yv, pv)), "val_macro_f1": float(vf1)})
        if vf1 > best_f1:
            best_f1, best_epoch = vf1, epoch
            torch.save({"state_dict": model.state_dict(), "classes": classes, "model": args.model,
                        "in_dim": 2 * F.FRAME_DIM, "frames": args.frames}, ckpt)
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} train_loss={tl/len(ds_tr):.3f} val_loss={vl:.3f} "
                  f"val_acc={history[-1]['val_acc']:.3f} val_f1={vf1:.3f}")
        if epoch - best_epoch >= args.patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    # final, single test measurement with the best-validation checkpoint
    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    yt, pt, tl_ = evaluate(model, dl_te, device, plain_loss)
    labels = list(range(len(classes)))
    cm = confusion_matrix(yt, pt, labels=labels)
    report = classification_report(yt, pt, labels=labels, target_names=classes, zero_division=0, output_dict=True)
    result = {
        "model": args.model, "params": n_params, "best_epoch": best_epoch,
        "train_seconds": round(time.time() - t0, 1), "seed": args.seed,
        "n_train": len(ds_tr), "n_val": len(ds_va), "n_test": len(ds_te),
        "test": {"accuracy": float(accuracy_score(yt, pt)),
                 "balanced_accuracy": float(balanced_accuracy_score(yt, pt)),
                 "macro_f1": float(f1_score(yt, pt, average="macro", zero_division=0)),
                 "loss": tl_},
        "val_best_macro_f1": float(best_f1),
        "per_class": {c: report[c] for c in classes},
        "confusion_matrix": cm.tolist(), "classes": classes, "history": history,
    }
    (out_dir / "evaluation.json").write_text(json.dumps(result, indent=2))
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(classes), comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(labels); ax.set_xticklabels(classes, rotation=60, ha="right")
        ax.set_yticks(labels); ax.set_yticklabels(classes)
        for i in labels:
            for j in labels:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{args.model.upper()} test confusion matrix")
        fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot([h["train_loss"] for h in history], label="train"); ax.plot([h["val_loss"] for h in history], label="val")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(); fig.tight_layout()
        fig.savefig(out_dir / "loss_curve.png", dpi=150); plt.close(fig)
    except Exception as exc:  # plotting must never break training
        print("plot skipped:", exc)
    print(json.dumps(result["test"], indent=2))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
