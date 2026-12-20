"""Entraînement GPU (Kaggle) du modèle d'épellation ASL (CTC) — ASL Medical Translator.

Données : compétition « asl-fingerspelling » (Google, landmarks MediaPipe Holistic, phrases
épelées réelles : adresses, numéros, URL, noms). Validation et test sur des SIGNEURS
absents de l'entraînement. Métrique : score de Levenshtein normalisé de la compétition
(N - D) / N, et taux d'erreur caractère (CER = D / N).

    python fs_train.py --time-budget-h 5 [--supplemental]
Sorties : /kaggle/working/export/fs_model.pt, fs_model_card.json, fs_log.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fingerspell_model as fm  # noqa: E402

WORK = "/kaggle/working"
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def find_root():
    hits = glob.glob("/kaggle/input/**/character_to_prediction_index.json", recursive=True)
    if not hits:
        raise SystemExit("Compétition asl-fingerspelling introuvable dans /kaggle/input (Add Input).")
    return os.path.dirname(hits[0])


COLS = ([f"{c}_right_hand_{i}" for i in range(21) for c in "xy"] + [f"{c}_left_hand_{i}" for i in range(21) for c in "xy"]
        + [f"{c}_pose_{i}" for i in fm.POSE_PTS for c in "xy"])


def _process_file(args):
    import pandas as pd

    path, wanted = args
    df = pd.read_parquet(path, columns=["frame"] + COLS)
    out = {}
    for sid, g in df.groupby(level=0, sort=False):
        if sid not in wanted:
            continue
        g = g.sort_values("frame")
        T = len(g)

        def arr(part, n, idx=None):
            idx = idx if idx is not None else range(n)
            a = np.full((T, len(list(idx)), 3), np.nan, np.float32)
            for j, i in enumerate(idx):
                a[:, j, 0] = g[f"x_{part}_{i}"].to_numpy()
                a[:, j, 1] = g[f"y_{part}_{i}"].to_numpy()
            return a

        pose = np.full((T, 33, 3), np.nan, np.float32)
        pose[:, fm.POSE_PTS] = arr("pose", 0, fm.POSE_PTS)
        raw = fm.raw_from_landmarks({"left_hand": arr("left_hand", 21), "right_hand": arr("right_hand", 21), "pose": pose})
        if raw is not None:
            out[int(sid)] = raw.astype(np.float16)
    return out


def load_split(root, csv_name, workers, cache_path):
    import pandas as pd

    meta = pd.read_csv(os.path.join(root, csv_name))
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        log(f"cache repris : {cache_path}")
        return meta, {int(s): z["data"][a:b] for s, a, b in zip(z["sid"], z["start"], z["end"])}
    jobs = [(os.path.join(root, p), set(g.sequence_id.astype(int))) for p, g in meta.groupby("path")]
    seqs: dict = {}
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_process_file, jobs), 1):
            seqs.update(res)
            if i % 5 == 0 or i == len(jobs):
                log(f"{csv_name} : {i}/{len(jobs)} fichiers, {len(seqs)} séquences")
    sids = np.array(sorted(seqs), np.int64)
    lens = np.array([len(seqs[s]) for s in sids])
    end = np.cumsum(lens)
    np.savez(cache_path, sid=sids, start=end - lens, end=end,
             data=np.concatenate([seqs[s] for s in sids]) if len(sids) else np.zeros((0, fm.N_RAW, 2), np.float16))
    return meta, seqs


def encode(phrase, c2i):
    return [c2i[c] + 1 for c in phrase if c in c2i]


def ctc_min_len(lab):
    return len(lab) + sum(1 for a, b in zip(lab, lab[1:]) if a == b)


# ----------------------------------------------------------------------------- dataset
class DS:
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        raw, lab = self.items[i]
        raw = raw.astype(np.float32)
        if self.train:
            rng = np.random
            c = np.nanmean(raw[:, 0], axis=0)
            ang = rng.uniform(-0.17, 0.17)
            R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], np.float32)
            S = np.array([rng.uniform(0.85, 1.15), 1.0], np.float32) * rng.uniform(0.9, 1.1)
            raw = ((raw - c) @ R.T) * S + c + rng.uniform(-0.05, 0.05, 2).astype(np.float32)
            f = rng.uniform(0.8, 1.25)
            T = len(raw)
            newT = max(ctc_min_len(lab) + 1, int(round(T * f)))
            if newT != T:
                raw = raw[np.linspace(0, T - 1, newT).round().astype(int)]
        x = fm.resample(fm.features(raw))
        return x, lab


def collate(batch):
    import torch

    T = max(len(x) for x, _ in batch)
    X = torch.zeros(len(batch), T, fm.FEAT_DIM)
    M = torch.zeros(len(batch), T, dtype=torch.bool)
    for i, (x, _) in enumerate(batch):
        X[i, :len(x)] = torch.from_numpy(x)
        M[i, :len(x)] = True
    labs = [torch.tensor(l, dtype=torch.long) for _, l in batch]
    return X, M, labs


def evaluate(model, loader, chars, dev, beam=False, max_items=None):
    import torch

    model.eval()
    N = D = n = 0
    examples = []
    with torch.no_grad():
        for X, M, labs in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                lp = model(X.to(dev), M.to(dev)).float().log_softmax(-1).cpu().numpy()
            for i, lab in enumerate(labs):
                L = int(M[i].sum())
                ref = "".join(chars[k - 1] for k in lab.tolist())
                hyp = fm.beam_decode(lp[i, :L], chars)[0][0] if beam else fm.greedy_decode(lp[i, :L], chars)
                d = fm.levenshtein(hyp, ref)
                N += len(ref); D += d; n += 1
                if len(examples) < 12:
                    examples.append({"ref": ref, "hyp": hyp})
            if max_items and n >= max_items:
                break
    return {"score": (N - D) / max(N, 1), "cer": D / max(N, 1), "n": n, "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-budget-h", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--supplemental", action="store_true")
    ap.add_argument("--limit-files", type=int, default=0)
    a = ap.parse_args()

    import pandas as pd
    import torch

    root = find_root()
    c2i = json.load(open(os.path.join(root, "character_to_prediction_index.json")))
    chars = [c for c, _ in sorted(c2i.items(), key=lambda kv: kv[1])]
    log(f"données : {root} · {len(chars)} caractères")
    cache = os.path.join(WORK, "fs_cache"); os.makedirs(cache, exist_ok=True)
    for prev in glob.glob("/kaggle/input/**/fs_cache/*.npz", recursive=True):
        dst = os.path.join(cache, os.path.basename(prev))
        if not os.path.exists(dst):
            os.symlink(prev, dst)

    meta, seqs = load_split(root, "train.csv", a.workers, os.path.join(cache, "train.npz"))
    # Split par signeur (indépendant du signeur) : ~6 % val, ~6 % test
    parts = meta.groupby("participant_id").size().sample(frac=1.0, random_state=0)
    cum = parts.cumsum() / parts.sum()
    val_p = set(parts.index[(cum <= 0.06)])
    test_p = set(parts.index[(cum > 0.06) & (cum <= 0.12)])
    split = {"train": [], "val": [], "test": []}
    dropped = 0
    for r in meta.itertuples():
        raw = seqs.get(int(r.sequence_id))
        if raw is None:
            dropped += 1; continue
        lab = encode(str(r.phrase), c2i)
        if not lab:
            continue
        s = "val" if r.participant_id in val_p else "test" if r.participant_id in test_p else "train"
        if s == "train" and len(raw) < ctc_min_len(lab):
            dropped += 1; continue  # trop peu de frames avec main visible pour la phrase
        split[s].append((raw, lab))
    if a.supplemental:
        smeta, sseqs = load_split(root, "supplemental_metadata.csv", a.workers, os.path.join(cache, "supp.npz"))
        for r in smeta.itertuples():
            raw = sseqs.get(int(r.sequence_id)); lab = encode(str(r.phrase), c2i)
            if raw is not None and lab and r.participant_id not in val_p | test_p and len(raw) >= ctc_min_len(lab):
                split["train"].append((raw, lab))
    log({k: len(v) for k, v in split.items()}, f"écartées : {dropped}", f"signeurs val/test : {len(val_p)}/{len(test_p)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from torch.utils.data import DataLoader

    tl = DataLoader(DS(split["train"], True), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                    collate_fn=collate, drop_last=True, persistent_workers=True)
    vl = DataLoader(DS(split["val"], False), batch_size=128, num_workers=2, collate_fn=collate)
    model = build = fm.build_model(len(chars), d=a.dim, n_blocks=a.blocks).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"modèle : {n_params / 1e6:.2f} M paramètres sur {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps_ep = len(tl)
    budget = a.time_budget_h * 3600
    # Nombre d'époques estimé après la 1re époque ; scheduler cosinus sur cet horizon.
    sched = None
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    best, hist, est_epochs = -1e9, [], a.epochs
    os.makedirs(os.path.join(WORK, "export"), exist_ok=True)
    ckpt = os.path.join(WORK, "export", "fs_model.pt")
    cfg = {"d": a.dim, "n_blocks": a.blocks, "n_classes": len(chars), "feat_dim": fm.FEAT_DIM, "max_len": fm.MAX_LEN}
    t_train = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); t_ep = time.time(); tot = 0.0
        for step, (X, M, labs) in enumerate(tl):
            X, M = X.to(dev, non_blocking=True), M.to(dev)
            tgt = torch.cat(labs).to(dev)
            tl_ = torch.tensor([len(l) for l in labs], device=dev)
            il = M.sum(1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                logits = model(X, M)
            lp = logits.float().log_softmax(-1).transpose(0, 1)
            loss = ctc(lp, tgt, il, tl_)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if sched is not None:
                sched.step()
            else:  # échauffement linéaire pendant l'époque 1
                for g in opt.param_groups:
                    g["lr"] = a.lr * min(1.0, (step + 1) / steps_ep)
            tot += loss.item()
        ep_time = time.time() - t_ep
        if sched is None:
            est_epochs = max(2, min(a.epochs, int((budget - (time.time() - T0) - 900) / (ep_time * 1.08))))
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, (est_epochs - 1) * steps_ep),
                                                        pct_start=0.02, anneal_strategy="cos", div_factor=1.0, final_div_factor=50)
            log(f"époque 1 : {ep_time / 60:.1f} min -> horizon {est_epochs} époques")
        v = evaluate(model, vl, chars, dev)
        hist.append({"epoch": ep, "loss": tot / steps_ep, "val_score": v["score"], "val_cer": v["cer"], "min": ep_time / 60})
        log(f"ep {ep}/{est_epochs} loss {tot / steps_ep:.3f} · val score {v['score']:.4f} CER {v['cer']:.4f} · ex: {v['examples'][0]}")
        if v["score"] > best:
            best = v["score"]
            torch.save({"state_dict": model.state_dict(), "config": cfg, "chars": chars, "epoch": ep,
                        "val": {k: v[k] for k in ("score", "cer", "n")}}, ckpt)
        json.dump(hist, open(os.path.join(WORK, "export", "fs_log.json"), "w"), indent=1)
        if ep >= est_epochs or time.time() - T0 > budget - 600:
            break

    log("évaluation finale (meilleur checkpoint sur la validation)")
    ck = torch.load(ckpt, map_location=dev)
    model.load_state_dict(ck["state_dict"])
    test_l = DataLoader(DS(split["test"], False), batch_size=128, num_workers=2, collate_fn=collate)
    res = {"val_greedy": evaluate(model, vl, chars, dev), "test_greedy": evaluate(model, test_l, chars, dev),
           "test_beam": evaluate(model, test_l, chars, dev, beam=True, max_items=800)}
    ck["metrics"] = {k: {kk: vv for kk, vv in r.items() if kk != "examples"} for k, r in res.items()}
    torch.save(ck, ckpt)
    card = {"task": "ASL fingerspelling (CTC, caractères)", "data": "Kaggle asl-fingerspelling (train.csv"
            + (" + supplemental" if a.supplemental else "") + ")", "split": "par signeur ~88/6/6 %",
            "sizes": {k: len(v) for k, v in split.items()}, "params": n_params, "config": cfg,
            "best_epoch": ck["epoch"], "epochs_run": len(hist), "metrics": res,
            "metric_note": "score = (N - D) / N (Levenshtein normalisé, métrique de la compétition) ; CER = D / N",
            "train_minutes": (time.time() - t_train) / 60}
    json.dump(card, open(os.path.join(WORK, "export", "fs_model_card.json"), "w"), indent=1, ensure_ascii=False)
    log(json.dumps(card["metrics"], ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
