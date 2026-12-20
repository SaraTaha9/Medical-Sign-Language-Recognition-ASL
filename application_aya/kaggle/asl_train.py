#!/usr/bin/env python
"""Entraînement GPU Kaggle — ASL Medical Translator (vocabulaire quotidien + médical).

Script AUTONOME (aucune dépendance au dépôt local) prévu pour un notebook Kaggle GPU.

Données (à attacher au notebook comme "Input") :
  * Compétition Kaggle « asl-signs » (Google Isolated Sign Language Recognition) :
    250 signes du quotidien, ~94k clips, 21 signeurs, landmarks MediaPipe Holistic.
  * Dataset privé « asl-med-holistic » (fichier medical_positions.npz) produit localement
    par scripts/extract_holistic_medical.py à partir de data/dataset_Aya_ASL.

Pipeline :
  1. Featurisation GISLR -> positions normalisées (cache par shards, reprise possible).
  2. Fusion avec les classes médicales ayant assez d'exemples (--min-med-train).
  3. Splits indépendants du signeur : GISLR par participant (3 test, 3 validation),
     médical = split groupé existant (split_manifest.csv).
  4. Entraînement comparatif GRU / LSTM / TCN / Transformer (même budget, AMP, augmentations).
     Checkpoint à chaque époque -> reprise automatique après interruption.
  5. Sélection par macro-F1 de VALIDATION ; le test n'est lu que pour le rapport final.
  6. Export : /kaggle/working/export/asl_model.pt + model_card.json + comparison.json.

Usage dans une cellule Kaggle :
    !python /kaggle/input/asl-med-code/asl_train.py --epochs 40
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FEATURE_VERSION = "holistic-gislr-v1"
SIZES = {"face": 468, "pose": 33, "left_hand": 21, "right_hand": 21}
POSE_IDX = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
FACE_IDX = [1, 10, 152, 33, 263, 133, 362, 159, 386, 145, 374, 61, 291, 13, 14, 105, 334, 0, 17]
N_POS = (21 + 21 + len(POSE_IDX) + len(FACE_IDX)) * 2  # 148
D_FEAT = 2 * N_POS + 4  # 300
T_MAX = 64
MIN_FRAMES = 4
# Même gloss ASL dans les deux sources -> une seule classe.
MERGE_MED_TO_GISLR = {"SICK": "sick"}


# --- BEGIN SHARED (copié à l'identique depuis src/asl_med/holistic.py) ---
def positions_from_landmarks(frames, lm, t_max=64, min_frames=4):
    """Landmarks bruts -> (pos (T,148) float32 avec NaN, gap (T,), info) ou (None, raison).

    Normalisation : centre = milieu des épaules (par frame, médiane en repli),
    échelle = largeur d'épaules médiane du clip. Sous-échantillonnage uniforme à t_max.
    """
    frames = np.asarray(frames)
    T = len(frames)
    if T < min_frames:
        return None, "trop_court"
    if T > t_max:
        idx = np.linspace(0, T - 1, t_max).round().astype(int)
        frames = frames[idx]
        lm = {k: v[idx] for k, v in lm.items()}
        T = t_max
    lh = lm["left_hand"][:, :, :2]
    rh = lm["right_hand"][:, :, :2]
    left_ok = ~np.isnan(lh[:, :, 0]).all(axis=1)
    right_ok = ~np.isnan(rh[:, :, 0]).all(axis=1)
    if not (left_ok.any() or right_ok.any()):
        return None, "aucune_main"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sh = lm["pose"][:, [11, 12], :2]
        center = np.nanmean(sh, axis=1)
        width = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)
        c_med = np.nanmedian(center, axis=0)
        w_med = np.nanmedian(width)
    if not np.isfinite(w_med) or w_med < 1e-4 or not np.all(np.isfinite(c_med)):
        return None, "epaules_absentes"
    center = np.where(np.isnan(center), c_med, center)

    def norm(a):
        return (a - center[:, None, :]) / w_med

    parts = [norm(lh), norm(rh), norm(lm["pose"][:, POSE_IDX, :2]), norm(lm["face"][:, FACE_IDX, :2])]
    pos = np.concatenate([p.reshape(T, -1) for p in parts], axis=1).astype(np.float32)
    gap = np.diff(frames, prepend=frames[0]).astype(np.float32)
    info = {"n_frames": int(T), "left": float(left_ok.mean()), "right": float(right_ok.mean())}
    return (pos, gap, info), None


def features_from_positions(pos, gap):
    """(T,148) positions (NaN = absent) + gaps -> (X (T,300), M (T,300) bool)."""
    T = pos.shape[0]
    obs = ~np.isnan(pos)
    vel = np.zeros_like(pos)
    vobs = np.zeros_like(obs)
    vel[1:] = (pos[1:] - pos[:-1]) / np.maximum(gap[1:, None], 1.0)
    vobs[1:] = obs[1:] & obs[:-1]
    left_ok = obs[:, 0:42].any(axis=1)
    right_ok = obs[:, 42:84].any(axis=1)
    face_ok = obs[:, 110:148].any(axis=1)
    ind = np.stack([left_ok, right_ok, face_ok], axis=1).astype(np.float32)
    dt = (np.minimum(gap, 10.0) / 10.0)[:, None]
    X = np.concatenate([np.where(obs, pos, 0), np.where(vobs, vel, 0), ind, dt], axis=1).astype(np.float32)
    M = np.concatenate([obs, vobs, np.ones((T, 4), dtype=bool)], axis=1)
    return X, M
# --- END SHARED ---


# =============================================================================== données
def load_gislr_parquet(path):
    import pandas as pd

    d = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y"])
    frames = np.sort(d["frame"].unique())
    fi = np.searchsorted(frames, d["frame"].to_numpy())
    li = d["landmark_index"].to_numpy()
    types = d["type"].to_numpy()
    xy = d[["x", "y"]].to_numpy(dtype=np.float32)
    lm = {k: np.full((len(frames), n, 2), np.nan, dtype=np.float32) for k, n in SIZES.items()}
    for k in SIZES:
        m = types == k
        lm[k][fi[m], li[m]] = xy[m]
    return frames, lm


def _featurize_one(path):
    try:
        res, why = positions_from_landmarks(*load_gislr_parquet(path), t_max=T_MAX, min_frames=MIN_FRAMES)
    except Exception as e:  # noqa: BLE001
        return None, f"erreur:{type(e).__name__}"
    if res is None:
        return None, why
    pos, gap, _ = res
    P = np.full((T_MAX, N_POS), np.nan, np.float16)
    G = np.zeros(T_MAX, np.float32)
    P[: len(pos)] = pos
    G[: len(gap)] = gap
    return (P, G, len(pos)), None


def find_first(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return hits[0]
    return None


def featurize_gislr(gislr_dir, cache_dir, extra_cache_dirs, shard_size, workers, limit):
    import pandas as pd

    df = pd.read_csv(os.path.join(gislr_dir, "train.csv"))
    if limit:
        df = df.groupby("sign", group_keys=False).apply(lambda g: g.head(max(1, limit // 250)))
    df = df.reset_index(drop=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(len(df) / shard_size)
    tag = f"n{len(df)}_s{shard_size}"
    for s in range(n_shards):
        name = f"gislr_{tag}_shard{s:03d}.npz"
        out = cache_dir / name
        if out.exists():
            continue
        prev = None
        for d in extra_cache_dirs:  # cache d'un run précédent attaché en input
            hits = glob.glob(os.path.join(d, "**", name), recursive=True)
            if hits:
                prev = hits[0]
                break
        if prev:
            shutil.copy(prev, out)
            print(f"  shard {s} repris de {prev}", flush=True)
            continue
        sub = df.iloc[s * shard_size:(s + 1) * shard_size]
        paths = [os.path.join(gislr_dir, p) for p in sub["path"]]
        t0 = time.time()
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_featurize_one, paths, chunksize=64))
        else:  # Windows local / débogage
            results = [_featurize_one(p) for p in paths]
        keep = [i for i, (r, _) in enumerate(results) if r is not None]
        drops = {}
        for r, why in results:
            if r is None:
                drops[why] = drops.get(why, 0) + 1
        np.savez(out,
                 pos=np.stack([results[i][0][0] for i in keep]) if keep else np.zeros((0, T_MAX, N_POS), np.float16),
                 gap=np.stack([results[i][0][1] for i in keep]) if keep else np.zeros((0, T_MAX), np.float32),
                 lengths=np.array([results[i][0][2] for i in keep], dtype=np.int64),
                 row=np.array(sub.index[keep], dtype=np.int64))
        print(f"  shard {s+1}/{n_shards} : {len(keep)} clips, écartés {drops}, {time.time()-t0:.0f}s", flush=True)
    parts = [np.load(cache_dir / f"gislr_{tag}_shard{s:03d}.npz") for s in range(n_shards)]
    pos = np.concatenate([p["pos"] for p in parts])
    gap = np.concatenate([p["gap"] for p in parts])
    lengths = np.concatenate([p["lengths"] for p in parts])
    rows = np.concatenate([p["row"] for p in parts])
    sub = df.iloc[rows]
    paths = np.array([os.path.join(gislr_dir, p) for p in sub["path"]])
    return pos, gap, lengths, sub["sign"].to_numpy(), sub["participant_id"].to_numpy(), paths


def gislr_split(participants, seed=42):
    signers = sorted(set(int(p) for p in participants))
    random.Random(seed).shuffle(signers)
    split_of = {s: ("test" if i < 3 else "validation" if i < 6 else "train") for i, s in enumerate(signers)}
    return np.array([split_of[int(p)] for p in participants]), split_of


# ============================================================================= torch utils
def build_mirror_perm():
    pts = list(range(21, 42)) + list(range(0, 21))  # échange mains gauche/droite
    pose_pairs = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11}
    pts += [42 + pose_pairs.get(i, i) for i in range(13)]
    face_pairs = {3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9, 11: 12, 12: 11, 15: 16, 16: 15}
    pts += [55 + face_pairs.get(i, i) for i in range(19)]
    coord = []
    for p in pts:
        coord += [2 * p, 2 * p + 1]
    return coord


def torch_features(pos, gap):
    """Version torch (batch) de features_from_positions. pos (B,T,148) NaN = absent."""
    import torch

    obs = ~torch.isnan(pos)
    p0 = torch.nan_to_num(pos, nan=0.0)
    vel = torch.zeros_like(p0)
    vobs = torch.zeros_like(obs)
    vel[:, 1:] = (p0[:, 1:] - p0[:, :-1]) / torch.clamp(gap[:, 1:, None], min=1.0)
    vobs[:, 1:] = obs[:, 1:] & obs[:, :-1]
    vel = torch.where(vobs, vel, torch.zeros_like(vel))
    ind = torch.stack([obs[..., 0:42].any(-1), obs[..., 42:84].any(-1), obs[..., 110:148].any(-1)], -1).float()
    dt = (torch.clamp(gap, max=10.0) / 10.0)[..., None]
    return torch.cat([p0, vel, ind, dt], -1)


class GPUData:
    """Toutes les séquences sur GPU (float16) + augmentation et featurisation en batch."""

    def __init__(self, pos, gap, lengths, y, device):
        import torch

        self.pos = torch.from_numpy(pos).to(device)  # float16 NaN
        self.gap = torch.from_numpy(gap.astype(np.float32)).to(device)
        self.len = torch.from_numpy(lengths.astype(np.int64)).to(device)
        self.y = torch.from_numpy(y.astype(np.int64)).to(device)
        self.device = device
        self.mirror = torch.tensor(build_mirror_perm(), device=device)

    def __len__(self):
        return len(self.y)

    def batch(self, idx, augment=False):
        import torch

        pos = self.pos[idx].float()
        gap = self.gap[idx]
        L = self.len[idx].clone()
        B, T, _ = pos.shape
        if augment:
            # 1) miroir (signeur gaucher) p=0.5
            flip = torch.rand(B, device=self.device) < 0.5
            mpos = pos[..., self.mirror].clone()
            mpos[..., 0::2] = -mpos[..., 0::2]
            pos = torch.where(flip[:, None, None], mpos, pos)
            # 2) affine 2D : échelle, rotation, translation
            ang = (torch.rand(B, device=self.device) - 0.5) * math.radians(20)
            sc = 0.9 + 0.2 * torch.rand(B, device=self.device)
            sh = (torch.rand(B, 2, device=self.device) - 0.5) * 0.2
            xy = pos.view(B, T, -1, 2)
            c, s = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
            x2 = sc[:, None, None] * (c * xy[..., 0] - s * xy[..., 1]) + sh[:, None, None, 0]
            y2 = sc[:, None, None] * (s * xy[..., 0] + c * xy[..., 1]) + sh[:, None, None, 1]
            pos = torch.stack([x2, y2], -1).view(B, T, -1)
            # 3) recadrage + rééchantillonnage temporel (vitesse 0.8x-1.25x)
            frame_t = torch.cumsum(gap, 1)
            crop = 0.8 + 0.2 * torch.rand(B, device=self.device)
            span = torch.clamp((L.float() * crop).round(), min=MIN_FRAMES)
            start = ((L.float() - span) * torch.rand(B, device=self.device)).floor()
            newL = torch.clamp((span * (0.8 + 0.45 * torch.rand(B, device=self.device))).round(), MIN_FRAMES, T).long()
            ar = torch.arange(T, device=self.device)[None, :].float()
            src = start[:, None] + ar / torch.clamp(newL[:, None].float() - 1, min=1) * (span[:, None] - 1)
            src = torch.minimum(src.round().long(), (L - 1)[:, None])
            pos = torch.gather(pos, 1, src[..., None].expand(-1, -1, pos.shape[-1]))
            ft = torch.gather(frame_t, 1, src)
            gap = torch.diff(ft, dim=1, prepend=ft[:, :1])
            gap = torch.clamp(gap, min=0.0)
            L = newL
            valid = ar < L[:, None]
            pos = torch.where(valid[..., None], pos, torch.full_like(pos, float("nan")))
            gap = torch.where(valid, gap, torch.zeros_like(gap))
            # 4) suppression aléatoire de la main la moins présente sur quelques frames
            drop = (torch.rand(B, T, device=self.device) < 0.05)[..., None]
            hand_cols = torch.zeros(pos.shape[-1], dtype=torch.bool, device=self.device)
            hand_cols[:84] = True
            pos = torch.where(drop & hand_cols, torch.full_like(pos, float("nan")), pos)
        X = torch_features(pos, gap)
        valid = torch.arange(T, device=self.device)[None, :] < L[:, None]
        X = X * valid[..., None]
        return X, L, self.y[idx]


# ================================================================================ modèles
def make_model(arch, num_classes, d_in=D_FEAT):
    import torch
    import torch.nn as nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    def masked_pool(h, L):
        T = h.shape[1]
        valid = (torch.arange(T, device=h.device)[None, :] < L[:, None]).unsqueeze(-1)
        mean = (h * valid).sum(1) / L.clamp(min=1).unsqueeze(-1).float()
        mx = h.masked_fill(~valid, -1e4).max(1).values
        return torch.cat([mean, mx], -1)

    class RNN(nn.Module):
        def __init__(self, cell, hidden=192, layers=2, dropout=0.3):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU())
            C = nn.GRU if cell == "gru" else nn.LSTM
            self.rnn = C(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, num_classes))

        def forward(self, x, L):
            T = x.shape[1]
            h = self.inp(x)
            packed = pack_padded_sequence(h, L.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
            return self.head(masked_pool(out, L))

    class TCN(nn.Module):
        def __init__(self, ch=256, dilations=(1, 2, 4, 8, 1, 2, 4), k=5, dropout=0.3):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, ch), nn.LayerNorm(ch), nn.GELU())
            self.blocks = nn.ModuleList()
            for d in dilations:
                self.blocks.append(nn.Sequential(
                    nn.Conv1d(ch, ch, k, padding=d * (k - 1) // 2, dilation=d, groups=ch),
                    nn.BatchNorm1d(ch), nn.Conv1d(ch, ch, 1), nn.GELU(), nn.Dropout(0.1)))
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * ch, num_classes))

        def forward(self, x, L):
            T = x.shape[1]
            valid = (torch.arange(T, device=x.device)[None, :] < L[:, None]).unsqueeze(1).float()
            h = self.inp(x).transpose(1, 2) * valid
            for b in self.blocks:
                h = (h + b(h)) * valid
            return self.head(masked_pool(h.transpose(1, 2), L))

    class Transformer(nn.Module):
        def __init__(self, dim=256, layers=4, heads=4, dropout=0.3):
            super().__init__()
            self.inp = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, dim), nn.LayerNorm(dim), nn.GELU())
            self.pos = nn.Parameter(torch.zeros(1, T_MAX, dim))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.1, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Dropout(dropout), nn.Linear(2 * dim, num_classes))

        def forward(self, x, L):
            T = x.shape[1]
            pad = torch.arange(T, device=x.device)[None, :] >= L[:, None]
            h = self.enc(self.inp(x) + self.pos[:, :T], src_key_padding_mask=pad)
            return self.head(masked_pool(h, L))

    if arch in ("gru", "lstm"):
        return RNN(arch)
    if arch == "tcn":
        return TCN()
    if arch == "transformer":
        return Transformer()
    raise ValueError(arch)


# ============================================================================== métriques
def metrics(y, p, topk_hit, n_classes):
    from sklearn.metrics import balanced_accuracy_score, f1_score

    present = np.unique(y)
    return {
        "n": int(len(y)),
        "accuracy": float((y == p).mean()) if len(y) else 0.0,
        "top5_accuracy": float(topk_hit.mean()) if len(y) else 0.0,
        "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)) if len(y) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y, p)) if len(y) else 0.0,
    }


def evaluate(model, data, idx, norm, bs, n_classes):
    import torch

    model.eval()
    ys, ps, hits, probs_all = [], [], [], []
    mean, std = norm
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=data.device.type == "cuda"):
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            X, L, y = data.batch(b, augment=False)
            X = torch.clamp((X - mean) / std, -10, 10) * (torch.arange(X.shape[1], device=X.device)[None, :] < L[:, None])[..., None]
            out = model(X, L).float()
            top5 = out.topk(min(5, n_classes), -1).indices
            ys.append(y.cpu().numpy()); ps.append(out.argmax(-1).cpu().numpy())
            hits.append((top5 == y[:, None]).any(-1).cpu().numpy())
    if not ys:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(hits)


def export_sign_library(model, state_dict, data, train_idx, src, y, classes, g_paths, norm, out_dir, device):
    """Choisit pour chaque signe GISLR le clip d'entraînement le plus net (mains visibles x
    probabilité du bon signe) et exporte ses landmarks 3D COMPLETS (543 points) pour l'avatar."""
    import torch

    model.load_state_dict(state_dict); model.eval()
    mean, std = norm
    tr = train_idx[torch.from_numpy(src[train_idx.cpu().numpy()] == "gislr").to(device)]
    probs = torch.zeros(len(tr), device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        for i in range(0, len(tr), 1024):
            b = tr[i:i + 1024]
            X, L, yb = data.batch(b)
            X = torch.clamp((X - mean) / std, -10, 10) * (torch.arange(X.shape[1], device=device)[None, :] < L[:, None])[..., None]
            probs[i:i + len(b)] = torch.softmax(model(X, L).float(), -1).gather(1, yb[:, None])[:, 0]
    pos = data.pos[tr]
    hand = (~torch.isnan(pos[..., :84].float())).any(-1).float()
    valid = torch.arange(pos.shape[1], device=device)[None, :] < data.len[tr][:, None]
    presence = (hand * valid).sum(1) / valid.sum(1).clamp(min=1)
    # préférence pour les signeurs main droite (avatar cohérent ; aucun clip n'est retourné en miroir)
    rcount = ((~torch.isnan(pos[..., 42:84].float())).any(-1).float() * valid).sum(1)
    lcount = ((~torch.isnan(pos[..., 0:42].float())).any(-1).float() * valid).sum(1)
    right_dom = (rcount >= lcount).float()
    score = (probs * presence.clamp(max=0.9) * (0.5 + 0.5 * right_dom)).cpu().numpy()
    ycpu = data.y[tr].cpu().numpy(); trc = tr.cpu().numpy()
    arrays, meta = {}, {}
    for c, name in enumerate(classes):
        m = np.where(ycpu == c)[0]
        if len(m) == 0:
            continue
        j = m[np.argmax(score[m])]
        gi = int(trc[j])  # les clips GISLR sont en tête des tableaux concaténés
        frames, lm = load_gislr_parquet_xyz(g_paths[gi])
        arr = np.concatenate([lm["face"], lm["left_hand"], lm["pose"], lm["right_hand"]], 1).astype(np.float16)
        arrays[name] = arr
        meta[name] = {"source": "GISLR asl-signs (train)", "file": os.path.relpath(g_paths[gi], os.path.dirname(os.path.dirname(g_paths[gi]))),
                      "n_frames": int(len(frames)), "model_prob": float(probs[j]), "hand_presence": float(presence[j]),
                      "dominant_hand": "droite" if float(right_dom[j]) > 0 else "gauche"}
    np.savez_compressed(out_dir / "sign_library_gislr.npz", **arrays)
    (out_dir / "sign_library_gislr.json").write_text(json.dumps({
        "layout": "face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542 (ordre GISLR) ; x,y,z normalisés image",
        "signs": meta}, indent=1))
    print(f"Bibliothèque de signes : {len(arrays)} signes exportés", flush=True)


def load_gislr_parquet_xyz(path):
    import pandas as pd

    d = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(d["frame"].unique())
    fi = np.searchsorted(frames, d["frame"].to_numpy())
    lm = {k: np.full((len(frames), n, 3), np.nan, dtype=np.float32) for k, n in SIZES.items()}
    types = d["type"].to_numpy(); li = d["landmark_index"].to_numpy(); xyz = d[["x", "y", "z"]].to_numpy(np.float32)
    for k in SIZES:
        m = types == k
        lm[k][fi[m], li[m]] = xyz[m]
    return frames, lm


# ================================================================================== main
def main():
    import torch
    import torch.nn as nn

    ap = argparse.ArgumentParser()
    ap.add_argument("--gislr-dir", default=None)
    ap.add_argument("--med-file", default=None)
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--archs", default="gru,lstm,tcn,transformer")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-med-train", type=int, default=20)
    ap.add_argument("--shard-size", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0, help="debug : nb max de clips GISLR")
    ap.add_argument("--time-budget-h", type=float, default=11.0, help="arrêt propre avant la limite Kaggle")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-tag", default="", help="nouveau dossier runs_<tag> : ne reprend pas les runs d'un autre tag")
    a = ap.parse_args()

    t_start = time.time()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    gislr_dir = a.gislr_dir or os.path.dirname(find_first(["/kaggle/input/**/asl-signs/train.csv",
                                                             "/kaggle/input/**/train.csv"]) or "")
    med_file = a.med_file or find_first(["/kaggle/input/**/medical_positions.npz"])
    if not gislr_dir or not os.path.exists(os.path.join(gislr_dir, "train.csv")):
        raise SystemExit("Données GISLR introuvables : attache la compétition 'asl-signs' au notebook.")
    print("GISLR :", gislr_dir, "| médical :", med_file, flush=True)
    prev_dirs = [d for d in glob.glob("/kaggle/input/*") if d != gislr_dir and "asl-signs" not in d]

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device :", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)

    # ---------- parité numpy / torch des features (garde-fou)
    rng = np.random.default_rng(0)
    tp = rng.normal(size=(20, N_POS)).astype(np.float32); tp[3:6, :42] = np.nan; tg = np.ones(20, np.float32); tg[7] = 3
    Xn, _ = features_from_positions(tp, tg)
    Xt = torch_features(torch.from_numpy(tp)[None], torch.from_numpy(tg)[None])[0].numpy()
    assert np.allclose(Xn, Xt, atol=1e-5), "features numpy/torch divergentes"

    # ---------- données
    print("Featurisation GISLR…", flush=True)
    g_pos, g_gap, g_len, g_sign, g_part, g_paths = featurize_gislr(gislr_dir, work / "cache", prev_dirs,
                                                          a.shard_size, a.workers, a.limit)
    g_split, split_of = gislr_split(g_part, a.seed)
    classes = sorted(set(g_sign.tolist()))
    src = ["gislr"] * len(g_sign)
    labels = list(g_sign)
    pos_l, gap_l, len_l, split_l = [g_pos], [g_gap], [g_len], [g_split]
    med_info = {}
    if med_file:
        z = np.load(med_file, allow_pickle=False)
        lab = np.array([MERGE_MED_TO_GISLR.get(s, s) for s in z["label"]])
        sp = z["split"]
        counts = {l: int(((lab == l) & (sp == "train")).sum()) for l in set(lab)}
        keep_lab = sorted(l for l, c in counts.items() if c >= a.min_med_train)
        keep = np.isin(lab, keep_lab)
        med_info = {"kept_classes": keep_lab, "excluded_classes": {l: c for l, c in counts.items() if c < a.min_med_train},
                    "n_clips": int(keep.sum())}
        print("Médical gardé :", med_info, flush=True)
        classes = sorted(set(classes) | set(keep_lab))
        pos_l.append(z["pos"][keep]); gap_l.append(z["gap"][keep]); len_l.append(z["lengths"][keep]); split_l.append(sp[keep])
        labels += list(lab[keep]); src += ["medical"] * int(keep.sum())
    cid = {c: i for i, c in enumerate(classes)}
    pos = np.concatenate(pos_l).astype(np.float16)
    gap = np.concatenate(gap_l)
    lengths = np.concatenate(len_l)
    split = np.concatenate(split_l)
    y = np.array([cid[l] for l in labels])
    src = np.array(src)
    print(f"Total {len(y)} clips | {len(classes)} classes | "
          + ", ".join(f"{s}={int((split == s).sum())}" for s in ("train", "validation", "test")), flush=True)
    data = GPUData(pos, gap, lengths, y, device)
    idx = {s: torch.from_numpy(np.where(split == s)[0]).to(device) for s in ("train", "validation", "test")}

    # ---------- normalisation (stats sur train, sans augmentation)
    norm_file = work / "export" / "norm.npz"
    norm_file.parent.mkdir(parents=True, exist_ok=True)
    s1 = torch.zeros(D_FEAT, device=device, dtype=torch.float64); s2 = torch.zeros_like(s1); cnt = torch.zeros_like(s1)
    chunk = 2048 if device.type == "cuda" else 128
    for i in range(0, len(idx["train"]), chunk):
        b = idx["train"][i:i + chunk]
        X, L, _ = data.batch(b)
        pb = data.pos[b].float()
        obs = ~torch.isnan(pb)
        vobs = torch.zeros_like(obs); vobs[:, 1:] = obs[:, 1:] & obs[:, :-1]
        valid = (torch.arange(X.shape[1], device=device)[None, :] < L[:, None])[..., None]
        M = torch.cat([obs, vobs, torch.ones(*obs.shape[:2], 4, dtype=torch.bool, device=device)], -1) & valid
        Xd = X.double()
        s1 += (Xd * M).sum((0, 1)); s2 += (Xd ** 2 * M).sum((0, 1)); cnt += M.sum((0, 1))
    mean = (s1 / cnt.clamp(min=1)); std = torch.sqrt((s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0)).clamp(min=1e-3)
    mean, std = mean.float(), std.float()
    np.savez(norm_file, mean=mean.cpu().numpy(), std=std.cpu().numpy())

    # ---------- échantillonnage équilibré (poids ∝ effectif^-0.5)
    ytr = data.y[idx["train"]]
    cc = torch.bincount(ytr, minlength=len(classes)).float().clamp(min=1)
    samp_w = cc[ytr] ** -0.5
    loss_w = (cc.sum() / (len(classes) * cc)) ** 0.25

    def prep(X, L):
        valid = (torch.arange(X.shape[1], device=device)[None, :] < L[:, None])[..., None]
        return torch.clamp((X - mean) / std, -10, 10) * valid

    comparison = {}
    runs_name = f"runs_{a.run_tag}" if a.run_tag else "runs"
    comp_file = work / (f"comparison_{a.run_tag}.json" if a.run_tag else "comparison.json")
    if comp_file.exists():
        comparison = json.loads(comp_file.read_text())
    archs = [s.strip() for s in a.archs.split(",") if s.strip()]
    steps_per_epoch = math.ceil(len(idx["train"]) / a.bs)

    for arch in archs:
        run = work / runs_name / arch
        run.mkdir(parents=True, exist_ok=True)
        last, best_p = run / "last.pt", run / "best.pt"
        if not last.exists():
            prev = None
            for d in prev_dirs:
                hits = glob.glob(os.path.join(d, "**", runs_name, arch, "last.pt"), recursive=True)
                if hits:
                    prev = Path(hits[0]); break
            if prev:
                print(f"[{arch}] reprise depuis {prev.parent}", flush=True)
                for f in prev.parent.glob("*"):
                    shutil.copy(f, run / f.name)
        model = make_model(arch, len(classes)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch,
                                                    pct_start=0.1, anneal_strategy="cos")
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        crit = nn.CrossEntropyLoss(weight=loss_w, label_smoothing=0.1)
        state = {"epoch": 0, "best": -1.0, "best_epoch": 0, "history": [], "done": False}
        if last.exists():
            ck = torch.load(last, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"]); state = ck["state"]
            print(f"[{arch}] reprise à l'époque {state['epoch']} (meilleur F1 val {state['best']:.4f})", flush=True)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"[{arch}] {n_par:,} paramètres", flush=True)

        while not state["done"] and state["epoch"] < a.epochs:
            if (time.time() - t_start) / 3600 > a.time_budget_h:
                print("Budget temps atteint : arrêt propre, relancer pour reprendre.", flush=True)
                break
            ep = state["epoch"] + 1
            t0 = time.time(); model.train(); tot = 0.0
            order = idx["train"][torch.multinomial(samp_w, len(samp_w), replacement=True)]
            for i in range(0, len(order), a.bs):
                X, L, yb = data.batch(order[i:i + a.bs], augment=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = crit(model(prep(X, L), L).float(), yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()
                tot += loss.item() * len(yb)
            yv, pv, hv = evaluate(model, data, idx["validation"], (mean, std), 1024, len(classes))
            mv = metrics(yv, pv, hv, len(classes))
            med_mask = np.isin(src[idx["validation"].cpu().numpy()], ["medical"])
            mv_med = metrics(yv[med_mask], pv[med_mask], hv[med_mask], len(classes)) if med_mask.any() else {}
            rec = {"epoch": ep, "train_loss": tot / len(order), "val_macro_f1": mv["macro_f1"], "val_acc": mv["accuracy"],
                   "val_top5": mv["top5_accuracy"], "val_med_macro_f1": mv_med.get("macro_f1"), "sec": time.time() - t0}
            state["history"].append(rec); state["epoch"] = ep
            flag = ""
            if mv["macro_f1"] > state["best"]:
                state["best"], state["best_epoch"], flag = mv["macro_f1"], ep, " *"
                torch.save({"model": model.state_dict(), "epoch": ep}, best_p)
            if ep - state["best_epoch"] >= a.patience or ep >= a.epochs:
                state["done"] = True
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "state": state}, last)
            print(f"[{arch}] ep {ep:3d} loss {rec['train_loss']:.3f} | val F1 {mv['macro_f1']:.4f} acc {mv['accuracy']:.4f} "
                  f"top5 {mv['top5_accuracy']:.4f} | méd F1 {rec['val_med_macro_f1']} | {rec['sec']:.0f}s{flag}", flush=True)

        if not state["done"]:
            (work / "INCOMPLETE").write_text(f"{arch} interrompu à l'époque {state['epoch']}\n")
            break
        # ---------- rapport validation + test (meilleur checkpoint)
        model.load_state_dict(torch.load(best_p, map_location=device, weights_only=False)["model"])
        rep = {"params": n_par, "best_epoch": state["best_epoch"], "history": state["history"]}
        for s in ("validation", "test"):
            ys_, ps_, hs_ = evaluate(model, data, idx[s], (mean, std), 1024, len(classes))
            sm = src[idx[s].cpu().numpy()]
            rep[s] = {"all": metrics(ys_, ps_, hs_, len(classes))}
            for name in ("gislr", "medical"):
                m_ = sm == name
                if m_.any():
                    rep[s][name] = metrics(ys_[m_], ps_[m_], hs_[m_], len(classes))
            if s == "test":
                from sklearn.metrics import f1_score
                per = f1_score(ys_, ps_, labels=np.arange(len(classes)), average=None, zero_division=0)
                (run / "per_class_f1_test.json").write_text(json.dumps(dict(zip(classes, map(float, per))), indent=1))
        comparison[arch] = rep
        comp_file.write_text(json.dumps(comparison, indent=2))
        print(f"[{arch}] VAL {rep['validation']['all']} | TEST {rep['test']['all']}", flush=True)

    # ---------- sélection (validation) + export
    finished = {k: v for k, v in comparison.items() if "validation" in v}
    if not finished:
        print("Aucune architecture terminée ; relancer pour reprendre.")
        return
    best_arch = max(finished, key=lambda k: finished[k]["validation"]["all"]["macro_f1"])
    st = torch.load(work / runs_name / best_arch / "best.pt", map_location="cpu", weights_only=False)["model"]
    export = {
        "feature_version": FEATURE_VERSION, "arch": best_arch, "num_classes": len(classes), "class_names": classes,
        "class_source": {c: ("medical" if c in med_info.get("kept_classes", []) and c not in set(g_sign.tolist()) else
                             "gislr+medical" if c in med_info.get("kept_classes", []) else "gislr") for c in classes},
        "mean": mean.cpu().numpy().tolist(), "std": std.cpu().numpy().tolist(), "t_max": T_MAX,
        "state_dict": st, "selection": "max validation macro-F1",
        "metrics": {k: finished[best_arch][k] for k in ("validation", "test")},
    }
    torch.save(export, work / "export" / "asl_model.pt")
    card = {k: v for k, v in export.items() if k not in ("state_dict", "mean", "std")}
    card["comparison"] = {k: {"val_macro_f1": v["validation"]["all"]["macro_f1"], "test_macro_f1": v["test"]["all"]["macro_f1"],
                              "test_top5": v["test"]["all"]["top5_accuracy"], "params": v["params"]} for k, v in finished.items()}
    card["gislr_signer_split"] = {str(k): v for k, v in split_of.items()}
    card["medical"] = med_info
    (work / "export" / "model_card.json").write_text(json.dumps(card, indent=2))
    # ---------- bibliothèque de signes pour l'avatar : 1 vrai clip GISLR par classe
    try:
        export_sign_library(make_model(best_arch, len(classes)).to(device), st, data, idx["train"], src, y,
                            classes, g_paths, (mean, std), work / "export", device)
    except Exception as e:  # noqa: BLE001 - l'export du modèle reste valide
        print("Bibliothèque de signes non exportée :", e, flush=True)
    # Copie du code de featurisation pour traçabilité
    shutil.copy(__file__, work / "export" / "asl_train.py")
    print("EXPORT :", work / "export" / "asl_model.pt", "| meilleure archi (val) :", best_arch, flush=True)
    print(json.dumps(card["comparison"], indent=2))


if __name__ == "__main__":
    main()
