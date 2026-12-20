"""Reconnaissance de l'épellation ASL (fingerspelling) : features, modèle CTC, décodage.

Source unique de vérité : ce fichier est embarqué tel quel dans le notebook Kaggle
(kaggle/fs_train.py l'importe) ET utilisé par le serveur local pour l'inférence.

Données : compétition Kaggle « Google - American Sign Language Fingerspelling Recognition »
(landmarks MediaPipe Holistic, même format que notre extracteur local). Le modèle apprend
la suite de caractères d'une phrase épelée, sans alignement image/lettre (perte CTC).

Entrée brute par frame (FEAT_RAW = 98 valeurs xy) : main dominante (21 pts), autre main
(21 pts), 7 points de pose (nez, épaules, coudes, poignets). La main dominante est celle
qui est le plus souvent détectée ; si c'est la gauche, tout est mis en miroir (x -> 1-x)
pour que le modèle voie toujours une main droite.
"""

from __future__ import annotations

import math

import numpy as np

POSE_PTS = [0, 11, 12, 13, 14, 15, 16]  # nez, épaules G/D, coudes G/D, poignets G/D
POSE_SWAP = [0, 2, 1, 4, 3, 6, 5]       # après miroir, gauche <-> droite
N_RAW = 21 + 21 + len(POSE_PTS)          # 49 points xy
MAX_LEN = 320
FEAT_DIM = 42 + 2 + 2 + 42 + 1 + 42      # forme main dom., position, vitesse position, autre main, présence, vitesse forme


# ----------------------------------------------------------------------------- entrée brute
def raw_from_landmarks(lm: dict) -> np.ndarray | None:
    """lm : {"left_hand": (T,21,3), "right_hand": (T,21,3), "pose": (T,33,3)} (NaN = absent).
    Retourne (T', 49, 2) float32 avec main dominante en premier, frames sans main dominante retirées."""
    lh, rh = lm["left_hand"][..., :2], lm["right_hand"][..., :2]
    pose = lm["pose"][:, POSE_PTS, :2]
    n_l = int((~np.isnan(lh[:, 0, 0])).sum())
    n_r = int((~np.isnan(rh[:, 0, 0])).sum())
    if max(n_l, n_r) < 2:
        return None
    if n_l > n_r:  # signeur gaucher : miroir
        dom, oth = lh.copy(), rh.copy()
        dom[..., 0] = 1 - dom[..., 0]
        oth[..., 0] = 1 - oth[..., 0]
        pose = pose[:, POSE_SWAP].copy()
        pose[..., 0] = 1 - pose[..., 0]
    else:
        dom, oth = rh, lh
    keep = ~np.isnan(dom[:, 0, 0])
    raw = np.concatenate([dom, oth, pose], axis=1)[keep]
    return raw.astype(np.float32)


# ----------------------------------------------------------------------------- features
def _ffill(a: np.ndarray) -> np.ndarray:
    """Remplit les NaN par la dernière valeur valide (puis la première valide)."""
    out = a.copy()
    flat = out.reshape(out.shape[0], -1)
    valid = ~np.isnan(flat[:, 0])
    if not valid.any():
        return np.zeros_like(out)
    idx = np.where(valid, np.arange(len(flat)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(valid))
    idx[:first] = first
    return flat[idx].reshape(out.shape)


def features(raw: np.ndarray) -> np.ndarray:
    """(T,49,2) -> (T, FEAT_DIM) float32."""
    dom, oth, pose = raw[:, :21], raw[:, 21:42], raw[:, 42:]
    wrist = dom[:, 0]
    hs = np.linalg.norm(dom[:, 9] - dom[:, 0], axis=-1)
    hs = float(np.nanmedian(hs)) if np.isfinite(hs).any() else 0.1
    hs = max(hs, 1e-3)
    shape = (dom - wrist[:, None]) / hs                                   # (T,21,2)
    sh = _ffill(pose[:, 1:3])                                              # épaules (T,2,2)
    sc = sh.mean(1)
    sw = np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)
    sw = float(np.nanmedian(sw)) if np.isfinite(sw).any() and np.nanmedian(sw) > 1e-3 else 4 * hs
    if not np.isfinite(sc).all():
        sc = np.nan_to_num(sc, nan=0.5)
    pos = (wrist - sc) / sw                                                # (T,2)
    present = ~np.isnan(oth[:, 0, 0])
    other = np.where(present[:, None, None], (oth - wrist[:, None]) / sw, 0.0)
    vpos = np.diff(pos, axis=0, prepend=pos[:1])
    vshape = np.diff(shape, axis=0, prepend=shape[:1])
    f = np.concatenate([shape.reshape(len(raw), -1), pos, vpos * 10, other.reshape(len(raw), -1),
                        present[:, None].astype(np.float32), vshape.reshape(len(raw), -1) * 5], axis=1)
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def resample(x: np.ndarray, max_len: int = MAX_LEN) -> np.ndarray:
    if len(x) <= max_len:
        return x
    idx = np.linspace(0, len(x) - 1, max_len).round().astype(int)
    return x[idx]


# ----------------------------------------------------------------------------- modèle
def build_model(n_classes: int, d: int = 256, n_blocks: int = 8, heads: int = 4, kernel: int = 17, drop: float = 0.1):
    import torch
    import torch.nn as nn

    class ConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(d)
            self.pw1 = nn.Linear(d, 2 * d)
            self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
            self.bn = nn.BatchNorm1d(d)
            self.pw2 = nn.Linear(d, d)
            self.drop = nn.Dropout(drop)

        def forward(self, x, mask):
            h = self.ln(x)
            a, b = self.pw1(h).chunk(2, dim=-1)
            h = a * torch.sigmoid(b)
            h = h.masked_fill(~mask[..., None], 0.0).transpose(1, 2)
            h = self.bn(self.dw(h)).transpose(1, 2)
            h = self.pw2(torch.nn.functional.silu(h))
            return x + self.drop(h)

    class AttnBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
            self.ln2 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(drop), nn.Linear(4 * d, d))
            self.drop = nn.Dropout(drop)

        def forward(self, x, mask):
            h = self.ln1(x)
            h, _ = self.att(h, h, h, key_padding_mask=~mask, need_weights=False)
            x = x + self.drop(h)
            return x + self.drop(self.ff(self.ln2(x)))

    class FSModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(FEAT_DIM, d), nn.LayerNorm(d))
            self.blocks = nn.ModuleList()
            for _ in range(n_blocks):
                self.blocks.append(ConvBlock())
                self.blocks.append(AttnBlock())
            self.ln = nn.LayerNorm(d)
            self.head = nn.Linear(d, n_classes + 1)  # 0 = blank CTC

        def forward(self, x, mask):
            h = self.inp(x)
            for b in self.blocks:
                h = b(h, mask)
            return self.head(self.ln(h))  # (B,T,C+1) logits

    return FSModel()


# ----------------------------------------------------------------------------- décodage
def greedy_decode(logp: np.ndarray, chars: list[str]) -> str:
    best = logp.argmax(-1)
    out, prev = [], 0
    for k in best:
        if k != prev and k != 0:
            out.append(chars[k - 1])
        prev = k
    return "".join(out)


def beam_decode(logp: np.ndarray, chars: list[str], beam: int = 12, topk: int = 3, prune: float = -8.0):
    """Recherche en faisceau CTC (préfixes), sans modèle de langue.
    Retourne [(texte, probabilité normalisée entre les candidats retenus, log-prob)]."""
    def lse(*xs):
        m = max(xs)
        return m if m == -math.inf else m + math.log(sum(math.exp(x - m) for x in xs))

    beams = {(): (0.0, -math.inf)}  # préfixe -> (log p finissant par blank, log p finissant par non-blank)
    for t in range(logp.shape[0]):
        row = logp[t]
        cand = [k for k in range(1, len(row)) if row[k] > prune]
        nxt: dict = {}

        def add(prefix, pb, pnb):
            ob, onb = nxt.get(prefix, (-math.inf, -math.inf))
            nxt[prefix] = (lse(ob, pb), lse(onb, pnb))

        for prefix, (pb, pnb) in beams.items():
            ptot = lse(pb, pnb)
            add(prefix, ptot + row[0], -math.inf)              # blank
            if prefix:
                add(prefix, -math.inf, pnb + row[prefix[-1]])  # répétition du dernier caractère
            for k in cand:
                np_ = prefix + (k,)
                if prefix and prefix[-1] == k:
                    add(np_, -math.inf, pb + row[k])
                else:
                    add(np_, -math.inf, ptot + row[k])
        beams = dict(sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:beam])
    scored = sorted(((lse(*v), p) for p, v in beams.items()), key=lambda x: -x[0])[:topk]
    tot = lse(*[s for s, _ in scored]) if scored else 0.0
    return [("".join(chars[k - 1] for k in p), math.exp(s - tot), s) for s, p in scored]


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
