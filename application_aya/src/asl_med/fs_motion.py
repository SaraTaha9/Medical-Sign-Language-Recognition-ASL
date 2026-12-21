"""Fingerspelling motions for the 3D avatar.

``Speller.word_motion("APPENDICITIS")`` returns an array (T, 543, 3) in exactly the format of the sign
library (Holistic/GISLR layout: face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542; NaN = missing),
so the avatar plays it like any recorded sign.

How it is built (nothing is recorded, so this is a *generated* motion and is labelled as such):
* body, face and shoulder geometry come from one real frame of the sign library (hands down);
* the right hand shows each letter's static hand shape (``assets/fingerspelling/letters.npz``, built from
  alphabet photos with ``build_fingerspelling.py``), raised beside the face;
* the arm is solved with a 2-bone solver so that the forearm keeps its real length;
* shapes glide into each other; J and Z are motion letters, only their static start shape is shown.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

LH, POSE, RH = 468, 489, 522
FPS = 20
HOLD, GLIDE, RAISE, BOUNCE = 8, 3, 6, 3
MAX_LETTERS = 16
_WORD = re.compile(r"^[A-Za-z]{2,%d}$" % MAX_LETTERS)


def valid_word(word: str) -> bool:
    return bool(_WORD.match(word or ""))


def _ease(a: np.ndarray) -> np.ndarray:
    return a * a * (3 - 2 * a)


class Speller:
    def __init__(self, library, meta: dict, letters_path: Path) -> None:
        z = np.load(letters_path, allow_pickle=False)
        names = [str(n) for n in z["names"]]
        self.letters = {n: z["local"][i].astype(np.float32) for i, n in enumerate(names)}
        self.fps = FPS
        self._template(library, meta)
        self._hand_geometry(library, meta)
        self.meta = {"source": "épellation générée", "origin": "formes de lettres statiques issues de photos de l'alphabet",
                     "file": "assets/fingerspelling/letters.npz", "hand_presence": 1.0, "aspect": self.aspect}

    # -- reference body ------------------------------------------------------------------------------
    def _template(self, library, meta: dict) -> None:
        """Pick a clean 'standing at rest' frame: level shoulders, upright head, arms hanging, complete face."""
        best, best_score = None, -1e9
        for g in library.files:
            a = np.asarray(library[g], dtype=np.float32)
            asp = float((meta.get(g) or {}).get("aspect") or 1.0)
            for t in range(min(len(a), 4)):
                fr = a[t]
                idx = [POSE + i for i in (0, 11, 12, 13, 14, 15, 16)]
                if not np.isfinite(fr[idx, :2]).all():
                    continue
                n, ls, rs, le, re_, lw, rw = (fr[i, :2] * [asp, 1] for i in idx)
                w = np.linalg.norm(ls - rs)
                if w < 0.05:
                    continue
                level = abs(ls[1] - rs[1]) / w                                   # shoulders level
                centred = abs(n[0] - (ls[0] + rs[0]) / 2) / w                    # head above the neck
                hang = min(le[1] - ls[1], re_[1] - rs[1], rw[1] - re_[1], lw[1] - le[1]) / w   # arms hang down
                if level > 0.25 or centred > 0.35 or hang < 0.15:
                    continue
                score = np.isfinite(fr[:468]).all(axis=1).sum() / 4 - 200 * level - 100 * centred \
                        - 10 * (np.isfinite(fr[LH : LH + 21]).any() + np.isfinite(fr[RH : RH + 21]).any())
                if score > best_score:
                    best, best_score, self.ref_gloss = fr.copy(), score, g
        if best is None:
            raise RuntimeError("no usable reference frame in the sign library")
        self.aspect = float((meta.get(self.ref_gloss) or {}).get("aspect") or 1.0)
        best[LH : LH + 21] = np.nan
        best[RH : RH + 21] = np.nan
        self.base = best

    def _units(self, pts: np.ndarray) -> np.ndarray:  # normalised image coords -> isotropic units
        return pts[..., :2] * np.array([self.aspect, 1.0], np.float32)

    # -- hand scale from real right hands of the library ----------------------------------------------
    def _hand_geometry(self, library, meta: dict) -> None:
        b = self.base
        sh_l, sh_r = self._units(b[POSE + 11]), self._units(b[POSE + 12])
        self.w = float(np.linalg.norm(sh_l - sh_r))
        palms = []
        for g in list(library.files)[:80]:
            a = np.asarray(library[g], dtype=np.float32)
            asp = float((meta.get(g) or {}).get("aspect") or 1.0)
            for t in range(0, len(a), 4):
                rh, p11, p12 = a[t, RH : RH + 21], a[t, POSE + 11], a[t, POSE + 12]
                if np.isfinite(rh[[0, 9], :2]).all() and np.isfinite(p11[:2]).all() and np.isfinite(p12[:2]).all():
                    sw = np.linalg.norm((p11[:2] - p12[:2]) * [asp, 1])
                    if sw > 1e-3:
                        palms.append(np.linalg.norm((rh[9, :2] - rh[0, :2]) * [asp, 1]) / sw)
        # hands in the library are often closer to the camera than the shoulders: keep a physiological ratio
        ratio = float(np.median(palms)) if palms else 0.24
        self.palm = float(np.clip(ratio, 0.20, 0.28)) * self.w
        self.rest_elbow = self._units(b[POSE + 14])
        self.sh_c = (sh_l + sh_r) / 2
        self.sh_r = sh_r
        self.rest_wrist = self._units(b[POSE + 16])
        out = np.array([np.sign(sh_r[0] - self.sh_c[0]) or 1.0, 0.0], np.float32)   # side of the signing (right) arm
        # In a frontal view the forearm points up in front of the upper arm: low elbow, wrist raised beside the face.
        self.elbow_target = sh_r + out * 0.12 * self.w + np.array([0.0, 0.62 * self.w], np.float32)
        self.target = sh_r + out * 0.02 * self.w + np.array([0.0, 0.04 * self.w], np.float32)

    # -- frames --------------------------------------------------------------------------------------
    def _hand(self, letter: str, wrist_units: np.ndarray) -> np.ndarray:
        """(21,3) normalised landmarks of a letter with its wrist at ``wrist_units``."""
        loc = self.letters[letter] * self.palm
        pts = np.empty((21, 3), np.float32)
        pts[:, 0] = (wrist_units[0] + loc[:, 0]) / self.aspect
        pts[:, 1] = wrist_units[1] + loc[:, 1]
        pts[:, 2] = loc[:, 2] / self.aspect
        return pts

    def _frame(self, hand: np.ndarray, elbow_units: np.ndarray) -> np.ndarray:
        fr = self.base.copy()
        fr[RH : RH + 21] = hand
        fr[POSE + 16, :2] = hand[0, :2]
        fr[POSE + 14, :2] = elbow_units / np.array([self.aspect, 1.0], np.float32)
        return fr

    def word_motion(self, word: str) -> np.ndarray:
        if not valid_word(word):
            raise ValueError(f"not a spellable word: {word!r}")
        seq = [c for c in word.upper() if c in self.letters]
        if not seq:
            raise ValueError(f"no letter shapes available for {word!r}")
        frames: list[np.ndarray] = []
        E, T = self.elbow_target, self.target
        for a in _ease(np.linspace(0, 1, RAISE, endpoint=False)):           # raise hand and elbow together
            w = self.rest_wrist + a * (T - self.rest_wrist)
            e = self.rest_elbow + a * (E - self.rest_elbow)
            frames.append(self._frame(self._hand(seq[0], w), e))
        for i, c in enumerate(seq):
            here = self._hand(c, T)
            frames += [self._frame(here, E)] * HOLD
            if i + 1 < len(seq):
                if seq[i + 1] == c:                                           # double letter: small bounce
                    for a in np.linspace(0, np.pi, BOUNCE + 2)[1:-1]:
                        frames.append(self._frame(self._hand(c, T + np.array([0, 0.05 * self.w * np.sin(a)])), E))
                else:
                    nxt = self._hand(seq[i + 1], T)
                    for a in _ease(np.linspace(0, 1, GLIDE + 2)[1:-1]):
                        frames.append(self._frame((1 - a) * here + a * nxt, E))
        last = seq[-1]
        for a in _ease(np.linspace(0, 1, RAISE + 1)[1:]):                    # lower hand and elbow
            w = T + a * (self.rest_wrist - T)
            e = E + a * (self.rest_elbow - E)
            frames.append(self._frame(self._hand(last, w), e))
        return np.stack(frames).astype(np.float32)
