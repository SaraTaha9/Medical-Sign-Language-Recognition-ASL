"""Text -> sign output: build a sign video for a gloss sequence.

Two renderers share one sentence composer:

* ``skeleton`` : animates the stored MediaPipe landmarks of a real signer
  (pose + both hands). Works for every gloss that has landmark data; no
  video redistribution is involved.
* ``video``    : concatenates the original dataset clips (research licence,
  see data/dataset_Aya_ASL/licenses).

The best exemplar per gloss is the clip with the highest hand-detection ratio.
Hand drawing is a visualisation: hand size uses a fixed palm length in
shoulder-width units (landmark *classification* never uses this).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from asl_med.paths import DATASET_ROOT, LANDMARKS_MANIFEST, LANDMARKS_STABILIZED_DIR

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(11, 12), (11, 13), (12, 14), (0, 11), (0, 12)]
PALM = 0.30  # palm length in shoulder-width units (visualisation only)


@dataclass
class Exemplar:
    gloss: str
    asset_id: str
    split: str
    hand_ratio: float


class SignLibrary:
    """Maps a gloss to its best exemplar clip."""

    def __init__(self, manifest: Path = LANDMARKS_MANIFEST) -> None:
        m = pd.read_csv(manifest)
        m = m[m["status"].isin(["ok", "skipped_validated"])]
        self.by_gloss: dict[str, Exemplar] = {}
        for g, grp in m.groupby("canonical_label"):
            r = grp.sort_values("hand_detection_ratio", ascending=False).iloc[0]
            self.by_gloss[g] = Exemplar(g, r.asset_id, r.training_split, float(r.hand_detection_ratio))

    def glosses(self) -> list[str]:
        return sorted(self.by_gloss)

    def has(self, gloss: str) -> bool:
        return gloss in self.by_gloss

    def npz_path(self, gloss: str) -> Path:
        e = self.by_gloss[gloss]
        return LANDMARKS_STABILIZED_DIR / e.split / f"{e.asset_id}.npz"

    def video_path(self, gloss: str) -> Path:
        return DATASET_ROOT / "videos" / f"{self.by_gloss[gloss].asset_id}.mp4"


def _to_px(xy: np.ndarray, size: int) -> tuple[int, int]:
    # shoulder-width units, origin = shoulder midpoint -> canvas pixels
    return int(size * 0.5 + xy[0] * size * 0.24), int(size * 0.52 + xy[1] * size * 0.24)


def draw_skeleton_frame(d, t: int, size: int = 360) -> np.ndarray:
    img = np.full((size, size, 3), 250, np.uint8)
    pose = d["normalized_pose_xy"][t]
    pm = d["pose_landmark_mask"][t]
    for a, b in POSE_EDGES:
        if pm[a] and pm[b]:
            cv2.line(img, _to_px(pose[a], size), _to_px(pose[b], size), (120, 120, 120), 3, cv2.LINE_AA)
    if pm[0]:
        cv2.circle(img, _to_px(pose[0], size), int(size * 0.07), (150, 150, 150), 2, cv2.LINE_AA)
    colors = [(200, 90, 30), (30, 120, 220)]
    for s in (0, 1):
        if not d["stabilized_track_mask"][t, s]:
            continue
        pts = d["stabilized_hand_global"][t, s] + d["stabilized_hand_local"][t, s][:, :2] * PALM
        px = [_to_px(p, size) for p in pts]
        for a, b in HAND_EDGES:
            cv2.line(img, px[a], px[b], colors[s], 3, cv2.LINE_AA)
        for p in px:
            cv2.circle(img, p, 4, colors[s], -1, cv2.LINE_AA)
    return img


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (255, 255, 255), -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return img


def gloss_frames(lib: SignLibrary, gloss: str, mode: str = "skeleton", size: int = 360) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if mode == "skeleton":
        with np.load(lib.npz_path(gloss), allow_pickle=False) as d:
            arrs = {k: d[k] for k in ("normalized_pose_xy", "pose_landmark_mask", "stabilized_hand_global",
                                      "stabilized_hand_local", "stabilized_track_mask")}
        for t in range(len(arrs["normalized_pose_xy"])):
            frames.append(_caption(draw_skeleton_frame(arrs, t, size), gloss))
    else:
        cap = cv2.VideoCapture(str(lib.video_path(gloss)))
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            h, w = fr.shape[:2]
            s = size / max(h, w)
            fr = cv2.resize(fr, (int(w * s), int(h * s)))
            canvas = np.full((size, size, 3), 250, np.uint8)
            y0, x0 = (size - fr.shape[0]) // 2, (size - fr.shape[1]) // 2
            canvas[y0 : y0 + fr.shape[0], x0 : x0 + fr.shape[1]] = fr
            frames.append(_caption(canvas, gloss))
        cap.release()
    return frames


_KIND_NOTE = {"yes_no_question": "YES/NO QUESTION: eyebrows up, lean forward",
              "wh_question": "WH-QUESTION: eyebrows down, head slightly forward"}


def _note(img: np.ndarray, text: str) -> np.ndarray:
    if text:
        h = img.shape[0]
        cv2.rectangle(img, (0, h - 26), (img.shape[1], h), (255, 244, 214), -1)
        cv2.putText(img, text, (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 60, 0), 1, cv2.LINE_AA)
    return img


def render_sentence(glosses: list[str], out_path: Path, lib: SignLibrary | None = None,
                    mode: str = "skeleton", fps: int = 25, size: int = 360) -> tuple[Path, list[str]]:
    """Write one MP4 with the items signed in order. Returns (path, missing_items).

    Items: ``GLOSS`` (a sign in the library), ``SPELL:WORD`` (fingerspelling) and ``§kind`` markers
    (``§yes_no_question``, ``§wh_question``, ``§statement``, ``§command``) that start a new sentence:
    a longer pause is inserted and questions get an on-screen note about the facial marker that the
    skeleton itself cannot show.
    """
    lib = lib or SignLibrary()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from asl_med import fingerspelling as fs

    spell_ok = fs.available()
    is_marker = lambda g: g.startswith("§")
    is_spell = lambda g: g.startswith("SPELL:")
    signs = [g for g in glosses if not is_marker(g)]
    missing = [g for g in signs if not is_spell(g) and not lib.has(g)] + [g for g in signs if is_spell(g) and not spell_ok]
    playable = lambda g: is_marker(g) or (lib.has(g) if not is_spell(g) else spell_ok)
    shown = [g for g in glosses if playable(g)]
    if not any(not is_marker(g) for g in shown):
        raise ValueError(f"no sign available for: {glosses}")
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    blank = np.full((size, size, 3), 250, np.uint8)
    kind, first, pending_pause = "statement", True, False
    for idx, g in enumerate(shown):
        if is_marker(g):
            # ignore markers whose sentence has nothing playable
            nxt = next((x for x in shown[idx + 1:] if not is_marker(x)), None)
            nxt_pos = shown.index(nxt, idx + 1) if nxt else None
            if nxt is None or any(is_marker(x) for x in shown[idx + 1 : nxt_pos]):
                continue
            kind = g[1:]
            pending_pause = not first
            continue
        if pending_pause:  # longer pause between sentences
            for _ in range(int(0.7 * fps)):
                writer.write(_caption(blank.copy(), ""))
            pending_pause = False
        first = False
        frames_g = fs.spell_frames(g[6:], size, fps) if is_spell(g) else gloss_frames(lib, g, mode, size)
        for fr in frames_g:
            writer.write(_note(fr, _KIND_NOTE.get(kind, "")))
        for _ in range(int(0.3 * fps)):  # short pause between signs
            writer.write(_note(_caption(blank.copy(), ""), _KIND_NOTE.get(kind, "")))
    writer.release()
    if shutil.which("ffmpeg"):  # H.264 so that browsers can play it
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", str(out_path)], check=True)
        raw.unlink(missing_ok=True)
    else:
        raw.replace(out_path)
    return out_path, missing
