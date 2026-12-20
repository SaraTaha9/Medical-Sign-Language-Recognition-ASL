"""Fingerspelling fallback: spell words that have no sign in the dataset.

The library (``outputs/fingerspelling/letters.npz``) is built once from a folder of
alphabet photos with ``build_fingerspelling.py``.  Letters are static hand shapes,
so J and Z (which are motion letters in ASL) are shown as their static start shape
only - this is flagged in the UI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from asl_med.paths import OUTPUT_ROOT

FS_PATH = OUTPUT_ROOT / "fingerspelling" / "letters.npz"
MOTION_LETTERS = {"J", "Z"}
# neutral upper body in the stabilised frame (origin = shoulder midpoint, unit = shoulder width)
_POSE = {0: (0.0, -0.73), 11: (0.5, 0.0), 12: (-0.5, 0.0), 13: (0.55, 0.9), 14: (-0.55, 0.9)}
_HAND_POS = (-0.55, -0.35)  # wrist position of the spelling hand, beside the face


def available() -> bool:
    return FS_PATH.exists()


def load_letters(path: Path = FS_PATH) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {str(n): d["local"][i] for i, n in enumerate(d["names"])}


def letter_arrays(local: np.ndarray) -> dict:
    """One-frame arrays in the format ``sign_render.draw_skeleton_frame`` expects."""
    pose = np.zeros((1, 17, 2), np.float32)
    pmask = np.zeros((1, 17), bool)
    for i, (x, y) in _POSE.items():
        pose[0, i], pmask[0, i] = (x, y), True
    return {
        "normalized_pose_xy": pose, "pose_landmark_mask": pmask,
        "stabilized_hand_global": np.array([[_HAND_POS, (0, 0)]], np.float32),
        "stabilized_hand_local": np.stack([local, np.zeros_like(local)])[None].astype(np.float32),
        "stabilized_track_mask": np.array([[True, False]]),
    }


def spell_frames(word: str, size: int = 360, fps: int = 25, hold_s: float = 0.7, glide_s: float = 0.2):
    """Frames spelling ``word`` letter by letter (non-letters are skipped)."""
    from asl_med.sign_render import _caption, draw_skeleton_frame

    letters = load_letters()
    word = "".join(c for c in word.upper() if c in letters)
    frames, prev = [], None
    for ch in word:
        cur = letters[ch]
        if prev is not None:  # glide between hand shapes
            for a in np.linspace(0, 1, max(1, int(glide_s * fps)), endpoint=False):
                f = draw_skeleton_frame(letter_arrays((1 - a) * prev + a * cur), 0, size)
                frames.append(_caption(f, f"spell: {word}"))
        f = draw_skeleton_frame(letter_arrays(cur), 0, size)
        label = f"spell: {word}   [{ch}]" + ("  (static shape of a motion letter)" if ch in MOTION_LETTERS else "")
        frames += [_caption(f.copy(), label) for _ in range(int(hold_s * fps))]
        prev = cur
    return frames


def _find_letter_root(folder: Path) -> Path:
    """Folder that directly contains the per-letter sub-folders (searches up to 3 levels down)."""
    letters = set("abcdefghijklmnopqrstuvwxyz")

    def score(d: Path) -> int:
        return sum(1 for p in d.iterdir() if p.is_dir() and p.name.lower() in letters)

    best, best_score = folder, score(folder) if folder.is_dir() else 0
    if folder.is_dir():
        for depth_dirs in (list(folder.iterdir()), [q for p in folder.iterdir() if p.is_dir() for q in p.iterdir()]):
            for d in depth_dirs:
                if d.is_dir() and score(d) > best_score:
                    best, best_score = d, score(d)
    return best


def build_from_folder(folder: str | Path, max_images: int = 40) -> dict[str, int]:
    """Folder layout: ``folder/A/*.jpg ... folder/Z/*.jpg`` (e.g. the Kaggle 'ASL Alphabet').

    Nested layouts (``folder/asl_alphabet_train/A/...``) are found automatically.  For each
    letter the hand shape (wrist-centred, palm-scaled exactly like the training pipeline) is
    computed with MediaPipe Hands and the element-wise median is kept.
    """
    import cv2
    import mediapipe as mp

    folder = Path(folder)
    if not folder.is_dir():
        raise RuntimeError(f"folder not found: {folder.resolve()}  (create it and copy the letter folders A..Z into it)")
    root = _find_letter_root(folder)
    letter_dirs = {p.name.upper(): p for p in root.iterdir() if p.is_dir() and len(p.name) == 1 and p.name.isalpha()}
    if not letter_dirs:
        found = sorted(p.name for p in folder.iterdir())[:10]
        raise RuntimeError(
            f"no letter sub-folders (A, B, C ...) found under {folder.resolve()}.\n"
            f"  first entries found: {found or 'EMPTY FOLDER'}\n"
            "  expected: data/fingerspelling_images/A/*.jpg, .../B/*.jpg, ... (images must be inside letter folders)")
    print(f"letter folders found in {root}: {''.join(sorted(letter_dirs))}")

    names, shapes, report, unreadable = [], [], {}, 0
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)
    try:
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            d = letter_dirs.get(letter)
            if d is None:
                continue
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})[:max_images]
            got = []
            for p in imgs:
                im = cv2.imread(str(p))
                if im is None:
                    unreadable += 1
                    continue
                if min(im.shape[:2]) < 400:  # small photos (e.g. 200x200) detect much better when upscaled
                    k = 400 / min(im.shape[:2])
                    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
                rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                r = hands.process(rgb)
                if not r.multi_hand_landmarks:
                    continue
                pts = np.array([[l.x, l.y, l.z] for l in r.multi_hand_landmarks[0].landmark], np.float32)
                palm = float(np.linalg.norm(pts[9] - pts[0]))
                if palm > 1e-4:
                    got.append((pts - pts[0]) / palm)
            report[letter] = (len(got), len(imgs))
            print(f"  {letter}: hand found in {len(got)}/{len(imgs)} images")
            if got:
                names.append(letter)
                shapes.append(np.median(np.stack(got), axis=0))
    finally:
        hands.close()
    if not names:
        raise RuntimeError(f"no hand detected in any image under {root} (unreadable files: {unreadable}). "
                           "Check that the folders really contain photos of hands (not empty / not .zip).")
    FS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FS_PATH, names=np.array(names), local=np.stack(shapes).astype(np.float32))
    return {k: v[0] for k, v in report.items()}
