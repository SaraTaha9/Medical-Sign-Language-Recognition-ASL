"""Sign -> text: run the trained landmark classifier on a video or an NPZ.

Video path reuses the partner's validated extraction -> normalisation ->
stabilisation code (repo-root scripts), so inference sees exactly the same
preprocessing as training.  Run from the project root (``/app`` in Docker).

Known limits (stated on purpose):
* trained for isolated signs of 10 glosses (see ``features.CORE_CLASSES``);
* multi-sign clips are split with a simple "hands at rest" heuristic;
* predictions below ``min_confidence`` are returned as ``UNCERTAIN``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asl_med import features as F
from asl_med.paths import MEDIAPIPE_POSE_MODEL, PROJECT_ROOT, VIDEO_BASELINE_DIR, OUTPUT_ROOT

DEFAULT_CKPT = OUTPUT_ROOT / "experiments" / "landmark_tcn" / "best_model.pt"


@dataclass
class Prediction:
    label: str
    confidence: float
    top3: list[tuple[str, float]]
    start_frame: int = 0
    end_frame: int = 0

    @property
    def certain(self) -> bool:
        return self.label != "UNCERTAIN"


@dataclass
class SignResult:
    predictions: list[Prediction] = field(default_factory=list)
    hand_detection_ratio: float = 0.0

    @property
    def glosses(self) -> list[str]:
        return [p.label for p in self.predictions if p.certain]


def load_model(ckpt_path: str | Path = DEFAULT_CKPT):
    import torch
    from asl_med.models import build_model

    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(ck["model"], ck["in_dim"], len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.temperature = load_temperature(ckpt_path)  # 1.0 = uncalibrated
    return model, ck["classes"], ck["frames"]


def load_temperature(ckpt_path: str | Path) -> float:
    """Temperature fitted by calibrate_model.py (next to the checkpoint), else 1.0."""
    f = Path(ckpt_path).with_name("temperature.json")
    if f.exists():
        try:
            return float(json.loads(f.read_text())["temperature"])
        except (ValueError, KeyError):
            pass
    return 1.0


def _classify(model, classes, t, frames: np.ndarray, min_conf: float, span=(0, 0)) -> Prediction:
    import torch

    x = F.add_velocity(F.resample(frames, t)).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(x)[None]) / float(getattr(model, "temperature", 1.0))
        p = torch.softmax(logits, dim=1)[0].numpy()
    order = np.argsort(-p)
    top3 = [(classes[i], float(p[i])) for i in order[:3]]
    label = classes[order[0]] if p[order[0]] >= min_conf else "UNCERTAIN"
    return Prediction(label, float(p[order[0]]), top3, span[0], span[1])


def segment_by_rest(frames: np.ndarray, min_rest: int = 10, min_len: int = 12) -> list[tuple[int, int]]:
    """Split a clip where *no* hand is tracked for >= ``min_rest`` consecutive frames."""
    present = (frames[:, F.HAND_DIM - 1] > 0) | (frames[:, 2 * F.HAND_DIM - 1] > 0)
    segs, start, gap = [], None, 0
    for i, ok in enumerate(present):
        if ok:
            if start is None:
                start = i
            gap = 0
            end = i
        elif start is not None:
            gap += 1
            if gap >= min_rest:
                segs.append((start, end + 1))
                start, gap = None, 0
    if start is not None:
        segs.append((start, end + 1))
    return [s for s in segs if s[1] - s[0] >= min_len]


def predict_frames(frames: np.ndarray, ckpt_path=DEFAULT_CKPT, min_conf: float = 0.5,
                   segment: bool = False, _model=None, min_rest: int = 10, min_len: int = 12) -> SignResult:
    model, classes, t = _model or load_model(ckpt_path)
    present = (frames[:, F.HAND_DIM - 1] > 0) | (frames[:, 2 * F.HAND_DIM - 1] > 0)
    res = SignResult(hand_detection_ratio=float(present.mean()) if len(frames) else 0.0)
    spans = segment_by_rest(frames, min_rest, min_len) if segment else []
    if not spans:
        spans = [(0, len(frames))]
    for a, b in spans:
        res.predictions.append(_classify(model, classes, t, frames[a:b], min_conf, (a, b)))
    return res


def predict_npz(npz_path: str | Path, **kw) -> SignResult:
    return predict_frames(F.load_frames(npz_path).frames, **kw)


def video_to_stabilized_npz(video_path: str | Path, work_dir: str | Path | None = None) -> Path:
    """MediaPipe extraction + the project's normalise/stabilise stages for one video."""
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from extract_landmarks_pilot import extract_single_video
    from normalize_landmarks_pilot import normalize_single_npz
    from stabilize_hand_tracks_pilot import stabilize_video

    work = Path(work_dir or tempfile.mkdtemp(prefix="asl_infer_"))
    raw_d, norm_d, stab_d = (work / n for n in ("raw", "normalized", "stabilized"))
    for d in (raw_d, norm_d, stab_d):
        d.mkdir(parents=True, exist_ok=True)
    item = {"asset_id": "LIVE", "canonical_label": "UNKNOWN", "training_split": "test", "sample_id": "live"}
    rec = extract_single_video(item, Path(video_path), None, MEDIAPIPE_POSE_MODEL.read_bytes(), raw_d)
    if rec["status"] != "ok":
        raise RuntimeError(f"landmark extraction failed: {rec.get('error')}")
    raw_p, norm_p = raw_d / "LIVE.npz", norm_d / "LIVE.npz"
    norm_rec, _ = normalize_single_npz(raw_p, norm_d)
    if not norm_rec.get("validation", {}).get("valid", False):
        raise RuntimeError(f"normalisation failed: {norm_rec.get('validation')}")
    stabilize_video(norm_p, raw_p, stab_d)
    return stab_d / "LIVE.npz"


def predict_video(video_path: str | Path, ckpt_path=DEFAULT_CKPT, segment: bool = False,
                  min_conf: float = 0.5) -> SignResult:
    return predict_npz(video_to_stabilized_npz(video_path), ckpt_path=ckpt_path,
                       segment=segment, min_conf=min_conf)


def to_observations(res: SignResult) -> list[dict]:
    """Plain dicts for the LLM / confidence modules (UNCERTAIN signs are kept, flagged)."""
    return [{"label": p.label, "confidence": p.confidence, "top3": [[c, s] for c, s in p.top3],
             "start_frame": p.start_frame, "end_frame": p.end_frame} for p in res.predictions]


def transcode_to_mp4(src: str | Path, fps: int = 30) -> Path:
    """Browser recordings (webm, variable frame rate, no duration) -> constant-fps H.264 mp4.

    The project's extractor derives its timestamps from the container fps, so
    this step makes a webcam clip look like the training clips to the pipeline.
    """
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found (it is installed by the project Dockerfile)")
    out = Path(tempfile.mkdtemp(prefix="asl_cam_")) / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", f"fps={fps}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def predict_recording(video_path: str | Path, ckpt_path=DEFAULT_CKPT, min_conf: float = 0.5,
                      min_rest: int = 10, min_len: int = 12, _model=None) -> SignResult:
    """Webcam/phone recording containing one OR several signs -> list of predictions."""
    mp4 = transcode_to_mp4(video_path)
    npz = video_to_stabilized_npz(mp4)
    return predict_frames(F.load_frames(npz).frames, ckpt_path=ckpt_path, min_conf=min_conf,
                          segment=True, min_rest=min_rest, min_len=min_len, _model=_model)
