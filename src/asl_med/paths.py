"""Central portable path configuration for ASL Medical Translator.

Resolves project, dataset, and output paths using environment variables
(``ASL_PROJECT_ROOT``, ``ASL_DATASET_ROOT``, ``ASL_OUTPUT_ROOT``) with
project-relative fallbacks that work on both Windows and Linux/Docker.

Importing this module never requires data or output directories to exist.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ENV_PROJECT_ROOT = "ASL_PROJECT_ROOT"
ENV_DATASET_ROOT = "ASL_DATASET_ROOT"
ENV_OUTPUT_ROOT = "ASL_OUTPUT_ROOT"


def _default_project_root() -> Path:
    """Resolve the repository root from ``src/asl_med/paths.py``."""
    return Path(__file__).resolve().parents[2]


def _read_env_path(env: Mapping[str, str], var_name: str) -> Path | None:
    raw = env.get(var_name, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved ``pathlib.Path`` locations for code, dataset, and outputs."""

    PROJECT_ROOT: Path
    DATASET_ROOT: Path
    OUTPUT_ROOT: Path

    @property
    def LANDMARKS_FULL_DIR(self) -> Path:
        return self.OUTPUT_ROOT / "landmarks_full"

    @property
    def LANDMARKS_STABILIZED_DIR(self) -> Path:
        return self.LANDMARKS_FULL_DIR / "stabilized"

    @property
    def LANDMARKS_MANIFEST(self) -> Path:
        return self.LANDMARKS_FULL_DIR / "processing_manifest.csv"

    @property
    def LANDMARKS_SUMMARY(self) -> Path:
        return self.LANDMARKS_FULL_DIR / "processing_summary.json"

    @property
    def MEDIAPIPE_POSE_MODEL(self) -> Path:
        return self.DATASET_ROOT / "assets" / "pose_landmarker_lite.task"

    @property
    def SPLIT_MANIFEST(self) -> Path:
        return self.DATASET_ROOT / "annotations" / "split_manifest.csv"

    @property
    def VIDEO_BASELINE_DIR(self) -> Path:
        return self.OUTPUT_ROOT / "experiments" / "video_baseline"

    def as_dict(self) -> dict[str, str]:
        """Return all key paths as string values."""
        return {
            "PROJECT_ROOT": str(self.PROJECT_ROOT),
            "DATASET_ROOT": str(self.DATASET_ROOT),
            "OUTPUT_ROOT": str(self.OUTPUT_ROOT),
            "LANDMARKS_STABILIZED_DIR": str(self.LANDMARKS_STABILIZED_DIR),
            "LANDMARKS_MANIFEST": str(self.LANDMARKS_MANIFEST),
            "LANDMARKS_SUMMARY": str(self.LANDMARKS_SUMMARY),
            "MEDIAPIPE_POSE_MODEL": str(self.MEDIAPIPE_POSE_MODEL),
            "SPLIT_MANIFEST": str(self.SPLIT_MANIFEST),
            "VIDEO_BASELINE_DIR": str(self.VIDEO_BASELINE_DIR),
        }


def get_paths(env: Mapping[str, str] | None = None) -> ProjectPaths:
    """Resolve ``ProjectPaths`` from ``env`` (defaults to ``os.environ``)."""
    source_env = os.environ if env is None else env
    project_root = _read_env_path(source_env, ENV_PROJECT_ROOT) or _default_project_root()
    dataset_root = _read_env_path(source_env, ENV_DATASET_ROOT) or (
        project_root / "data" / "dataset_Aya_ASL"
    )
    output_root = _read_env_path(source_env, ENV_OUTPUT_ROOT) or (
        project_root / "outputs"
    )
    return ProjectPaths(
        PROJECT_ROOT=project_root,
        DATASET_ROOT=dataset_root,
        OUTPUT_ROOT=output_root,
    )


def validate_phase6_resources(
    paths: ProjectPaths | None = None,
    *,
    require_non_empty_stabilized: bool = True,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Check that all Phase 6 training prerequisites exist on disk."""
    cfg = paths or get_paths()

    stabilized_dir_exists = cfg.LANDMARKS_STABILIZED_DIR.is_dir()
    stabilized_npz_count = (
        sum(1 for p in cfg.LANDMARKS_STABILIZED_DIR.rglob("*.npz") if p.is_file())
        if stabilized_dir_exists
        else 0
    )
    stabilized_non_empty = (not require_non_empty_stabilized) or (stabilized_npz_count > 0)

    checks = {
        "stabilized_dir_exists": stabilized_dir_exists,
        "stabilized_has_npz": stabilized_non_empty,
        "landmarks_manifest_exists": cfg.LANDMARKS_MANIFEST.is_file(),
        "landmarks_summary_exists": cfg.LANDMARKS_SUMMARY.is_file(),
        "split_manifest_exists": cfg.SPLIT_MANIFEST.is_file(),
    }

    missing: list[str] = []
    if not stabilized_dir_exists:
        missing.append(f"stabilized_dir: {cfg.LANDMARKS_STABILIZED_DIR}")
    elif not stabilized_non_empty:
        missing.append(f"stabilized_npz_files (0 found): {cfg.LANDMARKS_STABILIZED_DIR}")
    if not checks["landmarks_manifest_exists"]:
        missing.append(f"landmarks_manifest: {cfg.LANDMARKS_MANIFEST}")
    if not checks["landmarks_summary_exists"]:
        missing.append(f"landmarks_summary: {cfg.LANDMARKS_SUMMARY}")
    if not checks["split_manifest_exists"]:
        missing.append(f"split_manifest: {cfg.SPLIT_MANIFEST}")

    valid = len(missing) == 0
    if raise_on_error and not valid:
        raise FileNotFoundError(
            "Missing required Phase 6 resources: " + "; ".join(missing)
        )

    return {
        "valid": valid,
        "missing": missing,
        "checks": checks,
        "stabilized_npz_count": stabilized_npz_count,
        "paths": cfg.as_dict(),
    }


_DEFAULT_PATHS = get_paths()

PROJECT_ROOT: Path = _DEFAULT_PATHS.PROJECT_ROOT
DATASET_ROOT: Path = _DEFAULT_PATHS.DATASET_ROOT
OUTPUT_ROOT: Path = _DEFAULT_PATHS.OUTPUT_ROOT
LANDMARKS_STABILIZED_DIR: Path = _DEFAULT_PATHS.LANDMARKS_STABILIZED_DIR
LANDMARKS_MANIFEST: Path = _DEFAULT_PATHS.LANDMARKS_MANIFEST
LANDMARKS_SUMMARY: Path = _DEFAULT_PATHS.LANDMARKS_SUMMARY
MEDIAPIPE_POSE_MODEL: Path = _DEFAULT_PATHS.MEDIAPIPE_POSE_MODEL
SPLIT_MANIFEST: Path = _DEFAULT_PATHS.SPLIT_MANIFEST
VIDEO_BASELINE_DIR: Path = _DEFAULT_PATHS.VIDEO_BASELINE_DIR
