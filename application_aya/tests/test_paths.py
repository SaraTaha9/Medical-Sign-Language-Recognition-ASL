#!/usr/bin/env python3
"""Unit tests for central portable path configuration (src/asl_med/paths.py)."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path, PureWindowsPath
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asl_med import paths as paths_mod  # noqa: E402


class PathsModuleTests(unittest.TestCase):
    def test_default_paths_without_env_vars(self) -> None:
        resolved = paths_mod.get_paths(env={})
        self.assertIsInstance(resolved.PROJECT_ROOT, Path)
        self.assertEqual(resolved.PROJECT_ROOT, REPO_ROOT)
        self.assertEqual(resolved.DATASET_ROOT, REPO_ROOT / "data" / "dataset_Aya_ASL")
        self.assertEqual(resolved.OUTPUT_ROOT, REPO_ROOT / "outputs")

    def test_module_level_constants_are_path_instances(self) -> None:
        for attr in (
            "PROJECT_ROOT",
            "DATASET_ROOT",
            "OUTPUT_ROOT",
            "LANDMARKS_STABILIZED_DIR",
            "LANDMARKS_MANIFEST",
            "LANDMARKS_SUMMARY",
            "MEDIAPIPE_POSE_MODEL",
            "SPLIT_MANIFEST",
            "VIDEO_BASELINE_DIR",
        ):
            val = getattr(paths_mod, attr)
            self.assertIsInstance(val, Path, msg=f"{attr} must be a pathlib.Path")

    def test_env_var_priority_and_empty_fallback(self) -> None:
        env_project_only = {"ASL_PROJECT_ROOT": str(Path("/custom_proj"))}
        p1 = paths_mod.get_paths(env=env_project_only)
        self.assertEqual(p1.PROJECT_ROOT.as_posix(), "/custom_proj")
        self.assertEqual(p1.DATASET_ROOT.as_posix(), "/custom_proj/data/dataset_Aya_ASL")
        self.assertEqual(p1.OUTPUT_ROOT.as_posix(), "/custom_proj/outputs")

        env_all = {
            "ASL_PROJECT_ROOT": "/custom_proj",
            "ASL_DATASET_ROOT": "/ext_data/asl",
            "ASL_OUTPUT_ROOT": "/ext_out",
        }
        p2 = paths_mod.get_paths(env=env_all)
        self.assertEqual(p2.PROJECT_ROOT.as_posix(), "/custom_proj")
        self.assertEqual(p2.DATASET_ROOT.as_posix(), "/ext_data/asl")
        self.assertEqual(p2.OUTPUT_ROOT.as_posix(), "/ext_out")

        # Whitespace-only env vars should fall back to defaults
        p3 = paths_mod.get_paths(env={"ASL_PROJECT_ROOT": "   ", "ASL_OUTPUT_ROOT": ""})
        self.assertEqual(p3.PROJECT_ROOT, REPO_ROOT)
        self.assertEqual(p3.OUTPUT_ROOT, REPO_ROOT / "outputs")

    def test_windows_and_linux_path_construction(self) -> None:
        linux_paths = paths_mod.get_paths(
            env={
                "ASL_PROJECT_ROOT": "/app",
                "ASL_DATASET_ROOT": "/app/data/dataset_Aya_ASL",
                "ASL_OUTPUT_ROOT": "/app/outputs",
            }
        )
        self.assertEqual(
            linux_paths.LANDMARKS_STABILIZED_DIR.as_posix(),
            "/app/outputs/landmarks_full/stabilized",
        )
        self.assertEqual(
            linux_paths.LANDMARKS_MANIFEST.as_posix(),
            "/app/outputs/landmarks_full/processing_manifest.csv",
        )
        self.assertEqual(
            linux_paths.LANDMARKS_SUMMARY.as_posix(),
            "/app/outputs/landmarks_full/processing_summary.json",
        )
        self.assertEqual(
            linux_paths.MEDIAPIPE_POSE_MODEL.as_posix(),
            "/app/data/dataset_Aya_ASL/assets/pose_landmarker_lite.task",
        )
        self.assertEqual(
            linux_paths.VIDEO_BASELINE_DIR.as_posix(),
            "/app/outputs/experiments/video_baseline",
        )
        self.assertEqual(
            linux_paths.SPLIT_MANIFEST.as_posix(),
            "/app/data/dataset_Aya_ASL/annotations/split_manifest.csv",
        )

        win_paths = paths_mod.get_paths(
            env={
                "ASL_PROJECT_ROOT": r"C:\work\asl",
                "ASL_DATASET_ROOT": r"D:\data\dataset_Aya_ASL",
                "ASL_OUTPUT_ROOT": r"D:\outputs",
            }
        )
        if os.name == "nt":
            self.assertEqual(
                win_paths.LANDMARKS_STABILIZED_DIR.as_posix(),
                "D:/outputs/landmarks_full/stabilized",
            )
            self.assertEqual(
                win_paths.MEDIAPIPE_POSE_MODEL.as_posix(),
                "D:/data/dataset_Aya_ASL/assets/pose_landmarker_lite.task",
            )
        else:
            # On POSIX, Path treats '\' as a literal character; verify PureWindowsPath
            # separately as well as path construction under POSIX.
            self.assertEqual(
                str(win_paths.LANDMARKS_STABILIZED_DIR),
                r"D:\outputs/landmarks_full/stabilized",
            )
            self.assertEqual(
                (PureWindowsPath(r"D:\outputs") / "landmarks_full" / "stabilized").as_posix(),
                "D:/outputs/landmarks_full/stabilized",
            )
            self.assertEqual(
                (
                    PureWindowsPath(r"D:\data\dataset_Aya_ASL")
                    / "assets"
                    / "pose_landmarker_lite.task"
                ).as_posix(),
                "D:/data/dataset_Aya_ASL/assets/pose_landmarker_lite.task",
            )

    def test_import_succeeds_when_directories_do_not_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nonexistent = Path(tmp) / "does_not_exist"
            with mock.patch.dict(
                os.environ,
                {
                    "ASL_PROJECT_ROOT": str(nonexistent),
                    "ASL_DATASET_ROOT": str(nonexistent / "ds"),
                    "ASL_OUTPUT_ROOT": str(nonexistent / "out"),
                },
                clear=False,
            ):
                reloaded = importlib.reload(paths_mod)
                self.assertEqual(reloaded.PROJECT_ROOT, nonexistent)
                self.assertFalse(reloaded.LANDMARKS_STABILIZED_DIR.exists())

        # Restore module constants to clean environment
        importlib.reload(paths_mod)

    def test_validate_phase6_resources_detects_missing_and_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = paths_mod.get_paths(env={"ASL_PROJECT_ROOT": str(root)})

            # All missing
            res_missing = paths_mod.validate_phase6_resources(cfg)
            self.assertFalse(res_missing["valid"])
            self.assertEqual(len(res_missing["missing"]), 4)
            with self.assertRaises(FileNotFoundError):
                paths_mod.validate_phase6_resources(cfg, raise_on_error=True)

            # Create empty stabilized dir + manifests -> fails non-empty NPZ check
            cfg.LANDMARKS_STABILIZED_DIR.mkdir(parents=True, exist_ok=True)
            cfg.LANDMARKS_MANIFEST.write_text("asset_id\n", encoding="utf-8")
            cfg.LANDMARKS_SUMMARY.write_text("{}\n", encoding="utf-8")
            cfg.SPLIT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            cfg.SPLIT_MANIFEST.write_text("sample_id\n", encoding="utf-8")

            res_empty = paths_mod.validate_phase6_resources(cfg, require_non_empty_stabilized=True)
            self.assertFalse(res_empty["valid"])
            self.assertEqual(res_empty["stabilized_npz_count"], 0)

            res_allow_empty = paths_mod.validate_phase6_resources(
                cfg, require_non_empty_stabilized=False
            )
            self.assertTrue(res_allow_empty["valid"])

            # Add one NPZ -> valid=True
            (cfg.LANDMARKS_STABILIZED_DIR / "train").mkdir(parents=True, exist_ok=True)
            (cfg.LANDMARKS_STABILIZED_DIR / "train" / "AYA000001.npz").write_bytes(b"stub")
            res_ok = paths_mod.validate_phase6_resources(cfg)
            self.assertTrue(res_ok["valid"])
            self.assertEqual(res_ok["missing"], [])
            self.assertEqual(res_ok["stabilized_npz_count"], 1)

    def test_staged_workspace_phase6_resources_valid(self) -> None:
        cfg = paths_mod.get_paths(env={"ASL_PROJECT_ROOT": str(REPO_ROOT)})
        res = paths_mod.validate_phase6_resources(cfg)
        self.assertTrue(res["valid"], msg=res)
        self.assertEqual(res["stabilized_npz_count"], 549)


if __name__ == "__main__":
    unittest.main()
