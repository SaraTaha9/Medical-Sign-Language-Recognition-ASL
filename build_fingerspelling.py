#!/usr/bin/env python3
"""Build the fingerspelling library from alphabet photos (one sub-folder per letter).

    python build_fingerspelling.py data/fingerspelling_images

Example source: Kaggle "ASL Alphabet" (grassknoted) -> asl_alphabet_train/A ... Z.
Copy just the 26 letter folders (a few dozen images each is enough).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from asl_med import fingerspelling as fs

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    rep = fs.build_from_folder(sys.argv[1])
    print("hands detected per letter:", rep)
    missing = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if rep.get(c, 0) == 0]
    print("saved", fs.FS_PATH, "| letters missing:", missing or "none")
