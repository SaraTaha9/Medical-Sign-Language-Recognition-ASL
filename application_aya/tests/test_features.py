"""Phase 6 step 2: feature engineering (NumPy only)."""

import numpy as np
import pytest
from _synthetic import make_arrays

from asl_med.data.features import (
    DT_INDEX, FEATURE_DIM, HAND_LOCAL, INDICATORS, NORMALIZABLE, N_POSITION,
    POSE_XY, POSE_Z, VELOCITY, FeatureStats, RunningStats, build_features,
    compute_feature_stats, effective_pose_mask, label_to_idx,
)


def test_layout_is_consistent():
    assert FEATURE_DIM == 383
    assert (HAND_LOCAL.stop, POSE_XY.start, POSE_Z.stop) == (126, 130, N_POSITION)
    assert VELOCITY.stop == INDICATORS.start and INDICATORS.stop == DT_INDEX
    feats, valid = build_features(make_arrays(T=7))
    assert feats.shape == valid.shape == (7, FEATURE_DIM)
    assert feats.dtype == np.float32 and valid.dtype == bool


def test_label_mapping_is_sorted_and_deterministic():
    m = label_to_idx(["SICK", "BLOOD", "PAIN"])
    assert m == {"BLOOD": 0, "PAIN": 1, "SICK": 2}


def test_shoulder_correction_invalidates_whole_pose_frame():
    pm = np.ones((6, 17), bool)
    pm[3, 11] = False                      # left shoulder lost at frame 3
    eff = effective_pose_mask(pm)
    assert not eff[3].any()                # nothing from this frame is usable
    assert eff[[0, 1, 2, 4, 5]].all()      # other frames untouched
    # Raw mask would still have claimed 16 valid points at frame 3.
    assert pm[3].sum() == 16


def test_masked_values_never_leak_into_features():
    pm = np.ones((6, 17), bool)
    pm[3, 11] = False
    track = np.ones((6, 2), bool)
    track[2, 1] = False
    arr = make_arrays(T=6, pose_mask=pm, track=track)
    arr["normalized_pose_xy"][3] = 99.0     # garbage under a False mask
    arr["stabilized_hand_local"][2, 1] = 99.0
    feats, valid = build_features(arr)
    assert not valid[3, POSE_XY].any() and not feats[3, POSE_XY].any()
    assert not valid[3, POSE_Z].any() and not feats[3, POSE_Z].any()
    hand1 = slice(63, 126)
    assert not valid[2, hand1].any() and not feats[2, hand1].any()
    assert (feats[~valid] == 0).all()       # every unobserved entry is exactly 0


def test_velocity_uses_real_timestamps_and_valid_pairs_only():
    T = 5
    track = np.ones((T, 2), bool)
    track[2, 0] = False                      # hand 0 lost at frame 2
    ts = [0, 33, 100, 133, 166]              # non-uniform spacing
    arr = make_arrays(T=T, track=track, ts=ts)
    arr["stabilized_hand_local"][:, 0, 0, 0] = [0, 1, 2, 3, 4]
    arr["stabilized_hand_local"][:, 1, 0, 0] = [0, 10, 20, 30, 40]
    arr["stabilized_hand_local"][~track] = 0
    feats, valid = build_features(arr)
    v0, v1 = N_POSITION + 0, N_POSITION + 63
    assert valid[1, v0] and feats[1, v0] == pytest.approx((1 - 0) / 0.033)
    assert not valid[2, v0] and feats[2, v0] == 0          # lost at t
    assert not valid[3, v0] and feats[3, v0] == 0          # lost at t-1
    assert valid[4, v0] and feats[4, v0] == pytest.approx((4 - 3) / 0.033)
    assert feats[2, v1] == pytest.approx((20 - 10) / 0.067)  # dt differs
    assert not valid[0, VELOCITY].any()                      # no velocity at t=0


def test_dt_channel_comes_from_timestamps():
    feats, _ = build_features(make_arrays(T=4, ts=[0, 40, 90, 130]))
    assert feats[:, DT_INDEX] == pytest.approx([0, 0.04, 0.05, 0.04])


def test_indicator_channels_match_masks():
    track = np.array([[1, 0], [1, 1], [0, 0]], bool)
    feats, valid = build_features(make_arrays(T=3, track=track))
    assert (feats[:, INDICATORS][:, :2] == track).all()
    assert valid[:, INDICATORS].all()


def test_running_stats_use_valid_entries_only():
    rs = RunningStats()
    f = np.zeros((3, FEATURE_DIM), np.float32)
    v = np.zeros((3, FEATURE_DIM), bool)
    f[:, 0] = [1, 2, 1000]
    v[:, 0] = [True, True, False]            # the 1000 is NOT observed
    rs.update(f, v)
    st = rs.finalize(min_std=1e-6)
    assert st.mean[0] == pytest.approx(1.5) and st.std[0] == pytest.approx(0.5)
    out = st.apply(f, v)
    assert out[:, 0] == pytest.approx([-1, 1, 0])   # invalid stays exactly 0
    assert st.mean[INDICATORS.start] == 0 and st.std[INDICATORS.start] == 1


def test_stats_clip_and_json_roundtrip(tmp_path):
    rs = RunningStats()
    f = np.zeros((50, FEATURE_DIM), np.float32)
    v = np.ones((50, FEATURE_DIM), bool)
    f[-1, 0] = 100                           # outlier: raw z-score is ~7
    rs.update(f, v)
    st = rs.finalize(clip=3.0)
    assert np.abs(st.apply(f, v)[:, 0]).max() == 3.0
    path = tmp_path / "stats.json"
    st.to_json(path)
    back = FeatureStats.from_json(path)
    assert np.allclose(back.mean, st.mean) and np.allclose(back.std, st.std)
    assert back.clip == 3.0 and NORMALIZABLE.sum() == 2 * N_POSITION + 1


def test_stats_refuse_non_train_records():
    with pytest.raises(ValueError, match="train only"):
        compute_feature_stats([{"split": "validation", "npz_path": "x"}])
