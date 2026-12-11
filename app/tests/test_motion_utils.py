"""Tests for the feature -> joint conversion. No model or GPU needed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from app.motion_utils import (CONNECTIONS, FEATURE_DIM, NUM_JOINTS,
                              features_to_joints, recover_from_ric, to_np)


def fake_features(frames=40, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(0, 0.05, size=(frames, FEATURE_DIM)).astype(np.float32)
    data[:, 3] = 0.94           # root height channel
    return data


def test_features_to_joints_shape():
    joints = features_to_joints(torch.tensor(fake_features(40)))
    assert joints.shape == (40, NUM_JOINTS, 3)
    assert np.isfinite(joints).all()


def test_root_height_comes_from_feature_channel_3():
    joints = features_to_joints(torch.tensor(fake_features(30)))
    assert np.allclose(joints[:, 0, 1], 0.94, atol=1e-5)   # Y is up


def test_batch_dimension_and_list_input():
    feats = torch.tensor(fake_features(25))[None]          # (1, frames, 263)
    assert features_to_joints(feats).shape == (25, NUM_JOINTS, 3)
    assert features_to_joints([feats]).shape == (25, NUM_JOINTS, 3)


def test_joint_input_passes_through():
    joints = np.zeros((10, NUM_JOINTS, 3), dtype=np.float32)
    assert features_to_joints(joints).shape == (10, NUM_JOINTS, 3)


def test_zero_motion_stays_in_place():
    feats = np.zeros((20, FEATURE_DIM), dtype=np.float32)
    feats[:, 3] = 0.9
    out = recover_from_ric(torch.tensor(feats)).numpy()
    assert np.allclose(out[:, 0, [0, 2]], 0.0)             # no travel


def test_to_np_strips_batch_dim():
    arr = np.zeros((1, 7, NUM_JOINTS, 3))
    assert to_np(arr).shape == (7, NUM_JOINTS, 3)


def test_connections_use_valid_joint_ids():
    ids = {j for pair in CONNECTIONS for j in pair}
    assert all(0 <= j < NUM_JOINTS for j in ids)
