"""Convert FloodDiffusion output to joint positions.

FloodDiffusion returns HumanML3D motion features, shape (frames, 263).
`features_to_joints` turns them into joint positions, shape (frames, 22, 3),
with Y as the up axis (HumanML3D convention).

The recovery functions follow the standard HumanML3D `recover_from_ric`
procedure: integrate the root rotation and translation over time, then rotate
the root-local joint positions into the world frame.
"""
import numpy as np
import torch

# Standard HumanML3D 22-joint kinematic chains (used by the renderers).
CHAINS = [
    [0, 2, 5, 8, 11],        # right leg
    [0, 1, 4, 7, 10],        # left leg
    [0, 3, 6, 9, 12, 15],    # spine and head
    [9, 14, 17, 19, 21],     # right arm
    [9, 13, 16, 18, 20],     # left arm
]
CONNECTIONS = [(c[i], c[i + 1]) for c in CHAINS for i in range(len(c) - 1)]

FEATURE_DIM = 263   # HumanML3D feature size
NUM_JOINTS = 22
FPS = 20            # HumanML3D motion frame rate


def qinv(q):
    """Inverse (conjugate) of unit quaternions, shape (..., 4), w first."""
    return q * torch.tensor([1, -1, -1, -1], dtype=q.dtype, device=q.device)


def qrot(q, v):
    """Rotate vectors v (..., 3) by quaternions q (..., 4)."""
    qvec = q[..., 1:]
    uv = torch.cross(qvec, v, dim=-1)
    uuv = torch.cross(qvec, uv, dim=-1)
    return v + 2 * (q[..., :1] * uv + uuv)


def recover_root_rot_pos(data):
    """Recover root rotation (quaternion) and root position from features."""
    rot_vel = data[..., 0]
    ang = torch.zeros_like(rot_vel)
    ang[..., 1:] = rot_vel[..., :-1]
    ang = torch.cumsum(ang, dim=-1)

    quat = torch.zeros(data.shape[:-1] + (4,), dtype=data.dtype, device=data.device)
    quat[..., 0] = torch.cos(ang)
    quat[..., 2] = torch.sin(ang)

    pos = torch.zeros(data.shape[:-1] + (3,), dtype=data.dtype, device=data.device)
    pos[..., 1:, [0, 2]] = data[..., :-1, 1:3]
    pos = qrot(qinv(quat), pos)
    pos = torch.cumsum(pos, dim=-2)
    pos[..., 1] = data[..., 3]            # root height
    return quat, pos


def recover_from_ric(data, n_joints=NUM_JOINTS):
    """HumanML3D features (frames, 263) -> joint positions (frames, 22, 3)."""
    quat, root_pos = recover_root_rot_pos(data)
    pos = data[..., 4:(n_joints - 1) * 3 + 4]
    pos = pos.reshape(pos.shape[:-1] + (-1, 3))
    pos = qrot(qinv(quat[..., None, :]).expand(pos.shape[:-1] + (4,)), pos)
    pos[..., 0] += root_pos[..., 0:1]
    pos[..., 2] += root_pos[..., 2:3]
    return torch.cat([root_pos.unsqueeze(-2), pos], dim=-2)


def to_np(joints):
    """Tensor or array (optionally with a batch dim) -> float32 (frames, 22, 3)."""
    if hasattr(joints, "detach"):
        joints = joints.detach().cpu().numpy()
    joints = np.asarray(joints, dtype=np.float32)
    return joints[0] if joints.ndim == 4 else joints


def features_to_joints(motion):
    """Model output -> numpy joints (frames, 22, 3).

    Accepts a tensor, array, or list/tuple whose first item is the motion.
    If the last dimension is 263 the HumanML3D recovery is applied; otherwise
    the output is assumed to already be joint positions.
    """
    if isinstance(motion, (list, tuple)):
        motion = motion[0]
    if not torch.is_tensor(motion):
        motion = torch.tensor(np.asarray(motion))
    motion = motion.detach().float().cpu()
    # Remove a batch dimension only when the input is batched:
    #   (batch, frames, joints, xyz) -> (frames, joints, xyz)
    #   (batch, frames, 263)        -> (frames, 263)
    # A 3-D joint array (frames, joints, xyz) is already unbatched and
    # must retain its frame dimension.
    if motion.ndim == 4:
        motion = motion[0]
    elif motion.ndim == 3 and motion.shape[-1] == FEATURE_DIM:
        motion = motion[0]

    if motion.shape[-1] == FEATURE_DIM:
        return recover_from_ric(motion, NUM_JOINTS).numpy()
    return motion.numpy()


def generate_joints(model, prompt, seconds=4.0):
    """Run FloodDiffusion on a text prompt and return joints (frames, 22, 3).

    `length` is in model units; about 5 units per second gave roughly 20 fps
    output in our tests (4 s -> 77 frames).
    """
    length = max(10, int(seconds * 5))
    with torch.no_grad():
        motion = model(prompt, length=length)
    return features_to_joints(motion)
