"""Differentiable (torch) FR3 kinematics + sphere-model surface SDF.

Constants are read out of OUR MuJoCo FR3 model (body_pos/body_quat, all arm joints
revolute about local z), so the torch forward kinematics matches our simulation
exactly (verified against mujoco xpos in tests). The robot surface is approximated
by per-link spheres, giving a fast, differentiable workspace SDF

    f_s(p, q) = min_s ( ||p − c_s(q)|| − r_s ),

where c_s(q) = R_link(q) · c_local + t_link(q). Spheres over-approximate the links,
so f_s is conservative — a property we want for sim-to-real safety margins.
"""
from __future__ import annotations

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Kinematic constants extracted from our MuJoCo FR3 (parent-relative fixed
# transforms; every arm joint rotates about local +z). Frames: link1..link7, hand.
# --------------------------------------------------------------------------- #
_SQ = 0.7071067812
_FIXED_POS = np.array([
    [0.0, 0.0, 0.0],       # link0 (static base, identity)
    [0.0, 0.0, 0.333],     # link1
    [0.0, 0.0, 0.0],       # link2
    [0.0, -0.316, 0.0],    # link3
    [0.0825, 0.0, 0.0],    # link4
    [-0.0825, 0.384, 0.0], # link5
    [0.0, 0.0, 0.0],       # link6
    [0.088, 0.0, 0.0],     # link7
    [0.0, 0.0, 0.107],     # hand (no joint)
], dtype=np.float64)
_FIXED_QUAT = np.array([   # (w, x, y, z)
    [1.0, 0.0, 0.0, 0.0],          # link0
    [1.0, 0.0, 0.0, 0.0],          # link1
    [_SQ, -_SQ, 0.0, 0.0],         # link2
    [_SQ, _SQ, 0.0, 0.0],          # link3
    [_SQ, _SQ, 0.0, 0.0],          # link4
    [_SQ, -_SQ, 0.0, 0.0],         # link5
    [_SQ, _SQ, 0.0, 0.0],          # link6
    [_SQ, _SQ, 0.0, 0.0],          # link7
    [0.9238795392, 0.0, 0.0, -0.3826834162],  # hand
], dtype=np.float64)
_HAS_JOINT = [False] + [True] * 7 + [False]  # link0 static; link1..link7 revolute; hand fixed
FRAME_NAMES = ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"]
N_FRAMES = len(FRAME_NAMES)

# Joint limits from our MuJoCo FR3 model (rad).
Q_MIN = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508])
Q_MAX = np.array([2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508])


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """(w,x,y,z) -> (3,3) rotation matrix (constant quats, no batch)."""
    w, x, y, z = quat
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]),
    ])


class FR3Kinematics:
    """Batched differentiable forward kinematics for the 7-DoF FR3 arm."""

    def __init__(self, device: str = "cpu", dtype: torch.dtype = torch.float64):
        self.device = device
        self.dtype = dtype
        self.fixed_pos = torch.tensor(_FIXED_POS, device=device, dtype=dtype)      # (9,3)
        self.fixed_rot = torch.stack([
            _quat_to_matrix(torch.tensor(q, device=device, dtype=dtype)) for q in _FIXED_QUAT
        ])  # (9,3,3)

    def _rot_z(self, q: torch.Tensor) -> torch.Tensor:
        """Batched rotation about local z by q. q:(...,) -> (...,3,3)."""
        c, s = torch.cos(q), torch.sin(q)
        zero, one = torch.zeros_like(q), torch.ones_like(q)
        rows = torch.stack([
            torch.stack([c, -s, zero], dim=-1),
            torch.stack([s, c, zero], dim=-1),
            torch.stack([zero, zero, one], dim=-1),
        ], dim=-2)
        return rows

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q:(...,7) -> (R, t) world frames for the 9 sphere-bearing links.

        R:(...,9,3,3), t:(...,9,3) for [link0, link1..link7, hand].
        """
        q = q.to(self.device, self.dtype)
        batch = q.shape[:-1]
        R = torch.eye(3, device=self.device, dtype=self.dtype).expand(*batch, 3, 3)
        t = torch.zeros(*batch, 3, device=self.device, dtype=self.dtype)
        ji = 0  # index into the 7 joints
        Rs, ts = [], []
        for i in range(N_FRAMES):
            # MuJoCo: t_new = R_parent · pos_i + t_parent, then rotate by the fixed
            # quat, then the joint. Translation must use the PARENT rotation (old R).
            t = t + torch.einsum("...ij,j->...i", R, self.fixed_pos[i])
            R = R @ self.fixed_rot[i]
            if _HAS_JOINT[i]:
                R = R @ self._rot_z(q[..., ji])
                ji += 1
            Rs.append(R)
            ts.append(t)
        return torch.stack(Rs, dim=-3), torch.stack(ts, dim=-2)


# --------------------------------------------------------------------------- #
# Sphere model + SDF
# --------------------------------------------------------------------------- #
class SphereModel:
    """Per-link collision spheres -> differentiable workspace SDF f_s(p, q)."""

    def __init__(self, centers_local: torch.Tensor, radii: torch.Tensor, link_idx: torch.Tensor,
                 kinematics: FR3Kinematics):
        # centers_local:(S,3) in each sphere's link frame; radii:(S,); link_idx:(S,) in [0,8)
        self.c_local = centers_local.to(kinematics.device, kinematics.dtype)
        self.radii = radii.to(kinematics.device, kinematics.dtype)
        self.link_idx = link_idx.to(kinematics.device)
        self.kin = kinematics

    def sphere_centers(self, q: torch.Tensor) -> torch.Tensor:
        """World-frame sphere centers c_s(q). q:(...,7) -> (...,S,3)."""
        R, t = self.kin.forward(q)                       # (...,8,3,3), (...,8,3)
        R_s = R[..., self.link_idx, :, :]                # (...,S,3,3)
        t_s = t[..., self.link_idx, :]                   # (...,S,3)
        return torch.einsum("...sij,sj->...si", R_s, self.c_local) + t_s

    def sdf(self, points: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """f_s(p,q) = min_s(||p − c_s(q)|| − r_s). points:(N,3), q:(...,7) -> (...,N)."""
        c = self.sphere_centers(q)                       # (...,S,3)
        # distances from each point to each sphere surface
        diff = points[..., :, None, :] - c[..., None, :, :]   # (...,N,S,3)
        dist = torch.linalg.norm(diff, dim=-1) - self.radii   # (...,N,S)
        return dist.min(dim=-1).values                        # (...,N)

    def sdf_paired(self, points: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Row-paired SDF: f_s(point_i, q_i). points:(M,3), q:(M,7) -> (M,)."""
        c = self.sphere_centers(q)                            # (M,S,3)
        dist = torch.linalg.norm(points[:, None, :] - c, dim=-1) - self.radii  # (M,S)
        return dist.min(dim=-1).values                        # (M,)


def fr3_sphere_sdf(device: str = "cpu", dtype: torch.dtype = torch.float64) -> SphereModel:
    """Build the FR3 sphere-model SDF from the saved sphere set."""
    from cdf_field.build_spheres import load
    centers, radii, link_idx = load()
    kin = FR3Kinematics(device=device, dtype=dtype)
    return SphereModel(
        torch.tensor(centers, dtype=dtype),
        torch.tensor(radii, dtype=dtype),
        torch.tensor(link_idx, dtype=torch.long),
        kin,
    )
