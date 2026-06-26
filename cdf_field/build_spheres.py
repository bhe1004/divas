"""Build a per-link sphere model for the FR3 from our MuJoCo collision meshes.

For each arm link we read its collision-mesh vertices (in the link frame), then
cover them with spheres placed along the link's principal axis: project vertices
onto the PCA axis, bin, and put one sphere per bin at the bin centroid with radius
= max vertex distance in the bin (so the link surface is enclosed -> conservative).
Saves (centers_local, radii, link_idx) to ``fr3_spheres.npz`` for the torch SDF.

    python -m cdf_field.build_spheres
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cdf_field.robot import FRAME_NAMES

CUR = Path(__file__).resolve().parent
SPHERE_PATH = CUR / "fr3_spheres.npz"


def _quat_to_R(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _link_vertices(m) -> dict[int, np.ndarray]:
    """Collision-mesh vertices per FK-frame index, expressed in the link frame."""
    import mujoco
    name_to_frame = {f"fr3_{n}": i for i, n in enumerate(FRAME_NAMES)}
    out: dict[int, list] = {}
    for g in range(m.ngeom):
        if m.geom_group[g] != 3 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if bname not in name_to_frame:
            continue
        did = m.geom_dataid[g]
        adr, n = m.mesh_vertadr[did], m.mesh_vertnum[did]
        verts = m.mesh_vert[adr:adr + n].reshape(-1, 3)
        # mesh -> body(link) frame
        verts = verts @ _quat_to_R(m.geom_quat[g]).T + m.geom_pos[g]
        out.setdefault(name_to_frame[bname], []).append(verts)
    return {k: np.concatenate(v, 0) for k, v in out.items()}


def _cover_with_spheres(verts: np.ndarray, seg_len: float, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Spheres along the PCA principal axis covering ``verts``."""
    center = verts.mean(0)
    u, s, vt = np.linalg.svd(verts - center, full_matrices=False)
    axis = vt[0]                                   # principal direction
    proj = (verts - center) @ axis                 # (V,)
    span = proj.max() - proj.min()
    k = max(1, int(round(span / seg_len)))
    edges = np.linspace(proj.min(), proj.max(), k + 1)
    centers, radii = [], []
    for j in range(k):
        lo, hi = edges[j], edges[j + 1]
        mask = (proj >= lo) & (proj <= hi) if j == k - 1 else (proj >= lo) & (proj < hi)
        if mask.sum() == 0:
            continue
        c = verts[mask].mean(0)
        r = np.linalg.norm(verts[mask] - c, axis=1).max() + margin
        centers.append(c)
        radii.append(r)
    return np.array(centers), np.array(radii)


def build(seg_len: float = 0.10, margin: float = 0.005, save: bool = True):
    import mujoco
    from config_loader import load_configs
    cfg = load_configs(None)
    m = mujoco.MjModel.from_xml_path(str(cfg.environment.robot.xml_path))

    verts_by_link = _link_vertices(m)
    centers, radii, link_idx = [], [], []
    for frame in sorted(verts_by_link):
        c, r = _cover_with_spheres(verts_by_link[frame], seg_len, margin)
        centers.append(c)
        radii.append(r)
        link_idx += [frame] * len(c)
    centers = np.concatenate(centers, 0)
    radii = np.concatenate(radii, 0)
    link_idx = np.array(link_idx, dtype=np.int64)

    # coverage check: every vertex must be inside some sphere (SDF <= 0)
    worst = -np.inf
    for frame, vs in verts_by_link.items():
        sel = link_idx == frame
        d = np.linalg.norm(vs[:, None, :] - centers[None, sel, :], axis=-1) - radii[None, sel]
        worst = max(worst, d.min(axis=1).max())
    print(f"built {len(radii)} spheres over {len(verts_by_link)} links; "
          f"radius[min/mean/max]={radii.min():.3f}/{radii.mean():.3f}/{radii.max():.3f}; "
          f"worst surface SDF={worst:+.4f} (<=0 => enclosed)")
    if save:
        np.savez(SPHERE_PATH, centers_local=centers, radii=radii, link_idx=link_idx)
        print(f"saved -> {SPHERE_PATH}")
    return centers, radii, link_idx


def load():
    data = np.load(SPHERE_PATH)
    return data["centers_local"], data["radii"], data["link_idx"]


if __name__ == "__main__":
    build()
