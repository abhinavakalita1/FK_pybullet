"""
cspace_sdf.py

Standalone SDF pipeline for manifold_tracing.h — mirrors main.py's approach:
  1. Load points.npy
  2. Read DBSCAN params from dbscan_config.json
  3. Cluster with sklearn DBSCAN  (+ small-cluster merging)
  4. Alpha surface reconstruction per cluster (Open3D)
  5. Load reconstructed .obj meshes into PyBullet as concave collision bodies
  6. Expose sdf(joint_angles: list[float]) -> float
     which sets the arm config and queries p.getClosestPoints

This module is imported by the pybind11 bindings in bindings.cpp so that
manifold_tracing.h can call the SDF via a plain C function pointer:
    double (*sdf)(const double*)

Usage (from C++ side via pybind11):
    import cspace_sdf
    cspace_sdf.init("arm_5.urdf", "points.npy", "dbscan_config.json", alpha=1.0)
    dist = cspace_sdf.sdf([theta1, theta2, ...])
"""

import os
import json
import time

import numpy as np
import open3d as o3d
import pybullet as p
import pybullet_data
from sklearn.cluster import DBSCAN

# ── Module-level state ────────────────────────────────────────────────────────
_physics_client  = None
_arm_id          = None
_recon_body_ids  = []
_num_joints      = 0
_query_dist      = 2.0          # metres — tune to your scene scale
_initialized     = False


# ── Helpers (identical logic to main.py) ─────────────────────────────────────

def _merge_small_clusters(points: np.ndarray, labels: np.ndarray,
                           min_points_threshold: int = 100) -> np.ndarray:
    """Merge clusters smaller than threshold into the nearest large cluster."""
    unique_labels, counts = np.unique(labels, return_counts=True)
    cluster_sizes  = dict(zip(unique_labels, counts))
    small_clusters = [lbl for lbl, cnt in cluster_sizes.items()
                      if lbl != -1 and cnt < min_points_threshold]

    for small_lbl in small_clusters:
        small_mask   = labels == small_lbl
        small_points = points[small_mask]
        distances    = []

        for lbl in unique_labels:
            if lbl in (small_lbl, -1):
                continue
            mask = labels == lbl
            if not mask.any():
                continue
            centroid = points[mask].mean(axis=0)
            distances.append(
                (lbl, float(np.mean(np.linalg.norm(small_points - centroid, axis=1))))
            )

        if distances:
            closest = min(distances, key=lambda x: x[1])[0]
            labels[small_mask] = closest
            print(f"  [cspace_sdf] Merged cluster {small_lbl} "
                  f"({small_mask.sum()} pts) → cluster {closest}")

    return labels


def _cluster_points(points: np.ndarray, eps: float,
                    min_samples: int) -> np.ndarray:
    db     = DBSCAN(eps=eps, min_samples=min_samples).fit(points)
    labels = db.labels_.copy()
    labels = _merge_small_clusters(points, labels)
    return labels


def _alpha_reconstruct(cluster_pts: np.ndarray, alpha: float,
                        cluster_idx: int) -> str | None:
    """Run alpha-shape reconstruction and write an .obj file.  Returns path or None."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(cluster_pts.astype(np.float64))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30)
    )
    centre = cluster_pts.mean(axis=0)
    pcd.orient_normals_towards_camera_location(centre + np.array([0.0, 0.0, 5.0]))

    try:
        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    except Exception as exc:
        print(f"  [cspace_sdf] Cluster {cluster_idx}: alpha shape failed ({exc}) — skipping")
        return None

    if len(mesh.triangles) == 0:
        print(f"  [cspace_sdf] Cluster {cluster_idx}: 0 triangles — skipping")
        return None

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    obj_path = f"recon_cluster_{cluster_idx}.obj"
    o3d.io.write_triangle_mesh(obj_path, mesh)
    print(f"  [cspace_sdf] Cluster {cluster_idx}: "
          f"{len(mesh.vertices)} verts, {len(mesh.triangles)} tris → {obj_path}")
    return obj_path


# ── Public API ────────────────────────────────────────────────────────────────

def init(urdf_path: str         = "arm_5.urdf",
         points_path: str       = "points.npy",
         config_path: str       = "dbscan_config.json",
         alpha: float           = 1.0,
         query_dist: float      = 2.0,
         use_gui: bool          = False) -> None:
    """
    Initialise the full pipeline:
      - Connect PyBullet
      - Load the arm URDF
      - Load and cluster the point cloud
      - Alpha-reconstruct each cluster
      - Load reconstructed meshes as PyBullet collision bodies

    Call once before querying sdf().
    """
    global _physics_client, _arm_id, _recon_body_ids
    global _num_joints, _query_dist, _initialized

    if _initialized:
        print("[cspace_sdf] Already initialized — skipping.")
        return

    _query_dist = query_dist

    # ── PyBullet ─────────────────────────────────────────────────────────────
    mode = p.GUI if use_gui else p.DIRECT
    _physics_client = p.connect(mode)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -10)
    p.loadURDF("plane.urdf")

    _arm_id = p.loadURDF(
        urdf_path,
        [0, 0, 0],
        p.getQuaternionFromEuler([0, 0, 0]),
        useFixedBase=True,
        flags=(p.URDF_USE_INERTIA_FROM_FILE |
               p.URDF_USE_SELF_COLLISION     |
               p.URDF_USE_IMPLICIT_CYLINDER),
    )
    _num_joints = p.getNumJoints(_arm_id)
    print(f"[cspace_sdf] Arm loaded — {_num_joints} joints")

    # ── Point cloud ──────────────────────────────────────────────────────────
    points = np.load(points_path)
    print(f"[cspace_sdf] Loaded {len(points)} points from {points_path}")

    # ── DBSCAN config ────────────────────────────────────────────────────────
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        print(f"[cspace_sdf] DBSCAN config: {cfg}")
    else:
        cfg = {"eps": 0.1, "min_samples": 10}
        print(f"[cspace_sdf] No config found — defaults: {cfg}")

    eps         = cfg["eps"]
    min_samples = cfg["min_samples"]

    # ── Clustering ───────────────────────────────────────────────────────────
    t0     = time.perf_counter()
    labels = _cluster_points(points, eps, min_samples)
    print(f"[cspace_sdf] Clustering done in {(time.perf_counter()-t0)*1e3:.1f} ms")

    unique_labels = np.unique(labels[labels >= 0])
    print(f"[cspace_sdf] {len(unique_labels)} clusters  "
          f"(noise: {np.sum(labels == -1)} pts)")

    # ── Alpha reconstruction + PyBullet load ─────────────────────────────────
    _recon_body_ids = []
    for lbl in unique_labels:
        cpts     = points[labels == lbl]
        obj_path = _alpha_reconstruct(cpts, alpha, int(lbl))
        if obj_path is None:
            continue
        try:
            col_id  = p.createCollisionShape(
                p.GEOM_MESH, fileName=obj_path,
                meshScale=[1, 1, 1],
                flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
            )
            vis_id  = p.createVisualShape(
                p.GEOM_MESH, fileName=obj_path,
                meshScale=[1, 1, 1],
                rgbaColor=[0.4, 0.7, 1.0, 0.6],
            )
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=[0, 0, 0],
            )
            _recon_body_ids.append(body_id)
            print(f"  [cspace_sdf] Cluster {lbl}: PyBullet body_id={body_id}")
        except Exception as exc:
            print(f"  [cspace_sdf] Cluster {lbl}: PyBullet load failed ({exc})")

    if not _recon_body_ids:
        raise RuntimeError(
            "[cspace_sdf] No mesh bodies loaded — all clusters failed reconstruction."
        )

    print(f"[cspace_sdf] {len(_recon_body_ids)} collision bodies ready.")
    _initialized = True


def sdf(joint_angles) -> float:
    """
    Set the arm to `joint_angles` (length == num_joints) and return the
    minimum signed distance to any reconstructed obstacle mesh.

    Positive  → free space
    Negative  → in collision

    This is the function exposed to C++ via pybind11 as a callable,
    and wrapped into a plain  double (*)(const double*)  for manifold_tracing.h
    """
    if not _initialized:
        raise RuntimeError("[cspace_sdf] Call init() before sdf().")

    for j, angle in enumerate(joint_angles):
        p.resetJointState(_arm_id, j, float(angle))
    p.stepSimulation()

    min_d = _query_dist
    for body_id in _recon_body_ids:
        contacts = p.getClosestPoints(
            bodyA=_arm_id, bodyB=body_id, distance=_query_dist
        )
        if contacts:
            d = min(c[8] for c in contacts)
            if d < min_d:
                min_d = d
            if min_d < 0:
                return float(min_d)          # already colliding

    return float(min_d)


def shutdown() -> None:
    """Disconnect PyBullet."""
    global _initialized
    if _initialized:
        p.disconnect()
        _initialized = False
        print("[cspace_sdf] Disconnected.")
