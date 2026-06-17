"""
main_demo.py

Python driver for the manifold-tracing pipeline.
Replaces main_demo.cpp — runs everything from Python while the
heavy lifting (SDF queries + tracing) stays in C++.

Requirements:
    _cspace_bindings.so  (built from bindings.cpp with CSPACE_BUILD_PYMODULE)

Usage:
    PYTHONPATH=build:. python main_demo.py [--gui] [--ndof 5] [--scale 18]
"""

import argparse
import time
import numpy as np
import _cspace_bindings as cspace


def main():
    parser = argparse.ArgumentParser(description="C-space manifold tracer")
    parser.add_argument("--urdf",       default="arm_5.urdf")
    parser.add_argument("--points",     default="points.npy")
    parser.add_argument("--config",     default="dbscan_config.json")
    parser.add_argument("--alpha",      type=float, default=1.0)
    parser.add_argument("--query-dist", type=float, default=2.0)
    parser.add_argument("--ndof",       type=int,   default=5,
                        help="Number of joints (must match URDF)")
    parser.add_argument("--scale",      type=float, default=18.0,
                        help="Lattice scale: larger = finer grid")
    parser.add_argument("--gui",        action="store_true",
                        help="Open PyBullet GUI window")
    args = parser.parse_args()

    # ── 1. Initialise SDF pipeline ────────────────────────────────────────────
    print(f"[main] Initialising pipeline (ndof={args.ndof}) …")
    cspace.init(
        urdf_path   = args.urdf,
        points_path = args.points,
        config_path = args.config,
        alpha       = args.alpha,
        query_dist  = args.query_dist,
        ndof        = args.ndof,
        use_gui     = args.gui,
    )

    # Quick sanity-check: SDF at the zero config should be positive (free space)
    zero_q = [0.0] * args.ndof
    d0 = cspace.sdf(zero_q)
    print(f"[main] SDF at zero config = {d0:.4f}  "
          f"({'free' if d0 > 0 else 'COLLISION — pick a different zero config'})")

    # ── 2. Build Coxeter triangulation ────────────────────────────────────────
    fk = cspace.C_Triangulation(args.ndof)
    fk.scale = args.scale
    print(f"[main] C_Triangulation dim={fk.amb_dim}, scale={fk.scale}")

    # ── 3. Choose a seed near the C-obstacle boundary ─────────────────────────
    # Strategy: start from zero config and step along joint-0 until sign change.
    seed = find_seed(args.ndof)
    print(f"[main] Seed: {seed}")

    # ── 4. Trace the manifold ─────────────────────────────────────────────────
    print("[main] Tracing manifold …")
    t0 = time.perf_counter()
    points = cspace.trace_manifold(fk, seed)
    elapsed = time.perf_counter() - t0
    print(f"[main] trace_manifold: {len(points)} intersection points "
          f"in {elapsed*1e3:.1f} ms")

    if not points:
        print("[main] WARNING: no intersections found. "
              "Try a different seed or smaller scale.")
        cspace.shutdown()
        return

    pts_arr = np.array(points)   # shape (N, ndof)
    print(f"[main] Point cloud shape: {pts_arr.shape}")
    print(f"[main] Range per joint:")
    for j in range(pts_arr.shape[1]):
        print(f"        joint {j}: [{pts_arr[:,j].min():.3f}, "
              f"{pts_arr[:,j].max():.3f}]")

    # ── 5. Triangulate the surface ────────────────────────────────────────────
    print("[main] Triangulating surface …")
    t1 = time.perf_counter()
    triangles = cspace.triangulate_surface(fk, seed)
    print(f"[main] triangulate_surface: {len(triangles)} simplices "
          f"in {(time.perf_counter()-t1)*1e3:.1f} ms")

    # ── 6. (Optional) save results ────────────────────────────────────────────
    np.save("manifold_points.npy", pts_arr)
    print("[main] Saved manifold_points.npy")

    # ── 7. Cleanup ────────────────────────────────────────────────────────────
    cspace.shutdown()

def find_seed(ndof: int) -> list:
    """
    Random-restart search: sample C-space uniformly, find two configs
    with opposite SDF signs, then bisect to land on the boundary.
    """
    import random
    random.seed(42)
    
    free_q = None
    coll_q = None

    # Phase 1: find one free and one colliding config
    for _ in range(500):
        q = [random.uniform(-np.pi, np.pi) for _ in range(ndof)]
        d = cspace.sdf(q)
        if d > 0.05 and free_q is None:
            free_q = q
        if d < -0.05 and coll_q is None:
            coll_q = q
        if free_q and coll_q:
            break

    if free_q is None or coll_q is None:
        print(f"[find_seed] Only found: free={free_q is not None}, coll={coll_q is not None}")
        print("[find_seed] Falling back to [0.1]*ndof — tracing will likely fail")
        return [0.1] * ndof

    # Phase 2: bisect between free and colliding
    lo, hi = free_q, coll_q   # lo=free, hi=colliding
    for _ in range(40):
        mid = [(a + b) / 2 for a, b in zip(lo, hi)]
        if cspace.sdf(mid) > 0:
            lo = mid
        else:
            hi = mid

    seed = [(a + b) / 2 for a, b in zip(lo, hi)]
    print(f"[find_seed] SDF at seed = {cspace.sdf(seed):.6f}")
    return seed


if __name__ == "__main__":
    main()
