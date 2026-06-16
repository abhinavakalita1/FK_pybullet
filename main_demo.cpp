/*
main_demo.cpp

Driver: initialises the Python SDF pipeline, then runs manifold tracing
over the 2-DOF C-space of arm_5.urdf.
*/

#include "bindings.h"
#include "manifold_tracing.h"
#include "fk_triangulation.h"

#include <iostream>
#include <unordered_map>

int main() {
    // ── 1. Start Python + full SDF pipeline ──────────────────────────────
    cspace::init(
        "arm_5.urdf",
        "points.npy",
        "dbscan_config.json",
        /* alpha      */ 1.0,
        /* query_dist */ 2.0,
        /* ndof       */ 2,
        /* use_gui    */ false
    );

    // ── 2. Build a 2-D Coxeter triangulation of C-space ──────────────────
    C_Triangulation fk(2);
    fk.scale = 18.0;   // 18×18 grid over [-π, π]²

    // ── 3. Trace the C-obstacle boundary (zero level-set of SDF) ─────────
    std::unordered_map<Permutahedral_Simplex, Point, Permutahedral_Simplex_Hash> Ls;
    double seed[2] = {0.1, 0.1};
    traceManifold(fk, cspace::sdf_ptr, Ls, seed);

    std::cout << "Traced " << Ls.size() << " edge intersections.\n";

    // ── 4. Triangulate the surface ────────────────────────────────────────
    std::unordered_map<
        Permutahedral_Simplex,
        std::vector<Point>,
        Permutahedral_Simplex_Hash
    > Ps;
    triangulate_surface(fk, Ls, Ps);

    // ── 5. Cleanup ────────────────────────────────────────────────────────
    cspace::shutdown();
    return 0;
}
