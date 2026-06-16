#pragma once

/*
bindings.h

Declares the cspace namespace that bridges cspace_sdf.py → C++.
Include this in any .cpp that needs to call the SDF or start the pipeline.

Python users: don't include this — import _cspace_bindings instead.
*/

#include <string>

namespace cspace {

/**
 * Start Python interpreter, import cspace_sdf.py, run the full
 * point-cloud → DBSCAN → alpha-reconstruction → PyBullet pipeline.
 * Must be called exactly once before any sdf_ptr queries.
 *
 * ndof defaults to 5 to match arm_5.urdf.
 */
void init(const std::string& urdf_path   = "arm_5.urdf",
          const std::string& points_path = "points.npy",
          const std::string& config_path = "dbscan_config.json",
          double alpha      = 1.0,
          double query_dist = 2.0,
          int    ndof       = 5,
          bool   use_gui    = false);

/**
 * Disconnect PyBullet and shut down the embedded Python interpreter.
 * Call at program exit.
 */
void shutdown();

/**
 * Plain C function pointer — pass directly to traceManifold():
 *
 *   traceManifold(fk, cspace::sdf_ptr, Ls, seed);
 *
 * q must point to ndof doubles (joint angles in radians).
 */
extern double (*sdf_ptr)(const double* q);

} // namespace cspace