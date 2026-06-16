/*
bindings.cpp

pybind11 bridge: exposes the full C++ manifold-tracing pipeline to Python.

Two hosting modes, handled automatically:
  A) Python host (main_demo.py imports _cspace_bindings.so)
     → interpreter already running; we just import cspace_sdf directly.
  B) C++ host (main_demo.cpp embeds Python via scoped_interpreter)
     → we own the interpreter lifetime.

In both cases the public API is identical:
    cspace::init(...)   — start pipeline
    cspace::sdf_ptr     — plain C function pointer for traceManifold()
    cspace::shutdown()  — disconnect PyBullet (only destroys interp in mode B)
*/

#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <pybind11/pybind11.h>

#include "manifold_tracing.h"
#include "fk_triangulation.h"
#include "permutahedral_simplex.h"

#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <unordered_map>

namespace py = pybind11;

// ── Interpreter state ─────────────────────────────────────────────────────────
// _interp is non-null only when WE started the interpreter (C++ host / mode B).
// When Python is the host it stays null — the interpreter is already live.
static std::unique_ptr<py::scoped_interpreter> _interp;
static py::module_ _mod;

namespace cspace {

double sdf_cptr(const double* q);
double (*sdf_ptr)(const double*) = &sdf_cptr;
static int  _ndof        = 0;
static bool _initialized = false;

// ── init ─────────────────────────────────────────────────────────────────────
void init(const std::string& urdf_path   = "arm_5.urdf",
          const std::string& points_path = "points.npy",
          const std::string& config_path = "dbscan_config.json",
          double alpha      = 1.0,
          double query_dist = 2.0,
          int    ndof       = 5,
          bool   use_gui    = false)
{
    if (_initialized) {
        std::cerr << "[bindings] init() called twice — ignoring.\n";
        return;
    }

    _ndof = ndof;

    // Start an interpreter only if one isn't already running (mode B / C++ host).
    if (!Py_IsInitialized()) {
        _interp = std::make_unique<py::scoped_interpreter>();
    }
    // In mode A (Python host) _interp stays null — that's fine.

    try {
        _mod = py::module_::import("cspace_sdf");
        _mod.attr("init")(urdf_path, points_path, config_path,
                          alpha, query_dist, use_gui);
    } catch (const py::error_already_set& e) {
        throw std::runtime_error(
            std::string("[bindings] Python error during init: ") + e.what());
    }

    _initialized = true;
    std::cout << "[bindings] cspace_sdf.init() completed.\n";
}

// ── shutdown ──────────────────────────────────────────────────────────────────
void shutdown() {
    if (!_initialized) return;

    try { _mod.attr("shutdown")(); } catch (...) {}
    _mod = py::module_();
    _initialized = false;

    // Only destroy the interpreter if we created it (mode B).
    // In mode A the host Python process owns it — leave it alone.
    if (_interp) {
        _interp.reset();
        std::cout << "[bindings] Python interpreter shut down.\n";
    } else {
        std::cout << "[bindings] PyBullet disconnected.\n";
    }
}

// ── sdf_cptr ─────────────────────────────────────────────────────────────────
double sdf_cptr(const double* q) {
    if (!_initialized)
        throw std::runtime_error("[bindings] sdf_cptr called before init().");

    std::vector<double> angles(q, q + _ndof);
    try {
        return _mod.attr("sdf")(angles).cast<double>();
    } catch (const py::error_already_set& e) {
        std::cerr << "[bindings] Python error in sdf(): " << e.what() << "\n";
        return 1e9;
    }
}

} // namespace cspace


// ── Python-facing wrappers ────────────────────────────────────────────────────

static std::vector<std::vector<double>>
py_trace_manifold(const FK_Triangulation& fk, std::vector<double> seed_vec)
{
    if ((int)seed_vec.size() != fk.amb_dim)
        throw std::invalid_argument("seed length must equal triangulation dimension");

    std::unordered_map<Permutahedral_Simplex, Point, Permutahedral_Simplex_Hash> Ls;
    traceManifold(fk, cspace::sdf_ptr, Ls, seed_vec.data());

    std::vector<std::vector<double>> out;
    out.reserve(Ls.size());
    for (const auto& [edge, pt] : Ls) {
        out.push_back(std::vector<double>(pt.begin(), pt.begin() + fk.amb_dim));
    }
    return out;
}

static std::vector<std::vector<std::vector<double>>>
py_triangulate_surface(FK_Triangulation& fk, std::vector<double> seed_vec)
{
    if ((int)seed_vec.size() != fk.amb_dim)
        throw std::invalid_argument("seed length must equal triangulation dimension");

    std::unordered_map<Permutahedral_Simplex, Point, Permutahedral_Simplex_Hash> Ls;
    traceManifold(fk, cspace::sdf_ptr, Ls, seed_vec.data());

    std::unordered_map<Permutahedral_Simplex,
                       std::vector<Point>,
                       Permutahedral_Simplex_Hash> Ps;
    triangulate_surface(fk, Ls, Ps);

    std::vector<std::vector<std::vector<double>>> result;
    for (const auto& [simp, pts] : Ps) {
        if (pts.size() < 3) continue;
        std::vector<std::vector<double>> tri;
        for (const auto& pt : pts)
            tri.push_back(std::vector<double>(pt.begin(), pt.begin() + fk.amb_dim));
        result.push_back(std::move(tri));
    }
    return result;
}


// ── pybind11 module ───────────────────────────────────────────────────────────
PYBIND11_MODULE(_cspace_bindings, m) {
    m.doc() = "Full C++ manifold-tracing pipeline exposed to Python";

    m.def("init", &cspace::init,
          py::arg("urdf_path")   = "arm_5.urdf",
          py::arg("points_path") = "points.npy",
          py::arg("config_path") = "dbscan_config.json",
          py::arg("alpha")       = 1.0,
          py::arg("query_dist")  = 2.0,
          py::arg("ndof")        = 5,
          py::arg("use_gui")     = false);

    m.def("shutdown", &cspace::shutdown);

    m.def("sdf",
          [](std::vector<double> q) { return cspace::sdf_cptr(q.data()); },
          py::arg("joint_angles"));

    py::class_<FK_Triangulation>(m, "FK_Triangulation")
        .def(py::init<uint8_t>(), py::arg("d"))
        .def_readwrite("scale", &FK_Triangulation::scale)
        .def_readonly("amb_dim", &FK_Triangulation::amb_dim);

    py::class_<C_Triangulation, FK_Triangulation>(m, "C_Triangulation")
        .def(py::init<uint8_t>(), py::arg("d"));

    m.def("trace_manifold",      &py_trace_manifold,
          py::arg("triangulation"), py::arg("seed"));

    m.def("triangulate_surface", &py_triangulate_surface,
          py::arg("triangulation"), py::arg("seed"));
}