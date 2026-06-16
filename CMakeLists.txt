cmake_minimum_required(VERSION 3.18)
project(manifold_tracing CXX)
set(CMAKE_CXX_STANDARD 17)

# ── Python: use the .venv interpreter ────────────────────────────────────────
set(VENV_DIR "${CMAKE_SOURCE_DIR}/.venv")
set(Python3_ROOT_DIR    "${VENV_DIR}")
set(Python3_EXECUTABLE  "${VENV_DIR}/bin/python3")

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
message(STATUS "Python3 executable : ${Python3_EXECUTABLE}")
message(STATUS "Python3 include    : ${Python3_INCLUDE_DIRS}")
message(STATUS "Python3 libs       : ${Python3_LIBRARIES}")

# ── pybind11: from the .venv's site-packages ─────────────────────────────────
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
            "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _pb11_ret
)
if(_pb11_ret)
    message(FATAL_ERROR
        "pybind11 not found in venv. Run:  .venv/bin/pip install pybind11")
endif()
find_package(pybind11 REQUIRED)

# ── Eigen3 ───────────────────────────────────────────────────────────────────
find_package(Eigen3 REQUIRED NO_MODULE)

# ── Common include dirs shared by both targets ────────────────────────────────
set(COMMON_INCLUDES
    ${CMAKE_SOURCE_DIR}
    ${Python3_INCLUDE_DIRS}
)

# ╔══════════════════════════════════════════════════════════════════════════════
# ║  Target 1: _cspace_bindings.so  — the Python extension
# ║
# ║  This is what main_demo.py imports.
# ║  Build: cmake .. && make _cspace_bindings
# ╚══════════════════════════════════════════════════════════════════════════════
pybind11_add_module(_cspace_bindings
    bindings.cpp          # contains PYBIND11_MODULE(_cspace_bindings, m)
)

target_include_directories(_cspace_bindings PRIVATE ${COMMON_INCLUDES})

target_link_libraries(_cspace_bindings PRIVATE
    pybind11::embed       # embeds libpython (needed because bindings.cpp uses
                          # scoped_interpreter when called from C++ main)
    Eigen3::Eigen
    ${Python3_LIBRARIES}
)

# ── Copy .so next to main_demo.py for easy importing ─────────────────────────
add_custom_command(TARGET _cspace_bindings POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:_cspace_bindings>
        ${CMAKE_SOURCE_DIR}/$<TARGET_FILE_NAME:_cspace_bindings>
    COMMENT "Copying _cspace_bindings.so to project root"
)

# ╔══════════════════════════════════════════════════════════════════════════════
# ║  Target 2: manifold_demo  — standalone C++ binary (kept for reference)
# ║
# ║  Build: cmake .. && make manifold_demo
# ╚══════════════════════════════════════════════════════════════════════════════
add_executable(manifold_demo
    main_demo.cpp
    bindings.cpp
)

target_include_directories(manifold_demo PRIVATE ${COMMON_INCLUDES})

target_link_libraries(manifold_demo PRIVATE
    pybind11::embed
    Eigen3::Eigen
    ${Python3_LIBRARIES}
)

set_target_properties(manifold_demo PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}"
)

# ── Build instructions ────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "── Build ──────────────────────────────────────────────────")
message(STATUS "  mkdir -p build && cd build && cmake .. && make -j\$(nproc)")
message(STATUS "")
message(STATUS "── Run (Python entry point) ───────────────────────────────")
message(STATUS "  cd <project root>")
message(STATUS "  PYTHONPATH=. python main_demo.py --ndof 5 --scale 18")
message(STATUS "  PYTHONPATH=. python main_demo.py --ndof 5 --gui")
message(STATUS "")
message(STATUS "── Run (C++ binary, kept for debugging) ───────────────────")
message(STATUS "  PYTHONPATH=. ./build/manifold_demo")