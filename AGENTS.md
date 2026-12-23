# AGENTS.md — Tiny Differentiable Simulator (TDS)

Claude Code reads this file through `CLAUDE.md` (`@AGENTS.md`).

## What lives here

- `src/` — header-only C++ templates: multibody dynamics, `src/bake` (world model and code generation for tds_bake),
  `src/newton` (primal Newton solver), `src/visualizer` (OpenGL, CUDA path tracer, Metal, tinyrenderer, meshcat).
- `python/` — pybind11 modules: `pytinydiffsim` (+ `_ad`, `_dual`), `pytinykernels` (tds_bake's native side),
  `pytinyopengl3`, `pytinypathtracer`. Also `python/tds_bake/`, the world baker; see its `README.md`.
- `python/examples/` — viewer and path tracer demos. They are installed as `pytinydiffsim_examples`.
- Related repos: Bullet 4 (C++/CUDA engine) and Metamorphysics (Python umbrella). Metamorphysics bundles these
  modules as `metamorphysics.pytinydiffsim`, `.pytinyopengl3`, `.pytinykernels` and `.tds_bake`.

## Build and test

```bash
git submodule update --init third_party/CppAD third_party/CppADCodeGen   # needed for pytinykernels / tds_bake
python setup.py build_ext --inplace          # .so files land in python/ (gitignored)
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
TDS_HEADLESS_ONLY=1 python setup.py build_ext --inplace   # path tracer only, no OpenGL
cmake -S . -B build && cmake --build build -j            # C++ examples and test/
python -m unittest tds_bake.test_inertia_inputs           # tds_bake checks; also test_external_kernels,
                                                          # test_capsule_contacts
TDS_TEST_CUDA=1 python test/test_headless_path_tracer.py
```

## Gotchas

Build and versions:
- **CppAD submodules missing → tds_bake silently missing.** `setup.py` prints "Skipping pytinydiffsim_ad extension
  since CppAD is missing" and builds neither `pytinydiffsim_ad` nor `pytinykernels`. Then `import tds_bake` fails
  later.
- **The in-place `.so` files match one Python version** (`cpython-313`, `-314`, ...). A different interpreter on the
  same `PYTHONPATH` gets an ImportError, or silently imports an older install. Check `module.__file__`.
- **Several copies exist.** Development happens on a branch of this checkout, which may be ahead of `origin`.
  Sample repos vendor older detached copies in `third_party/` (0.9.18 when this was written). Builds of Bullet 4
  examples (`B4_TDS_DIR`) and metamorphysics (`MMP_TDS_DIR`) must point at the checkout you mean.
- The version is `VERSION` in `setup.py`. A release that changes the path-tracer kernels needs new
  `pytinydiffsim-cubins` wheels (`build_manylinux_wheels.sh`). Otherwise installs fall back to an NVRTC compile on the
  first frame (about a minute).

tds_bake:
- **The bake cache ignores generator changes.** Cache keys (`world_hash` in `python/tds_bake/baking.py`) cover the
  world description, URDF content, `BAKE_VERSION` and `pytinykernels.kernel_format_version`. They do **not** cover
  the C++ in `src/bake` / `src/newton` or the meshes a URDF references.
  - If you change generated code, bump `BAKE_VERSION`, with a comment saying why.
  - To experiment without bumping, use a scratch `TDS_BAKE_CACHE`.
  - Cached kernels are shared between processes (file lock), so a stale cache affects every session.
- `TDS_NEWTON_KERNEL` overrides which `newton_kernel.h` text is compiled. Make sure it is unset unless you mean it.
- **Contact cost:** every candidate pair produces a fixed number of contact points every step, whether touching or
  not. List only the links and spheres the task needs, and filter with `"with"`. Multi-capsule worlds can blow up
  CppADCodeGen compile time.
- **Ball-joint armature must be isotropic.** `diagonal3(armature)` with three different values on body-fixed axes
  drops the gyroscopic term and adds energy.
- **`solver="external"`:** the mass-matrix factor and DOF axes come from `articulate()` once per step. An engine that
  solves contacts over several substeps uses a stale factor unless it re-runs `articulate()` at PREDICT and after
  ADVANCE. This was found by reading the code and has not been run.
- **WGSL** (`python -m tds_bake wgsl`): the translator accepts only the C++ subset the generator writes. Results match
  CUDA within about 4e-5, not bit for bit, because WGSL leaves FMA, division and sin/cos precision to the
  implementation.
- `inertia_inputs` changes kernel signatures. `mass_scale` and `inertia_scale` must be positive.

Rendering (pytinyopengl3 / TinyPathTracer):
- **Use the GPU that drives the display.** In a window, tracing on another GPU is about 30× slower. See
  `pytinyopengl3.cuda_gl_devices()` and `--cuda-device`.
- **NVRTC is a runtime dependency** of the path tracer and of tds_bake CUDA kernels: the CUDA toolkit or
  `pip install nvidia-cuda-nvrtc-cu12`. `pytinyopengl3.nvrtc_error()` explains a failure to load it.
  `TDS_NVRTC_LIBRARY` picks the library.
- Kernel caches: `TINY_PATH_TRACER_CACHE`, `~/.cache/tinyopengl3/cubins`, and `TDS_BAKE_CACHE` (default
  `~/.cache/tds_bake`). Scene downloads go to `~/.cache/tinyopengl3/casual-effects` (`TINY_CASUAL_EFFECTS_DIR`).
  Bistro is 1.4 GB.
- `set_vsync` must run on the rendering thread with the GL context current. Wayland needs `windowType=3` (or
  `PYTINYOPENGL3_WINDOW_BACKEND=wayland`) and GLFW 3.4+.
- tds_bake's renderer uses CUDA-GL interop. `TDS_BAKE_GL_INTEROP=0` copies poses through the CPU instead, which
  helps when the CUDA device is not the display GPU.
- Headless rendering: `pytinypathtracer` needs no display, EGL or GL headers. With one GPU assigned to a job, the
  device index inside the job is normally 0.

## Style and repo hygiene

- C++: keep to the existing style of the file you edit; `src/` is header-only templates over a scalar/algebra type, so
  new code must compile for `double`, CppAD and dual numbers where the file already does.
- `CONTRIBUTING.md` still describes the old Google CLA process from before the repo moved. Ask the user how to
  submit changes. Leave commits and pushes to the user unless asked.
