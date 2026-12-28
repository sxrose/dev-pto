# Building PTOAS and examining IR (no Ascend card needed)

Layout expected in this directory:

- `llvm-project/` — LLVM 19 fork, branch `feature-vpto` (provides `SimtEntry` calling conventions PTOAS requires)
- `PTOAS/` — PTOAS sources
- `build-ptoas.sh` — the build script described below
- `$CANN` — CANN toolchain (only needed for the machine-code step)

## Prerequisites

- `uv`, CMake ≥ 3.20, Ninja, clang/clang++
- curl + make (only used if your system has no zlib headers)
- Python 3.12 (the script creates it via `uv`: `PTOAS/.venv`)

## Build

```bash
./build-ptoas.sh            # JOBS=8 by default; override e.g. JOBS=12 ./build-ptoas.sh
```

What it does, in order:

1. Creates `PTOAS/.venv` with `uv venv --seed` (seeded pip is required by
   `PTOAS/quick_install.sh`, which calls `python -m pip`) and installs
   `pybind11<3`, `nanobind`, `scikit-build-core`, `numpy`. The same
   interpreter is used for both the LLVM and PTOAS builds.
2. zlib: if system headers (`zlib.h`) are visible to the C compiler, LLVM is
   configured against the system zlib and nothing is downloaded. Otherwise
   zlib 1.3.1 is built from source into `./.zlib-local/` (override with
   `ZLIB_LOCAL_PREFIX=...`) and LLVM is pointed at it. PTOAS hard-requires
   `LLVM_ENABLE_ZLIB=ON` (VMIPAT catalogs use LLVM's zlib decoder).
3. LLVM/MLIR (shared libs, Python bindings, host target only) into
   `llvm-project/build-shared/`. `clang` is not built: PTOAS does not depend
   on it (see `PTOAS/build.sh`). LLVM is built with
   `-DBSPUB_NPU_DATA_TYPE` and `-D_GLIBCXX_USE_CXX11_ABI=0`; PTOAS must use
   the identical flags or linking fails with `[abi:cxx11]` undefined symbols.
4. PTOAS as an editable install into the venv, keeping the incremental build
   tree in `PTOAS/build/` (`ninja -C PTOAS/build` rebuilds after edits).

First build is mostly LLVM: ~45–75 min at 8 jobs. Re-runs are incremental.

### Wheels

```bash
./build-ptoas.sh --wheel            # plain wheel -> dist/ (runs on this machine only)
./build-ptoas.sh --portable-wheel   # portable wheel -> dist-repaired/
```

The plain wheel links the shared LLVM libraries from
`llvm-project/build-shared` by absolute path, so it only works on this
machine. The portable wheel additionally:

- is built with `PTOAS_ENABLE_ONLINE_CORE_COMPILE=ON`, so on a machine with
  a different CPython version the version-sensitive extensions are
  recompiled online on first import (~30 s, cached afterwards). That path
  needs cmake, a C++ compiler, Python headers, and pybind11 ≥ 2.13.6
  (`>=2.13.6,<3.0.2` for the `ptoas.mlir`/`ptodsl` family — upstream MLIR
  bindings reject pybind11 ≥ 3.0.2). Verified here against CPython 3.11;
- is repaired with `auditwheel`, which bundles the LLVM shared libraries
  into the wheel and retags it `manylinux_2_XX_x86_64` with the oldest
  policy that honestly covers the binaries' GLIBC_/GLIBCXX_ symbols
  (2.38 / 3.4.30 for a build on this host). Target machines need
  glibc ≥ 2.38 and linux-x86_64; older glibc targets (e.g. Ubuntu 22.04)
  would require rebuilding inside a manylinux container.

Install and smoke-test a portable wheel in a clean venv:

```bash
uv venv /tmp/wheeltest
uv pip install --python /tmp/wheeltest/bin/python dist-repaired/ptoas-*.whl
/tmp/wheeltest/bin/ptoas --version
```

The CANN delivery steps in `PTOAS/build.sh` (wheel hardening, `.run`
packaging) are deliberately not reproduced here.

Do not use `PTOAS/build.sh` for local builds (it downloads its own LLVM and
packages a `.run` installer) and do not use `PTOAS/quick_install.sh` alone on
Linux (it does not set the ABI flags from step 3). Ignore the in-tree
`PTOAS/env.sh`; it contains stale paths from another machine.

## Examine IR

Activate the venv once per shell (`PTOAS/.venv/bin/ptoas` also works directly):

```bash
source PTOAS/.venv/bin/activate
ptoas --version   # ptoas 0.86
```

1. Default backend (EmitC C++ output):

```bash
ptoas PTOAS/test/lit/pto/empty_func.pto
ptoas PTOAS/test/lit/pto/empty_func.pto --pto-arch=a5 --enable-insert-sync -o empty.cpp
```

2. VPTO backend (MLIR text IR after the VMI→VPTO pipeline):

```bash
ptoas PTOAS/test/lit/vmi_new/vmi_ptoas_cli_pipeline.pto \
  --pto-arch=a5 --pto-backend=vpto --emit-vpto -o -
```

3. Machine code (AI-Core ELF object). This is compile-only: PTOAS drives
   CANN's `bisheng` via `ASCEND_HOME_PATH`, so no card or simulator is
   involved. Disassemble with CANN's `llvm-objdump` (the locally built one
   only knows the host target):

```bash
source $CANN/set_env.sh
ptoas PTOAS/test/lit/vmi_new/vmi_ptoas_cli_pipeline.pto \
  --pto-arch=a5 --pto-backend=vpto --emit-vpto-device-object -o kernel.o
$CANN/bin/llvm-objdump -d kernel.o        # Ascend instructions (VF, PUSH_PB, ...)
$CANN/bin/llvm-objdump --syms kernel.o    # exported <kernel>.vector symbols
llvm-project/build-shared/bin/llvm-nm kernel.o      # same, via locally built tools
```

Optional regression check (lit/FileCheck, no hardware):

```bash
ninja -C PTOAS/build check-pto
```

## Troubleshooting

- `VMIPAT catalogs require LLVM built with LLVM_ENABLE_ZLIB=ON` — zlib
  headers were missing at LLVM configure time; delete
  `llvm-project/build-shared/CMakeCache.txt` entries for `ZLIB_*` (or the
  whole build dir) and re-run `./build-ptoas.sh`.
- Undefined references to `...[abi:cxx11]...` when linking PTOAS binaries —
  ABI mismatch; PTOAS must be (re)configured with
  `-D_GLIBCXX_USE_CXX11_ABI=0` as the script does.
- `ASCEND_HOME_PATH is required for VPTO fatobj emission` — source
  `$CANN/set_env.sh` before step 3 above.
- `bisheng target query failed ... textual IR printing is disabled` —
  known with some CANN builds; PTOAS falls back to default target
  attributes and still emits the object. Kernel targets/attributes then
  come from PTOAS defaults, not from a `bisheng` query.
- `PTO_ISA_PATH/PTO_ISA_ROOT is not set` — only affects compiling the
  EmitC C++ path with `bisheng` directly; the VPTO device-object path
  above does not need it.
- Online compile on a non-3.12 interpreter fails with a missing
  `PTO/Transforms/Passes.h` or `mlir/Dialect/...` header — the wheel was
  built from a tree without the full-header staging in
  `PTOAS/tools/ptoas/CMakeLists.txt` (items 3 and 9); rebuild the wheel
  with `./build-ptoas.sh --portable-wheel`.
