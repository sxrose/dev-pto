#!/usr/bin/env bash
# Build LLVM (feature-vpto, expected cloned in ./llvm-project) + PTOAS
# (in ./PTOAS) into PTOAS/.venv. Incremental: safe to re-run.
# See BUILDING-PTOAS.md for the offline IR/machine-code workflow.
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WS"

# --wheel: also build a plain wheel into ./dist (this machine only).
# --portable-wheel: also build an auditwheel-repaired manylinux wheel into
# ./dist-repaired (bundled LLVM libs; runs on other Linux x86_64 hosts with
# glibc >= 2.38 and CPython 3.12, the build interpreter). See BUILDING-PTOAS.md.
WHEEL_MODE=""
for arg in "$@"; do
  case "$arg" in
    --wheel) WHEEL_MODE=plain ;;
    --portable-wheel) WHEEL_MODE=portable ;;
    -h|--help) echo "usage: $0 [--wheel|--portable-wheel]"; exit 0 ;;
    *) echo "unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done
JOBS="${JOBS:-8}"
CC_BIN="${CC:-$(command -v cc || command -v clang || command -v gcc)}"
LLVM_SRC="$WS/llvm-project"
LLVM_BUILD="$WS/llvm-project/build-shared"
PTO_SRC="$WS/PTOAS"
PY="$WS/PTOAS/.venv/bin/python"
ZLIB_LOCAL_PREFIX="${ZLIB_LOCAL_PREFIX:-$WS/.zlib-local}"

# ccache: mirror PTOAS/quick_install.sh -- use it when present unless the
# caller preset a launcher (e.g. CI xcache) or opted out with
# CANN_ENABLE_CCACHE=off/false/0/no (same switch as PTOAS/build.sh).
ccache_mode="${CANN_ENABLE_CCACHE:-}"
case "${ccache_mode,,}" in
  off|false|0|no) ;;
  *)
    if command -v ccache >/dev/null 2>&1; then
      export CMAKE_C_COMPILER_LAUNCHER="${CMAKE_C_COMPILER_LAUNCHER:-ccache}"
      export CMAKE_CXX_COMPILER_LAUNCHER="${CMAKE_CXX_COMPILER_LAUNCHER:-ccache}"
    fi
    ;;
esac

echo "==> [1/4] Python venv (uv)"
if [ ! -x "$PY" ]; then
  uv venv --seed --python 3.12 "$PTO_SRC/.venv"
fi
"$PY" -m pip install --quiet 'pybind11<3' 'nanobind>=2.4' \
  'scikit-build-core>=0.12.2,<2' numpy
PYBIND_DIR="$("$PY" -m pybind11 --cmakedir)"

echo "==> [2/4] zlib (required by PTOAS VMIPAT catalogs)"
ZLIB_ARGS=(-DLLVM_ENABLE_ZLIB=ON)
if printf '#include <zlib.h>\n' | "$CC_BIN" -E - >/dev/null 2>&1; then
  echo "    system zlib headers found, using system zlib"
  ZLIB_ARGS+=(-DZLIB_INCLUDE_DIR=/usr/include
    "-DZLIB_LIBRARY_RELEASE=$("$CC_BIN" -print-file-name=libz.so 2>/dev/null || echo libz.so)")
else
  echo "    no system zlib headers, using local zlib in $ZLIB_LOCAL_PREFIX (built when absent)"
  if [ ! -f "$ZLIB_LOCAL_PREFIX/include/zlib.h" ]; then
    tmp="$(mktemp -d)"
    curl -fsSL -o "$tmp/zlib.tar.gz" \
      https://github.com/madler/zlib/archive/refs/tags/v1.3.1.tar.gz
    tar -xzf "$tmp/zlib.tar.gz" -C "$tmp"
    (cd "$tmp/zlib-1.3.1" \
      && ./configure --prefix="$ZLIB_LOCAL_PREFIX" >/dev/null \
      && make -j"$JOBS" >/dev/null \
      && make install >/dev/null)
    rm -rf "$tmp"
  fi
  ZLIB_ARGS+=(-DZLIB_ROOT="$ZLIB_LOCAL_PREFIX"
    -DZLIB_INCLUDE_DIR="$ZLIB_LOCAL_PREFIX/include"
    -DZLIB_LIBRARY_RELEASE="$ZLIB_LOCAL_PREFIX/lib/libz.so"
    -DZLIB_LIBRARY_DEBUG="$ZLIB_LOCAL_PREFIX/lib/libz.so")
fi

echo "==> [3/4] LLVM/MLIR -> $LLVM_BUILD"
cmake -G Ninja -S "$LLVM_SRC/llvm" -B "$LLVM_BUILD" \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DBUILD_SHARED_LIBS=ON -DLLVM_BUILD_LLVM_DYLIB=OFF -DLLVM_LINK_LLVM_DYLIB=OFF \
  -DLLVM_USE_LINKER=lld -DLLVM_ENABLE_ASSERTIONS=ON \
  -DMLIR_ENABLE_BINDINGS_PYTHON=ON -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_TARGETS_TO_BUILD=host \
  -DLLVM_BSPUB_NPU_DATA_TYPE=ON \
  -DCMAKE_C_FLAGS=-DBSPUB_NPU_DATA_TYPE \
  "-DCMAKE_CXX_FLAGS=-DBSPUB_NPU_DATA_TYPE -D_GLIBCXX_USE_CXX11_ABI=0" \
  "-DLLVM_LLVMVectorize_LINKER_FLAGS=-L$LLVM_BUILD/lib;-Wl,--no-as-needed;-lLLVMTargetParser;-Wl,--as-needed" \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_LAUNCHER="${CMAKE_C_COMPILER_LAUNCHER:-}" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="${CMAKE_CXX_COMPILER_LAUNCHER:-}" \
  -DPython3_EXECUTABLE="$PY" -DPython_EXECUTABLE="$PY" \
  -Dpybind11_DIR="$PYBIND_DIR" \
  "${ZLIB_ARGS[@]}"
# Build TargetParser first: LLVMVectorize links it via a raw linker flag with
# no target edge, so parallel builds can race it (see PTOAS/build.sh).
cmake --build "$LLVM_BUILD" --target LLVMTargetParser
ninja -C "$LLVM_BUILD" -j "$JOBS"

echo "==> [4/4] PTOAS (editable install into $PTO_SRC/.venv)"
# The ABI/BSPUB flags must match the LLVM build above; on Linux the defaults
# (cxx11 ABI=1) fail to link against LLVM (ABI=0). quick_install.sh alone
# does not set them, hence the explicit standalone configure + config-settings.
CXX_FLAGS="-DBSPUB_NPU_DATA_TYPE -D_GLIBCXX_USE_CXX11_ABI=0 -Wno-error=deprecated-declarations"
# Shared by the editable install and both wheel builds below.
PIP_CONFIG=(
  --config-settings="cmake.define.LLVM_DIR=$LLVM_BUILD/lib/cmake/llvm"
  --config-settings="cmake.define.MLIR_DIR=$LLVM_BUILD/lib/cmake/mlir"
  --config-settings="cmake.define.CMAKE_C_COMPILER=clang"
  --config-settings="cmake.define.CMAKE_CXX_COMPILER=clang++"
  --config-settings="cmake.define.CMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER:-}"
  --config-settings="cmake.define.CMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER:-}"
  --config-settings="cmake.define.CMAKE_C_FLAGS=-DBSPUB_NPU_DATA_TYPE"
  --config-settings="cmake.define.CMAKE_CXX_FLAGS=$CXX_FLAGS"
)
cmake -G Ninja -S "$PTO_SRC" -B "$PTO_SRC/build" \
  -DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  -DPython3_EXECUTABLE="$PY" -Dpybind11_DIR="$PYBIND_DIR" \
  -DPTO_ENABLE_PYTHON_BINDING=ON -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_LAUNCHER="${CMAKE_C_COMPILER_LAUNCHER:-}" \
  -DCMAKE_CXX_COMPILER_LAUNCHER="${CMAKE_CXX_COMPILER_LAUNCHER:-}" \
  -DCMAKE_C_FLAGS=-DBSPUB_NPU_DATA_TYPE \
  -DCMAKE_CXX_FLAGS="$CXX_FLAGS"
"$PY" -m pip install --editable "$PTO_SRC" --no-build-isolation \
  --config-settings="build-dir=$PTO_SRC/build" \
  "${PIP_CONFIG[@]}"

if [ -n "$WHEEL_MODE" ]; then
  echo "==> wheel ($WHEEL_MODE) -> $WS/dist"
  # Separate persistent tree: the wheel build must not clobber the editable
  # build in $PTO_SRC/build (cf. PTOAS/build.sh). No online-core-compile:
  # build and run environments both use CPython 3.12, so the prebuilt
  # extensions are always ABI-matching and the fallback is dead weight.
  WHEEL_CONFIG=("${PIP_CONFIG[@]}"
    --config-settings="cmake.define.PTOAS_ENABLE_ONLINE_CORE_COMPILE=OFF"
    --config-settings="cmake.define.ENABLE_PACKAGE=OFF"
    --config-settings="cmake.define.CANN_3RD_LIB_PATH=$PTO_SRC/third_party")
  CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" \
  SKBUILD_BUILD_DIR="$PTO_SRC/build/wheel" \
  LLVM_BUILD_DIR="$LLVM_BUILD" \
    "$PY" -m pip wheel "$PTO_SRC" "${WHEEL_CONFIG[@]}" \
      --no-build-isolation --no-deps --wheel-dir "$WS/dist"
  if [ "$WHEEL_MODE" = portable ]; then
    # Bundle the shared LLVM libs into the wheel and retag it manylinux.
    # Policy must honestly cover the max GLIBC_/GLIBCXX_ symbols in the
    # binaries (2.38 / 3.4.30 on this host), so try oldest first.
    "$PY" "$PTO_SRC/docker/validate_wheel_payload.py" "$WS/dist"
    "$PY" -m pip install --quiet auditwheel patchelf
    repaired=""
    for minor in 34 35 36 37 38 39 40 41; do
      plat="manylinux_2_${minor}_$(uname -m)"
      echo "    auditwheel repair --plat $plat ..."
      if PATH="$PTO_SRC/.venv/bin:$PATH" LD_LIBRARY_PATH="$LLVM_BUILD/lib" \
          "$PY" -m auditwheel repair --plat "$plat" \
            --wheel-dir "$WS/dist-repaired" "$WS"/dist/ptoas-*.whl; then
        repaired="$plat"; break
      fi
    done
    if [ -z "$repaired" ]; then
      echo "ERROR: auditwheel repair failed for all policies" >&2; exit 1
    fi
    "$PY" "$PTO_SRC/docker/validate_wheel_payload.py" "$WS/dist-repaired"
    echo "    portable wheel ($repaired) in $WS/dist-repaired"
  fi
fi

echo "Done. Verify with: $PTO_SRC/.venv/bin/ptoas --version"
"$PTO_SRC/.venv/bin/ptoas" --version
