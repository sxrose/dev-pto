# Method 2: PTODSL (@pto.jit) -- same elementwise tadd, f32 32x32, target a5.
# Adapted from PTOAS/ptodsl/examples/bop_launch_a3.py (_binop_tile pattern).
# NOTE: target matters -- an a3-compiled kernel launched on an A5 card
# crashes the runtime; always match the kernel target to the hardware.
#
# Compile-only (no device needed):
#   python3 02_ptodsl_add.py > ptodsl_add.pto
# Real device (needs torch + torch_npu + Ascend card, CANN env sourced):
#   python3 02_ptodsl_add.py --run                # device from $ASCEND_DEVICE_ID (default 0)
#   python3 02_ptodsl_add.py --run --device 2     # explicit device index

import argparse
import os

import numpy as np

from ptodsl import pto

ROWS = COLS = 32


@pto.jit(
    name="TADD_f32_32x32",
    kernel_kind="vector",
    target="a5",
)
def TADD_f32_32x32(
    A_ptr: pto.ptr(pto.f32, "gm"),
    B_ptr: pto.ptr(pto.f32, "gm"),
    C_ptr: pto.ptr(pto.f32, "gm"),
):
    c0 = pto.const(0)
    c1 = pto.const(1)
    c_rows = pto.const(ROWS)
    c_cols = pto.const(COLS)
    c_elems = pto.const(ROWS * COLS)

    shape = [c1, c1, c1, c_rows, c_cols]
    strides = [c_elems, c_elems, c_elems, c_cols, c1]
    off = [c0, c0, c0, c0, c0]

    a_view = pto.make_tensor_view(A_ptr, shape=shape, strides=strides)
    b_view = pto.make_tensor_view(B_ptr, shape=shape, strides=strides)
    c_view = pto.make_tensor_view(C_ptr, shape=shape, strides=strides)

    a_part = pto.partition_view(a_view, offsets=off, sizes=shape)
    b_part = pto.partition_view(b_view, offsets=off, sizes=shape)
    c_part = pto.partition_view(c_view, offsets=off, sizes=shape)

    a_tile = pto.alloc_tile(shape=[ROWS, COLS], dtype=pto.float32)
    b_tile = pto.alloc_tile(shape=[ROWS, COLS], dtype=pto.float32)
    c_tile = pto.alloc_tile(shape=[ROWS, COLS], dtype=pto.float32)

    pto.tile.load(a_part, a_tile)
    pto.tile.load(b_part, b_tile)
    pto.tile.add(a_tile, b_tile, c_tile)
    pto.tile.store(c_tile, c_part)


def run_on_device(device_index: str) -> None:
    """Launch on the configured NPU and check against numpy. Real card required.

    The device index is host configuration, not a code constant: pass
    --device N or set ASCEND_DEVICE_ID. (With ASCEND_RT_VISIBLE_DEVICES set,
    indices are logical, following that list.)
    """
    import torch
    import torch_npu  # noqa: F401

    device = f"npu:{device_index}"
    torch.npu.config.allow_internal_format = False
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(device)

    rng = np.random.RandomState(0)
    x = rng.randint(1, 10, size=(ROWS, COLS)).astype(np.float32)
    y = rng.randint(1, 10, size=(ROWS, COLS)).astype(np.float32)

    a = torch.from_numpy(x).to(device)
    b = torch.from_numpy(y).to(device)
    c = torch.empty((ROWS, COLS), dtype=torch.float32, device=device)
    stream = torch.npu.current_stream()._as_parameter_  # noqa: SLF001

    compiled = TADD_f32_32x32.compile()
    compiled[1, stream](a.data_ptr(), b.data_ptr(), c.data_ptr())
    torch.npu.synchronize()

    torch.testing.assert_close(x + y, c.cpu().numpy(), rtol=1e-6, atol=1e-6)
    print(f"PASS TADD_f32_32x32 ({device})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="launch on device (needs a card)")
    ap.add_argument(
        "--device",
        default=os.environ.get("ASCEND_DEVICE_ID", "0"),
        help="NPU device index (default: $ASCEND_DEVICE_ID or 0)",
    )
    args = ap.parse_args()
    if args.run:
        run_on_device(args.device)
    else:
        print(TADD_f32_32x32.mlir_text())
