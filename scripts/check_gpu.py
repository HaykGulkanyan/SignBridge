"""FIRST setup step: verify PyTorch sees the RTX 5060 and can compute on it.

Run this before anything else:
    python scripts\\check_gpu.py

It checks that (1) torch imports, (2) CUDA is available, (3) the GPU is usable
by actually multiplying two matrices on it. If the wrong PyTorch build is
installed (default PyPI wheel instead of the cu128 index build), step 3 fails
with "no kernel image is available for execution on the device" — the fix is
printed below and in the README troubleshooting section.
"""
from __future__ import annotations

import sys11


def main() -> int:
    try:
        import torch
    except ImportError as exc:
        print(f"[FAIL] PyTorch is not installed: {exc}")
        print("Fix:   pip install torch --index-url https://download.pytorch.org/whl/cu128")
        return 1

    print(f"[OK]   torch {torch.__version__} imported")
    print(f"       built with CUDA: {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("[FAIL] torch.cuda.is_available() is False — PyTorch cannot see a GPU.")
        print("       Likely causes:")
        print("       - CPU-only PyTorch build installed (check: torch.version.cuda above is None)")
        print("       - NVIDIA driver missing/outdated (run nvidia-smi in PowerShell)")
        print("Fix:   pip uninstall torch -y")
        print("       pip install torch --index-url https://download.pytorch.org/whl/cu128")
        return 1

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"[OK]   CUDA device 0: {name} (compute capability sm_{cap[0]}{cap[1]})")

    try:
        # The real test: run a small tensor op ON the GPU. A wrong build can
        # still report is_available()==True yet fail here on sm_120.
        a = torch.randn(256, 256, device="cuda")
        b = torch.randn(256, 256, device="cuda")
        c = (a @ b).sum()
        torch.cuda.synchronize()
        print(f"[OK]   GPU matmul succeeded (checksum {c.item():.4f})")
    except RuntimeError as exc:
        print(f"[FAIL] GPU tensor op failed: {exc}")
        if "no kernel image" in str(exc).lower():
            print()
            print("       This is the sm_120 mismatch: the installed PyTorch wheel has no")
            print("       kernels for Blackwell GPUs (RTX 5060). You must use the cu128 build:")
            print("       pip uninstall torch -y")
            print("       pip install torch --index-url https://download.pytorch.org/whl/cu128")
        return 1

    print()
    print("All GPU checks passed — you can proceed with the pipeline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
