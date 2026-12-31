"""Read-only check on one Linux GPU server. Run with python3 check_cuda_p2p.py.
No framework, GPU allocations, driver changes or network connections required.
Run inside the intended training environment, with all physical GPUs visible.
"""

import ctypes as C
import os
import subprocess
import sys


def capabilities(driver):
    def query(symbol, *args):
        rc = getattr(driver, symbol)(*args)
        if rc:
            raise RuntimeError(f"{symbol} failed with CUDA error {rc}")

    query("cuInit", 0)
    n = C.c_int()
    query("cuDeviceGetCount", C.byref(n))
    if n.value < 2:
        raise RuntimeError(f"Only {n.value} visible GPU(s). Check GPU visibility.")
    devices = []
    for i in range(n.value):
        dev = C.c_int()
        name = C.create_string_buffer(256)
        bus = C.create_string_buffer(40)
        query("cuDeviceGet", C.byref(dev), i)
        query("cuDeviceGetName", name, len(name), dev.value)
        query("cuDeviceGetPCIBusId", bus, len(bus), dev.value)
        devices.append(dev.value)
        print(f"CUDA {i}: {name.value.decode()}  PCI {bus.value.decode()}")
    matrix = []
    for a in devices:
        row = []
        for b in devices:
            if a == b:
                row.append(None)
                continue
            flag = C.c_int()
            query("cuDeviceCanAccessPeer", C.byref(flag), a, b)
            row.append(bool(flag.value))
        matrix.append(row)
    return matrix


def report(matrix):
    n = len(matrix)
    print("\nCUDA peer access (row accesses column, Y = yes, N = no)")
    print("     " + "".join(f"{i:>4}" for i in range(n)))
    for i, row in enumerate(matrix):
        print(
            f"{i:>4} "
            + "".join({True: "   Y", False: "   N", None: "   -"}[v] for v in row)
        )
    good = sum(x is True for row in matrix for x in row)
    pairs = sum(matrix[i][j] and matrix[j][i] for i in range(n) for j in range(i))
    print(f"Accessible directions: {good}/{n*(n-1)}")
    print(f"Bidirectional pairs: {pairs}/{n*(n-1)//2}")
    print(
        "This checks capability. Use the transport matrices below to distinguish PCIe and NVLink."
    )
    print("CUDA indices may differ from nvidia-smi indices. Match PCI bus IDs.")


def main():
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"))
    error = 0
    try:
        report(capabilities(C.CDLL("libcuda.so.1")))
    except (OSError, AttributeError, RuntimeError) as e:
        print("CUDA capability unknown:", e)
        error = 1
    for args in [
        ["--query-gpu=index,pci.bus_id,name,driver_version", "--format=csv"],
        ["topo", "-m"],
        ["topo", "-p2p", "p"],
        ["topo", "-p2p", "n"],
        ["topo", "-p2p", "r"],
        ["topo", "-p2p", "w"],
    ]:
        print("\n$ nvidia-smi", *args, flush=True)
        try:
            result = subprocess.run(["nvidia-smi", *args], timeout=20)
            if result.returncode:
                print("Query unavailable. Do not interpret as P2P disabled.")
        except (OSError, subprocess.TimeoutExpired) as e:
            print("Query unavailable:", e)
            if isinstance(e, FileNotFoundError):
                break
    return error


if __name__ == "__main__":
    sys.exit(main())
