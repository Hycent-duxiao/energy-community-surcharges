"""scripts/closed_loop_batch.py with the capped pools solved in C (pools.c): same numbers. Usage: as closed_loop_batch.py.
POOLS_SO: the compiled library; by default experiments/pools.so, compiled with cc when it is missing."""
import ctypes, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), d) for d in ("scripts", "src")]
from ctraj.method import structure
SO = os.environ.get("POOLS_SO") or os.path.join(HERE, "pools.so")
if not os.path.exists(SO):
    import subprocess
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", "-ffp-contract=off", "-o", f"{SO}.{os.getpid()}", os.path.join(HERE, "pools.c"), "-lm"], check=True)
    os.replace(f"{SO}.{os.getpid()}", SO)      # complete before any other process sees it
lib = ctypes.CDLL(SO); P = np.ctypeslib.ndpointer(np.float64, flags="C")
lib.newton_pools.argtypes = [ctypes.c_long, ctypes.c_long, P, P, P, P, P]
lib.newton_pools_columns.argtypes = lib.newton_pools.argtypes + [P, P, P, np.ctypeslib.ndpointer(np.int8, flags="C"), ctypes.c_int]
AFTER = 0
numpy_pools = structure._newton_pools
def newton_pools(cap, slope, gap, budget):
    rows = [v.flags.c_contiguous for v in (cap, slope, gap)]
    if not all(rows):                 # numpy adds in the order the values are stored in
        if any(rows) or not all(v.flags.f_contiguous for v in (cap, slope, gap)):
            return numpy_pools(cap, slope, gap, budget)
        N = len(budget)
        a = [np.ascontiguousarray(v, dtype=np.float64) for v in (cap, slope, gap, budget)]
        out = np.empty(a[2].shape)
        if lib.newton_pools_columns(*a[2].shape, *a, out, np.empty(N), np.empty(N), np.empty(N), np.empty(N, np.int8), AFTER): raise RuntimeError("newton_pools")
        return out
    a = [np.ascontiguousarray(v, dtype=np.float64) for v in (cap, slope, gap, budget)]
    out = np.empty(a[2].shape)
    if lib.newton_pools(*a[2].shape, *a, out): raise RuntimeError("newton_pools")
    return out
structure._newton_pools = newton_pools
import closed_loop_batch as C
if __name__ == "__main__":
    C.main()
