"""Runtime backend dispatcher & on-demand C+OpenMP / CUDA+cuFFT compiler for surfNturf.

Architecture:
  - ``"python"``: Portable pure-Python (`numpy` + `scipy` + `gemmi`) reference implementation.
    Always available with zero compiler or GPU requirements.
  - ``"omp"`` (alias ``"c"``): C99 + OpenMP shared library (`surfnturf/_csrc/accel_omp.c`)
    compiled on demand via `gcc`/`clang` and bound via `ctypes` (works inside `phenix.python`).
  - ``"cuda"`` (alias ``"gpu"``): IEEE-754 float64 CUDA + `cuFFT` shared library
    (`surfnturf/_csrc/accel_cuda.cu`) compiled on demand via `nvcc` and bound via `ctypes`
    (zero `torch`/`cupy` dependency; works directly inside `phenix.python`).
  - ``"auto"`` (default, or controlled via `SURFNTURF_BACKEND`): Selects `"cuda"` when a CUDA
    GPU and `nvcc` are available, else `"omp"` when a C compiler is available, else `"python"`.
"""

from contextlib import contextmanager
import ctypes
from ctypes import c_char_p, c_double, c_float, c_int, c_int32, c_int64, c_void_p, POINTER
import glob
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import weakref
import numpy as np

_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_csrc")
_OMP_SRC = os.path.join(_CSRC_DIR, "accel_omp.c")
_CUDA_SRC = os.path.join(_CSRC_DIR, "accel_cuda.cu")

MAX_ACCEL_TYPES = 32

_BACKEND_ALIASES = {
    "auto": "auto",
    "python": "python",
    "py": "python",
    "ref": "python",
    "reference": "python",
    "omp": "omp",
    "c": "omp",
    "openmp": "omp",
    "cuda": "cuda",
    "gpu": "cuda",
}


def parse_omp_threads(default: int = 4, cap: int = 8) -> int:
    """Parse `OMP_NUM_THREADS` safely (including nested `'4,2'` syntax) into `[1, cap]`."""
    raw = os.environ.get("OMP_NUM_THREADS", "").strip()
    if not raw:
        return max(1, min(int(cap), int(default)))
    head = raw.split(",")[0].strip()
    try:
        val = int(head)
    except ValueError:
        val = int(default)
    if val < 1:
        val = 1
    return min(int(cap), val)


def _normalize_backend_name(mode: str) -> str:
    key = str(mode).strip().lower()
    if not key:
        return "auto"
    if key not in _BACKEND_ALIASES:
        raise ValueError(
            f"Unknown surfNturf backend {mode!r}; choose from 'auto', 'python', 'omp', or 'cuda'."
        )
    return _BACKEND_ALIASES[key]


_REQUESTED_BACKEND = _normalize_backend_name(os.environ.get("SURFNTURF_BACKEND", "auto"))

_OMP_LIB = None
_OMP_LOAD_ERR = None
_OMP_LIB_PATH = None
_OMP_CC_USED = None
_OMP_FLAGS_USED = None

_CUDA_LIB = None
_CUDA_LOAD_ERR = None
_CUDA_LIB_PATH = None
_CUDA_NVCC_USED = None


def _cache_dir() -> str:
    env_d = os.environ.get("SURFNTURF_CACHE_DIR", "").strip()
    if env_d:
        candidates = [env_d]
    else:
        candidates = [
            os.path.join(os.path.expanduser("~"), ".cache", "surfnturf_accel"),
            os.path.join(tempfile.gettempdir(), f"surfnturf_accel_{os.getuid() if hasattr(os, 'getuid') else 'user'}"),
        ]
    for d in candidates:
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            continue
    d = tempfile.mkdtemp(prefix="surfnturf_accel_")
    return d


def _shared_ext() -> str:
    if sys.platform.startswith("win"):
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _discover_c_compiler():
    for env_var in ("SURFNTURF_CC", "CC"):
        val = os.environ.get(env_var, "").strip()
        if val:
            exe = shutil.which(val) or (val if os.path.isfile(val) and os.access(val, os.X_OK) else None)
            if exe:
                return exe
    if not sys.platform.startswith("win"):
        for dt_cc in (
            "/opt/rh/devtoolset-11/root/usr/bin/gcc",
            "/opt/rh/devtoolset-10/root/usr/bin/gcc",
            "/opt/rh/devtoolset-9/root/usr/bin/gcc",
            "/opt/rh/devtoolset-8/root/usr/bin/gcc",
            "/opt/rh/devtoolset-7/root/usr/bin/gcc",
        ):
            if os.path.isfile(dt_cc) and os.access(dt_cc, os.X_OK):
                return dt_cc
    for name in ("gcc", "clang", "cc"):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


def _nvcc_has_cufft_header(nvcc_bin: str) -> bool:
    """Return True if the CUDA toolkit root of `nvcc_bin` (or `/usr/include`) provides `cufft.h`."""
    tk_root = os.path.dirname(os.path.dirname(os.path.abspath(nvcc_bin)))
    if os.path.isfile(os.path.join(tk_root, "include", "cufft.h")):
        return True
    if glob.glob(os.path.join(tk_root, "targets", "*", "include", "cufft.h")):
        return True
    if not sys.platform.startswith("win") and os.path.isfile("/usr/include/cufft.h"):
        return True
    return False


def _discover_nvcc():
    env_nvcc = os.environ.get("SURFNTURF_NVCC", "").strip()
    if env_nvcc and os.path.isfile(env_nvcc) and os.access(env_nvcc, os.X_OK):
        return env_nvcc
    candidates = []
    for env_root in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_root, "").strip()
        if root:
            candidates.append(os.path.join(root, "bin", "nvcc.exe" if sys.platform.startswith("win") else "nvcc"))
    which_nv = shutil.which("nvcc")
    if which_nv:
        candidates.append(which_nv)
    if not sys.platform.startswith("win"):
        candidates.append("/usr/local/cuda/bin/nvcc")
        candidates.extend(sorted(glob.glob("/usr/local/cuda-*/bin/nvcc"), reverse=True))
    valid_exes = []
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK) and c not in valid_exes:
            valid_exes.append(c)
    # Prefer a complete CUDA toolkit providing cufft.h over stripped conda/phenix nvcc wrappers lacking cuFFT headers
    for c in valid_exes:
        if _nvcc_has_cufft_header(c):
            return c
    return valid_exes[0] if valid_exes else None


def _detect_gpu_archs():
    """Detect installed NVIDIA GPU compute capabilities via nvidia-smi (e.g. ['70'])."""
    env_arch = os.environ.get("SURFNTURF_CUDA_ARCH", "").strip()
    if env_arch:
        return [a.strip().replace(".", "") for a in env_arch.split(",") if a.strip()]
    smi = shutil.which("nvidia-smi") or ("/usr/bin/nvidia-smi" if os.path.isfile("/usr/bin/nvidia-smi") else None)
    if not smi:
        return []
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
        caps = []
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            s = line.strip().replace(".", "")
            if s.isdigit() and int(s) >= 60 and s not in caps:
                caps.append(s)
        return caps
    except Exception:
        return []


def _bind_omp_signatures(lib):
    p_f64 = POINTER(c_double)
    p_f32 = POINTER(c_float)
    p_i32 = POINTER(c_int32)

    lib.snf_omp_is_openmp.argtypes = []
    lib.snf_omp_is_openmp.restype = c_int

    lib.snf_omp_get_max_threads.argtypes = []
    lib.snf_omp_get_max_threads.restype = c_int

    lib.snf_omp_asu_to_full.argtypes = [p_f64, p_i32, p_f64, c_int64]
    lib.snf_omp_asu_to_full.restype = None

    lib.snf_omp_asu_to_full_scaled.argtypes = [p_f64, c_double, p_i32, p_f64, c_int64]
    lib.snf_omp_asu_to_full_scaled.restype = None

    lib.snf_omp_full_to_asu_grad.argtypes = [p_f64, p_i32, p_i32, p_f64, c_int64]
    lib.snf_omp_full_to_asu_grad.restype = None

    lib.snf_omp_full_to_asu_mean.argtypes = [p_f64, p_i32, p_i32, p_f64, p_f64, c_int64]
    lib.snf_omp_full_to_asu_mean.restype = None

    lib.snf_omp_eval_pmf_tensors.argtypes = [
        p_f64, c_int64, p_f64, p_i32, c_int64, c_int, c_int, p_f32, p_f32, p_f32
    ]
    lib.snf_omp_eval_pmf_tensors.restype = c_int

    lib.snf_omp_eval_pmf_direct.argtypes = [
        p_f64, c_int64, p_f64, p_i32, c_int64, c_int, c_int, p_f64, p_f64, p_f64, p_f64, p_f64
    ]
    lib.snf_omp_eval_pmf_direct.restype = c_int

    lib.snf_omp_eval_cage_pin_additive.argtypes = [
        p_f64, c_int64, p_f64, p_i32, p_f64, c_int64, c_int, p_f64
    ]
    lib.snf_omp_eval_cage_pin_additive.restype = c_int

    lib.snf_omp_eval_epol_additive.argtypes = [
        p_f64, c_int64, p_f64, p_i32, p_f64, c_int64, p_f64
    ]
    lib.snf_omp_eval_epol_additive.restype = c_int

    lib.snf_omp_eval_sol_hb.argtypes = [p_f64, c_int64, p_f64, c_int64, c_double, p_f64]
    lib.snf_omp_eval_sol_hb.restype = c_int

    lib.snf_omp_eval_mobility.argtypes = [
        p_f64, c_int64, p_f64, p_f64, p_i32, c_int64, c_double, p_f64, p_f64, p_f64, p_f64
    ]
    lib.snf_omp_eval_mobility.restype = c_int

    lib.snf_omp_multib_scatter_fwd.argtypes = [
        p_f64, p_f64, p_f64, p_f64, c_int, c_int64,
        c_double, c_double, c_double, c_double, c_double,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_i32,
    ]
    lib.snf_omp_multib_scatter_fwd.restype = None

    lib.snf_omp_multib_gather_bwd.argtypes = [
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        c_int, c_int64, c_double, c_double,
        p_f64, p_f64, p_f64,
    ]
    lib.snf_omp_multib_gather_bwd.restype = None

    lib.snf_omp_local_asu_dense.argtypes = [
        p_f64, c_int64, p_i32, c_int, c_int, c_int,
        p_f64, p_f64, p_f64, p_i32, c_int64, c_int, c_int,
        p_f64, p_f64, p_f64, p_i32, p_i32,
    ]
    lib.snf_omp_local_asu_dense.restype = c_int64

    lib.snf_omp_calc_fcalc.argtypes = [
        p_f64, p_f64, c_int64, p_f64, c_int, c_int,
        p_f64, p_i32, p_f64, p_f64, p_f64,
    ]
    lib.snf_omp_calc_fcalc.restype = None

    lib.snf_omp_tet_oz_fwd.argtypes = [
        p_f64, c_int64, c_double, c_double, c_double, c_double, p_f64, p_f64
    ]
    lib.snf_omp_tet_oz_fwd.restype = None

    lib.snf_omp_tet_oz_bwd.argtypes = [
        p_f64, p_f64, p_f64, c_int64, c_double, c_double, c_double, p_f64, p_f64
    ]
    lib.snf_omp_tet_oz_bwd.restype = None

    lib.snf_omp_oz_cond_open.argtypes = [p_f64, p_f64, c_int, c_int64, c_double, p_f64, p_f64]
    lib.snf_omp_oz_cond_open.restype = None

    lib.snf_omp_oz_activate_and_bar.argtypes = [
        p_f64, p_f64, p_f64, c_int, c_int64, c_int, c_double, c_double, p_f64, p_f64, p_f64
    ]
    lib.snf_omp_oz_activate_and_bar.restype = None

    lib.snf_omp_oz_bwd_act.argtypes = [
        p_f64, p_f64, p_f64, p_f64, c_int, c_int64, c_int, c_double, c_double, p_f64, p_f64, p_f64
    ]
    lib.snf_omp_oz_bwd_act.restype = c_double

    lib.snf_omp_gemv_f32_fwd.argtypes = [p_f32, p_f64, c_int64, c_int, c_int, p_f64]
    lib.snf_omp_gemv_f32_fwd.restype = None

    lib.snf_omp_gemv_f32_bwd.argtypes = [p_f64, p_f32, c_int64, c_int, c_int, p_f64]
    lib.snf_omp_gemv_f32_bwd.restype = None

    lib.snf_omp_gemv_f64_fwd.argtypes = [p_f64, p_f64, c_int64, c_int, c_int, p_f64]
    lib.snf_omp_gemv_f64_fwd.restype = None

    lib.snf_omp_gemv_f64_bwd.argtypes = [p_f64, p_f64, c_int64, c_int, c_int, p_f64]
    lib.snf_omp_gemv_f64_bwd.restype = None


def _bind_cuda_signatures(lib):
    p_f64 = POINTER(c_double)
    p_f32 = POINTER(c_float)
    p_i32 = POINTER(c_int32)
    p_i64 = POINTER(c_int64)

    lib.snf_cuda_device_count.argtypes = []
    lib.snf_cuda_device_count.restype = c_int

    lib.snf_cuda_device_info.argtypes = [c_char_p, c_int, POINTER(c_int), POINTER(c_int)]
    lib.snf_cuda_device_info.restype = c_int

    lib.snf_cuda_grid_create.argtypes = [
        c_int, c_int, c_int, c_int64,
        p_f64, p_i32, p_i64, p_i32, p_i32, p_f64,
        p_f64, p_f64, p_f64, p_f64, p_f64,
        c_double, c_double,
    ]
    lib.snf_cuda_grid_create.restype = c_void_p

    lib.snf_cuda_grid_destroy.argtypes = [c_void_p]
    lib.snf_cuda_grid_destroy.restype = None

    lib.snf_cuda_grid_upload_tet.argtypes = [
        c_void_p, p_f64, p_f64, p_f64, c_double, c_double, c_double
    ]
    lib.snf_cuda_grid_upload_tet.restype = c_int

    lib.snf_cuda_grid_upload_cav.argtypes = [c_void_p, p_f64, c_double]
    lib.snf_cuda_grid_upload_cav.restype = c_int

    lib.snf_cuda_asu_to_full.argtypes = [c_void_p, p_f64, p_f64]
    lib.snf_cuda_asu_to_full.restype = c_int

    lib.snf_cuda_full_to_asu_grad.argtypes = [c_void_p, p_f64, p_f64]
    lib.snf_cuda_full_to_asu_grad.restype = c_int

    lib.snf_cuda_full_to_asu_mean.argtypes = [c_void_p, p_f64, p_f64]
    lib.snf_cuda_full_to_asu_mean.restype = c_int

    lib.snf_cuda_smooth_asu.argtypes = [c_void_p, p_f64, c_double, c_int, p_f64]
    lib.snf_cuda_smooth_asu.restype = c_int

    lib.snf_cuda_blur_single_b_fwd.argtypes = [c_void_p, p_f64, p_f64, c_double, p_f64, p_f64]
    lib.snf_cuda_blur_single_b_fwd.restype = c_int

    lib.snf_cuda_eval_pmf_tensors.argtypes = [
        c_void_p, p_f64, p_i32, c_int64, c_int, c_int, p_f32, p_f32, p_f32
    ]
    lib.snf_cuda_eval_pmf_tensors.restype = c_int

    lib.snf_cuda_eval_pmf_direct.argtypes = [
        c_void_p, p_f64, p_i32, c_int64, c_int, c_int, p_f64, p_f64, p_f64, p_f64, p_f64
    ]
    lib.snf_cuda_eval_pmf_direct.restype = c_int

    lib.snf_cuda_eval_cage_pin_additive.argtypes = [
        c_void_p, p_f64, p_i32, p_f64, c_int64, c_int, p_f64
    ]
    lib.snf_cuda_eval_cage_pin_additive.restype = c_int

    lib.snf_cuda_eval_epol_additive.argtypes = [
        c_void_p, p_f64, p_i32, p_f64, c_int64, p_f64
    ]
    lib.snf_cuda_eval_epol_additive.restype = c_int

    lib.snf_cuda_eval_sol_hb.argtypes = [c_void_p, p_f64, c_int64, c_double, p_f64]
    lib.snf_cuda_eval_sol_hb.restype = c_int

    lib.snf_cuda_eval_mobility.argtypes = [
        c_void_p, p_f64, p_f64, p_i32, c_int64, c_double, p_f64, p_f64, p_f64, p_f64
    ]
    lib.snf_cuda_eval_mobility.restype = c_int

    lib.snf_cuda_oz_pauli_forward.argtypes = [
        c_void_p, c_int, p_f64, p_f64,
        c_int, c_double,
        c_int, c_int, c_int, p_f64,
        c_int, p_f64, p_f64,
        c_int, c_int, c_int, c_int,
        p_f64, p_f64, POINTER(c_void_p),
    ]
    lib.snf_cuda_oz_pauli_forward.restype = c_int

    lib.snf_cuda_oz_pauli_backward.argtypes = [
        c_void_p, c_void_p, p_f64, p_f64, p_f64, p_f64, p_f64
    ]
    lib.snf_cuda_oz_pauli_backward.restype = c_int

    lib.snf_cuda_oz_tape_destroy.argtypes = [c_void_p]
    lib.snf_cuda_oz_tape_destroy.restype = None

    lib.snf_cuda_multib_forward.argtypes = [
        c_void_p, c_int, p_f64, p_f64, p_f64, p_f64,
        c_double, c_double, c_double, c_double, c_double, c_double, c_double,
        c_int, p_f64, p_f64, POINTER(c_void_p),
    ]
    lib.snf_cuda_multib_forward.restype = c_int

    lib.snf_cuda_multib_backward.argtypes = [
        c_void_p, c_void_p, p_f64, c_double, c_double,
        p_f64, p_f64, p_f64, p_f64,
    ]
    lib.snf_cuda_multib_backward.restype = c_int

    lib.snf_cuda_multib_tape_destroy.argtypes = [c_void_p]
    lib.snf_cuda_multib_tape_destroy.restype = None

    lib.snf_cuda_solv_to_fpart.argtypes = [
        c_void_p, p_f64, c_double, p_i64, c_int64, p_f64
    ]
    lib.snf_cuda_solv_to_fpart.restype = c_int

    lib.snf_cuda_solv_to_fpart_raw.argtypes = [
        c_int, c_int, c_int, p_f64, c_double, p_i64, c_int64, p_f64
    ]
    lib.snf_cuda_solv_to_fpart_raw.restype = c_int

    lib.snf_cuda_fpart_grad_to_asu.argtypes = [
        c_void_p, p_f64, p_i64, p_f64, c_int64, c_int, c_double, p_f64
    ]
    lib.snf_cuda_fpart_grad_to_asu.restype = c_int

    lib.snf_cuda_calc_fcalc.argtypes = [
        p_f64, p_f64, c_int64, p_f64, c_int, c_int,
        p_f64, p_i32, p_f64, p_f64, p_f64,
    ]
    lib.snf_cuda_calc_fcalc.restype = c_int


def ensure_omp_lib():
    """Compile (if needed) and load `_accel_omp` shared library with real OpenMP enabled; returns CDLL or None."""
    global _OMP_LIB, _OMP_LOAD_ERR, _OMP_LIB_PATH, _OMP_CC_USED, _OMP_FLAGS_USED
    if _OMP_LIB is not None:
        return _OMP_LIB
    if _OMP_LOAD_ERR is not None:
        return None
    if not os.path.isfile(_OMP_SRC):
        _OMP_LOAD_ERR = f"Missing C source {_OMP_SRC}"
        return None

    cc = _discover_c_compiler()
    if cc is None:
        _OMP_LOAD_ERR = "No C compiler (gcc/clang) found in PATH"
        return None

    with open(_OMP_SRC, "rb") as f:
        src_bytes = f.read()

    ext = _shared_ext()
    if sys.platform.startswith("win"):
        flag_sets = [
            ["-std=gnu99", "-O3", "-fopenmp", "-shared"],
        ]
        tail_libs = []
    elif sys.platform == "darwin":
        flag_sets = [
            ["-std=gnu99", "-O3", "-fopenmp", "-shared", "-fPIC"],
            ["-std=gnu99", "-O3", "-Xpreprocessor", "-fopenmp", "-shared", "-fPIC"],
        ]
        tail_libs = [["-lm"], ["-lomp", "-lm"]]
    else:
        flag_sets = [
            ["-std=gnu99", "-O3", "-fopenmp", "-shared", "-fPIC"],
        ]
        tail_libs = [["-lm"]]

    last_err = ""
    for idx_f, flags in enumerate(flag_sets):
        tlibs = tail_libs[idx_f] if idx_f < len(tail_libs) else (tail_libs[0] if tail_libs else [])
        flag_sig = " ".join(flags + tlibs)
        key_str = f"omp_v2|{cc}|{flag_sig}|{platform.system()}|{platform.machine()}".encode("utf-8")
        digest = hashlib.sha256(src_bytes + key_str).hexdigest()[:16]
        out_so = os.path.join(_cache_dir(), f"_accel_omp_{digest}{ext}")

        if not os.path.isfile(out_so):
            tmp_so = f"{out_so}.tmp.{os.getpid()}"
            cmd = [cc] + flags + [_OMP_SRC] + tlibs + ["-o", tmp_so]
            try:
                proc = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False
                )
                if proc.returncode == 0 and os.path.isfile(tmp_so):
                    os.replace(tmp_so, out_so)
                else:
                    last_err = proc.stderr.decode("utf-8", errors="replace").strip()
                    continue
            except Exception as exc:
                last_err = str(exc)
                continue
            finally:
                if os.path.isfile(tmp_so):
                    try:
                        os.remove(tmp_so)
                    except OSError:
                        pass

        try:
            lib = ctypes.CDLL(out_so)
            _bind_omp_signatures(lib)
            if int(lib.snf_omp_is_openmp()) != 1:
                last_err = f"{out_so} loaded without _OPENMP active"
                continue
            _OMP_LIB = lib
            _OMP_LIB_PATH = out_so
            _OMP_CC_USED = cc
            _OMP_FLAGS_USED = flag_sig
            return _OMP_LIB
        except Exception as exc:
            last_err = f"Failed to load {out_so}: {exc}"

    _OMP_LOAD_ERR = f"Failed to build OpenMP library from {_OMP_SRC} with {cc}: {last_err}"
    return None


def ensure_cuda_lib():
    """Compile (if needed) and load `_accel_cuda` shared library when a CUDA GPU is present; returns CDLL or None."""
    global _CUDA_LIB, _CUDA_LOAD_ERR, _CUDA_LIB_PATH, _CUDA_NVCC_USED
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    if _CUDA_LOAD_ERR is not None:
        return None
    if not os.path.isfile(_CUDA_SRC):
        _CUDA_LOAD_ERR = f"Missing CUDA source {_CUDA_SRC}"
        return None

    archs = _detect_gpu_archs()
    if not archs:
        _CUDA_LOAD_ERR = "No NVIDIA CUDA GPU detected via nvidia-smi"
        return None

    nvcc = _discover_nvcc()
    if nvcc is None:
        _CUDA_LOAD_ERR = "nvcc not found in PATH or /usr/local/cuda*/bin"
        return None

    cuda_root = os.path.dirname(os.path.dirname(os.path.abspath(nvcc)))
    rpath_dirs = []
    for sub in ("lib64", os.path.join("targets", "x86_64-linux", "lib"), "lib"):
        cand = os.path.join(cuda_root, sub)
        if os.path.isdir(cand) and cand not in rpath_dirs:
            rpath_dirs.append(cand)

    with open(_CUDA_SRC, "rb") as f:
        src_bytes = f.read()

    arch_tag = ",".join(archs)
    key_str = f"cuda_v1|{nvcc}|{arch_tag}|{platform.system()}|{platform.machine()}".encode("utf-8")
    digest = hashlib.sha256(src_bytes + key_str).hexdigest()[:16]
    ext = _shared_ext()
    out_so = os.path.join(_cache_dir(), f"_accel_cuda_{digest}{ext}")

    if not os.path.isfile(out_so):
        tmp_so = f"{out_so}.tmp.{os.getpid()}"
        cmd = [nvcc, "-O3", "-shared"]
        if not sys.platform.startswith("win"):
            cmd.extend(["-Xcompiler", "-fPIC"])
        for cap in archs:
            cmd.extend(["-gencode", f"arch=compute_{cap},code=sm_{cap}"])
        highest = archs[-1]
        cmd.extend(["-gencode", f"arch=compute_{highest},code=compute_{highest}"])
        for rp in rpath_dirs:
            cmd.extend(["-Xlinker", f"-rpath,{rp}"])
        cmd.extend([_CUDA_SRC, "-lcufft", "-lcudart", "-o", tmp_so])

        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, check=False
            )
            if proc.returncode == 0 and os.path.isfile(tmp_so):
                os.replace(tmp_so, out_so)
            else:
                err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                _CUDA_LOAD_ERR = f"Failed to compile {_CUDA_SRC} with {nvcc}: {err_txt}"
                return None
        except Exception as exc:
            _CUDA_LOAD_ERR = f"Exception compiling {_CUDA_SRC}: {exc}"
            return None
        finally:
            if os.path.isfile(tmp_so):
                try:
                    os.remove(tmp_so)
                except OSError:
                    pass

    try:
        lib = ctypes.CDLL(out_so)
        _bind_cuda_signatures(lib)
        ndev = int(lib.snf_cuda_device_count())
        if ndev <= 0:
            _CUDA_LOAD_ERR = "CUDA runtime loaded but cudaGetDeviceCount() returned 0"
            return None
        _CUDA_LIB = lib
        _CUDA_LIB_PATH = out_so
        _CUDA_NVCC_USED = nvcc
        return _CUDA_LIB
    except Exception as exc:
        _CUDA_LOAD_ERR = f"Failed to load {out_so}: {exc}"
        return None


def available_backends():
    """Return tuple of available backend names on the current machine (always includes 'python')."""
    avail = ["python"]
    if ensure_omp_lib() is not None:
        avail.append("omp")
    if ensure_cuda_lib() is not None:
        avail.append("cuda")
    return tuple(avail)


def get_backend() -> str:
    """Return active resolved backend: ``'python'``, ``'omp'``, or ``'cuda'``."""
    req = _REQUESTED_BACKEND
    if req == "python":
        return "python"
    if req == "omp":
        if ensure_omp_lib() is None:
            raise RuntimeError(f"surfNturf backend 'omp' requested, but C+OpenMP is unavailable: {_OMP_LOAD_ERR}")
        return "omp"
    if req == "cuda":
        if ensure_cuda_lib() is None:
            raise RuntimeError(f"surfNturf backend 'cuda' requested, but CUDA is unavailable: {_CUDA_LOAD_ERR}")
        return "cuda"
    # req == "auto"
    if ensure_cuda_lib() is not None:
        return "cuda"
    if ensure_omp_lib() is not None:
        return "omp"
    return "python"


def set_backend(mode: str) -> str:
    """Set active surfNturf compute backend (`'auto'`, `'python'`, `'omp'`, or `'cuda'`) and return resolved backend."""
    global _REQUESTED_BACKEND
    norm = _normalize_backend_name(mode)
    if norm == "omp" and ensure_omp_lib() is None:
        raise RuntimeError(f"Cannot enable 'omp' backend: {_OMP_LOAD_ERR}")
    if norm == "cuda" and ensure_cuda_lib() is None:
        raise RuntimeError(f"Cannot enable 'cuda' backend: {_CUDA_LOAD_ERR}")
    _REQUESTED_BACKEND = norm
    return get_backend()


@contextmanager
def use_backend(mode: str):
    """Context manager temporarily switching the surfNturf compute backend."""
    global _REQUESTED_BACKEND
    prev = _REQUESTED_BACKEND
    set_backend(mode)
    try:
        yield get_backend()
    finally:
        _REQUESTED_BACKEND = prev


def backend_info() -> dict:
    """Return diagnostic dictionary describing available & active surfNturf backends."""
    active = get_backend()
    info = {
        "requested": _REQUESTED_BACKEND,
        "active": active,
        "available": list(available_backends()),
        "omp": {
            "available": _OMP_LIB is not None,
            "openmp_enabled": bool(_OMP_LIB is not None and int(_OMP_LIB.snf_omp_is_openmp()) == 1),
            "compiler": _OMP_CC_USED,
            "flags": _OMP_FLAGS_USED,
            "lib_path": _OMP_LIB_PATH,
            "max_threads": int(_OMP_LIB.snf_omp_get_max_threads()) if _OMP_LIB is not None else 0,
            "error": _OMP_LOAD_ERR,
        },
        "cuda": {
            "available": _CUDA_LIB is not None,
            "nvcc": _CUDA_NVCC_USED,
            "lib_path": _CUDA_LIB_PATH,
            "device_count": 0,
            "device_name": None,
            "compute_capability": None,
            "error": _CUDA_LOAD_ERR,
        },
    }
    if _CUDA_LIB is not None:
        nd = int(_CUDA_LIB.snf_cuda_device_count())
        buf = ctypes.create_string_buffer(256)
        maj = c_int(0)
        minr = c_int(0)
        _CUDA_LIB.snf_cuda_device_info(buf, 256, ctypes.byref(maj), ctypes.byref(minr))
        info["cuda"]["device_count"] = nd
        info["cuda"]["device_name"] = buf.value.decode("utf-8", errors="replace")
        info["cuda"]["compute_capability"] = f"{maj.value}.{minr.value}"
    return info


# =========================================================================
# Pointer & ASUGrid Cache Helpers
# =========================================================================
def _ptr_f64(arr):
    if arr is None:
        return ctypes.cast(None, POINTER(c_double))
    return arr.ctypes.data_as(POINTER(c_double))


def _ptr_f32(arr):
    if arr is None:
        return ctypes.cast(None, POINTER(c_float))
    return arr.ctypes.data_as(POINTER(c_float))


def _ptr_i32(arr):
    if arr is None:
        return ctypes.cast(None, POINTER(c_int32))
    return arr.ctypes.data_as(POINTER(c_int32))


def _ptr_i64(arr):
    if arr is None:
        return ctypes.cast(None, POINTER(c_int64))
    return arr.ctypes.data_as(POINTER(c_int64))


def _as_c_f64(arr):
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_c_i32(arr):
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_c_i64(arr):
    return np.ascontiguousarray(arr, dtype=np.int64)


def _as_c_cplx_f64_view(arr_cplx):
    c = np.ascontiguousarray(arr_cplx, dtype=np.complex128)
    return c, c.view(np.float64)


def get_grid_host_tables(grid):
    """Lazily build and cache contiguous CSR orbit & representative lookup tables on `ASUGrid`."""
    tbl = getattr(grid, "_snf_host_tables", None)
    if tbl is not None:
        return tbl

    full_to_asu = _as_c_i32(grid.full_to_asu)
    asu_reps = _as_c_i64(grid.asu_reps)
    asu_xyz = _as_c_f64(grid.asu_xyz)
    orbit_mult = _as_c_f64(grid.orbit_mult)
    orbit_order = np.argsort(full_to_asu, kind="stable").astype(np.int32, copy=False)
    orbit_order = _as_c_i32(orbit_order)
    orbit_offsets = np.zeros(grid.n_asu + 1, dtype=np.int32)
    orbit_offsets[1:] = np.cumsum(orbit_mult.astype(np.int32))
    orbit_offsets = _as_c_i32(orbit_offsets)

    rep_of_voxel = np.full(grid.nvox, -1, dtype=np.int32)
    rep_of_voxel[asu_reps] = np.arange(grid.n_asu, dtype=np.int32)

    tbl = {
        "full_to_asu": full_to_asu,
        "asu_reps": asu_reps,
        "asu_xyz": asu_xyz,
        "orbit_mult": orbit_mult,
        "orbit_order": orbit_order,
        "orbit_offsets": orbit_offsets,
        "rep_of_voxel": rep_of_voxel,
        "F_mat": _as_c_f64(grid.F),
        "f_row_norms": _as_c_f64(grid.f_row_norms),
        "asu_to_slot": np.full(grid.n_asu, -1, dtype=np.int32),
        "touched_asu": np.empty(grid.n_asu, dtype=np.int32),
    }
    grid._snf_host_tables = tbl
    return tbl


def _destroy_cuda_ctx_cb(lib, ptr_val: int):
    if ptr_val:
        try:
            lib.snf_cuda_grid_destroy(c_void_p(ptr_val))
        except Exception:
            pass


def get_grid_cuda_ctx(grid, need_tet: bool = False, need_cav: bool = False):
    """Lazily upload static `ASUGrid` arrays & `cuFFT` handles to GPU, cleaned up when `grid` is GC'd."""
    lib = ensure_cuda_lib()
    if lib is None:
        raise RuntimeError(f"CUDA library not available: {_CUDA_LOAD_ERR}")

    info = getattr(grid, "_snf_cuda_ctx_info", None)
    if info is None:
        ht = get_grid_host_tables(grid)
        nu, nv, nw = grid.shape
        stol2 = _as_c_f64(grid.stol2)
        fw0 = _as_c_f64(grid.f_water_0)
        fh0 = _as_c_f64(grid.f_H_0)
        oz_k = _as_c_f64(np.real(grid.oz_kernels))
        oz_dc = _as_c_f64(grid.oz_dc)
        ctx_ptr = lib.snf_cuda_grid_create(
            int(nu), int(nv), int(nw), int(grid.n_asu),
            _ptr_f64(ht["asu_xyz"]),
            _ptr_i32(ht["full_to_asu"]),
            _ptr_i64(ht["asu_reps"]),
            _ptr_i32(ht["orbit_offsets"]),
            _ptr_i32(ht["orbit_order"]),
            _ptr_f64(ht["orbit_mult"]),
            _ptr_f64(stol2),
            _ptr_f64(fw0),
            _ptr_f64(fh0),
            _ptr_f64(oz_k),
            _ptr_f64(oz_dc),
            float(grid.cell.volume),
            float(grid.n_bulk),
        )
        if not ctx_ptr:
            raise RuntimeError("snf_cuda_grid_create failed (out of GPU memory or CUDA error)")
        fin = weakref.finalize(grid, _destroy_cuda_ctx_cb, lib, int(ctx_ptr))
        info = {"ptr": c_void_p(ctx_ptr), "tet": False, "cav": False, "finalizer": fin}
        grid._snf_cuda_ctx_info = info

    if need_tet and not info["tet"]:
        tk = grid.get_tet_kernels()
        _, k0_v = _as_c_cplx_f64_view(tk.K0)
        _, k1_v = _as_c_cplx_f64_view(tk.K1)
        _, k2_v = _as_c_cplx_f64_view(tk.K2)
        rc = lib.snf_cuda_grid_upload_tet(
            info["ptr"], _ptr_f64(k0_v), _ptr_f64(k1_v), _ptr_f64(k2_v),
            float(tk.A_frust_0), float(tk.T_coop_0), float(tk.sat_nc_0),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_grid_upload_tet failed with code {rc}")
        info["tet"] = True

    if need_cav and not info["cav"]:
        K_cav, _, n_cav_bulk = grid.get_cavity_kernel()
        _, kc_v = _as_c_cplx_f64_view(K_cav)
        rc = lib.snf_cuda_grid_upload_cav(info["ptr"], _ptr_f64(kc_v), float(n_cav_bulk))
        if rc != 0:
            raise RuntimeError(f"snf_cuda_grid_upload_cav failed with code {rc}")
        info["cav"] = True

    return lib, info["ptr"]


class _CudaTapeHandle:
    """RAII wrapper ensuring device-resident OZ or MultiB adjoint tapes are freed on pullback or GC."""

    def __init__(self, lib, destroy_fn_name: str, ptr_val: int):
        self._lib = lib
        self._destroy_fn = getattr(lib, destroy_fn_name)
        self.ptr = c_void_p(ptr_val)
        self._alive = bool(ptr_val)
        self._fin = weakref.finalize(self, _CudaTapeHandle._cleanup, self._destroy_fn, int(ptr_val))

    @staticmethod
    def _cleanup(destroy_fn, raw_ptr: int):
        if raw_ptr:
            try:
                destroy_fn(c_void_p(raw_ptr))
            except Exception:
                pass

    def release_after_use(self):
        if self._alive:
            self._alive = False
            self._fin()
            self.ptr = c_void_p(0)


# =========================================================================
# High-Level Accelerated Kernel Wrappers (OMP & CUDA)
# =========================================================================
def accel_asu_to_full_3d(grid, arr_asu, backend: str):
    a = _as_c_f64(arr_asu)
    out = np.empty(grid.shape, dtype=np.float64)
    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_asu_to_full(ctx, _ptr_f64(a), _ptr_f64(out))
        if rc != 0:
            raise RuntimeError(f"snf_cuda_asu_to_full failed ({rc})")
        return out
    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    lib.snf_omp_asu_to_full(_ptr_f64(a), _ptr_i32(ht["full_to_asu"]), _ptr_f64(out), int(grid.nvox))
    return out


def accel_full_3d_to_asu_grad(grid, grad_3d, backend: str):
    g = _as_c_f64(grad_3d)
    out = np.empty(grid.n_asu, dtype=np.float64)
    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_full_to_asu_grad(ctx, _ptr_f64(g), _ptr_f64(out))
        if rc != 0:
            raise RuntimeError(f"snf_cuda_full_to_asu_grad failed ({rc})")
        return out
    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    lib.snf_omp_full_to_asu_grad(
        _ptr_f64(g), _ptr_i32(ht["orbit_offsets"]), _ptr_i32(ht["orbit_order"]), _ptr_f64(out), int(grid.n_asu)
    )
    return out


def accel_full_3d_to_asu_mean(grid, arr_3d, backend: str):
    a = _as_c_f64(arr_3d)
    out = np.empty(grid.n_asu, dtype=np.float64)
    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_full_to_asu_mean(ctx, _ptr_f64(a), _ptr_f64(out))
        if rc != 0:
            raise RuntimeError(f"snf_cuda_full_to_asu_mean failed ({rc})")
        return out
    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    lib.snf_omp_full_to_asu_mean(
        _ptr_f64(a),
        _ptr_i32(ht["orbit_offsets"]),
        _ptr_i32(ht["orbit_order"]),
        _ptr_f64(ht["orbit_mult"]),
        _ptr_f64(out),
        int(grid.n_asu),
    )
    return out


def accel_eval_pmf_tensors(grid, sx, st, n_types: int, include_hpol: bool, backend: str):
    n_asu = grid.n_asu
    n_feat = int(n_types) * 14
    nhf = 27
    phi_o = np.empty((n_asu, n_feat), dtype=np.float32)
    phi_h = np.empty((n_asu, nhf), dtype=np.float32) if include_hpol else None
    steric_h = np.empty(n_asu, dtype=np.float32) if include_hpol else None

    sx_c = _as_c_f64(sx)
    st_c = _as_c_i32(st)
    n_at = int(len(st_c))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_eval_pmf_tensors(
            ctx, _ptr_f64(sx_c), _ptr_i32(st_c), n_at, int(n_types), int(bool(include_hpol)),
            _ptr_f32(phi_o), _ptr_f32(phi_h), _ptr_f32(steric_h),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_eval_pmf_tensors failed ({rc})")
        return phi_o, phi_h, steric_h

    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    rc = lib.snf_omp_eval_pmf_tensors(
        _ptr_f64(ht["asu_xyz"]), int(n_asu),
        _ptr_f64(sx_c), _ptr_i32(st_c), n_at, int(n_types), int(bool(include_hpol)),
        _ptr_f32(phi_o), _ptr_f32(phi_h), _ptr_f32(steric_h),
    )
    if rc != 0:
        raise RuntimeError(f"snf_omp_eval_pmf_tensors failed ({rc})")
    return phi_o, phi_h, steric_h


def accel_eval_pmf_direct(grid, sx, st, n_types: int, include_hpol: bool, w_pmf_pad, w_h_pad, backend: str):
    n_asu = grid.n_asu
    u_out = np.empty(n_asu, dtype=np.float64)
    lst_out = np.empty(n_asu, dtype=np.float64) if include_hpol else None
    rh_out = np.empty(n_asu, dtype=np.float64) if include_hpol else None

    sx_c = _as_c_f64(sx)
    st_c = _as_c_i32(st)
    wp_c = _as_c_f64(w_pmf_pad)
    wh_c = _as_c_f64(w_h_pad) if (include_hpol and w_h_pad is not None) else None
    n_at = int(len(st_c))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_eval_pmf_direct(
            ctx, _ptr_f64(sx_c), _ptr_i32(st_c), n_at, int(n_types), int(bool(include_hpol)),
            _ptr_f64(wp_c), _ptr_f64(wh_c),
            _ptr_f64(u_out), _ptr_f64(lst_out), _ptr_f64(rh_out),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_eval_pmf_direct failed ({rc})")
        return u_out, lst_out, rh_out

    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    rc = lib.snf_omp_eval_pmf_direct(
        _ptr_f64(ht["asu_xyz"]), int(n_asu),
        _ptr_f64(sx_c), _ptr_i32(st_c), n_at, int(n_types), int(bool(include_hpol)),
        _ptr_f64(wp_c), _ptr_f64(wh_c),
        _ptr_f64(u_out), _ptr_f64(lst_out), _ptr_f64(rh_out),
    )
    if rc != 0:
        raise RuntimeError(f"snf_omp_eval_pmf_direct failed ({rc})")
    return u_out, lst_out, rh_out


def accel_eval_cage_pin_additive(grid, sx, st, sd, two_type: bool, backend: str):
    n_asu = grid.n_asu
    out18 = np.empty((18, n_asu), dtype=np.float64)
    sx_c = _as_c_f64(sx)
    st_c = _as_c_i32(st)
    sd_c = _as_c_f64(sd)
    n_at = int(len(st_c))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_eval_cage_pin_additive(
            ctx, _ptr_f64(sx_c), _ptr_i32(st_c), _ptr_f64(sd_c), n_at, int(bool(two_type)), _ptr_f64(out18)
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_eval_cage_pin_additive failed ({rc})")
    else:
        lib = ensure_omp_lib()
        ht = get_grid_host_tables(grid)
        rc = lib.snf_omp_eval_cage_pin_additive(
            _ptr_f64(ht["asu_xyz"]), int(n_asu),
            _ptr_f64(sx_c), _ptr_i32(st_c), _ptr_f64(sd_c), n_at, int(bool(two_type)), _ptr_f64(out18),
        )
        if rc != 0:
            raise RuntimeError(f"snf_omp_eval_cage_pin_additive failed ({rc})")
    return tuple(out18[i] for i in range(18))


def accel_eval_epol_additive(grid, se, st_e, sq_e, backend: str):
    n_asu = grid.n_asu
    out5 = np.empty((5, n_asu), dtype=np.float64)
    se_c = _as_c_f64(se)
    st_c = _as_c_i32(st_e)
    sq_c = _as_c_f64(sq_e)
    n_at = int(len(st_c))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_eval_epol_additive(
            ctx, _ptr_f64(se_c), _ptr_i32(st_c), _ptr_f64(sq_c), n_at, _ptr_f64(out5)
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_eval_epol_additive failed ({rc})")
    else:
        lib = ensure_omp_lib()
        ht = get_grid_host_tables(grid)
        rc = lib.snf_omp_eval_epol_additive(
            _ptr_f64(ht["asu_xyz"]), int(n_asu),
            _ptr_f64(se_c), _ptr_i32(st_c), _ptr_f64(sq_c), n_at, _ptr_f64(out5),
        )
        if rc != 0:
            raise RuntimeError(f"snf_omp_eval_epol_additive failed ({rc})")
    return out5[0], out5[1], out5[2], out5[3], out5[4]


def accel_eval_sol_hb(grid, sp, vox_vol: float, backend: str):
    n_asu = grid.n_asu
    out = np.empty(n_asu, dtype=np.float64)
    sp_c = _as_c_f64(sp)
    n_pol = int(len(sp_c))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_eval_sol_hb(ctx, _ptr_f64(sp_c), n_pol, float(vox_vol), _ptr_f64(out))
        if rc != 0:
            raise RuntimeError(f"snf_cuda_eval_sol_hb failed ({rc})")
    else:
        lib = ensure_omp_lib()
        ht = get_grid_host_tables(grid)
        rc = lib.snf_omp_eval_sol_hb(
            _ptr_f64(ht["asu_xyz"]), int(n_asu), _ptr_f64(sp_c), n_pol, float(vox_vol), _ptr_f64(out)
        )
        if rc != 0:
            raise RuntimeError(f"snf_omp_eval_sol_hb failed ({rc})")
    return out


def accel_eval_mobility(grid, sx_hv, sb_hv, spol_hv, mean_b: float, backend: str):
    n_asu = grid.n_asu
    d_min = np.empty(n_asu, dtype=np.float64)
    b_prot = np.empty(n_asu, dtype=np.float64)
    b_tb32 = np.empty(n_asu, dtype=np.float64)
    n_teth = np.empty(n_asu, dtype=np.float64)

    sx_c = _as_c_f64(sx_hv)
    sb_c = _as_c_f64(sb_hv)
    sp_c = _as_c_i32(spol_hv)
    n_hv = int(len(sb_c))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_eval_mobility(
            ctx, _ptr_f64(sx_c), _ptr_f64(sb_c), _ptr_i32(sp_c), n_hv, float(mean_b),
            _ptr_f64(d_min), _ptr_f64(b_prot), _ptr_f64(b_tb32), _ptr_f64(n_teth),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_eval_mobility failed ({rc})")
    else:
        lib = ensure_omp_lib()
        ht = get_grid_host_tables(grid)
        rc = lib.snf_omp_eval_mobility(
            _ptr_f64(ht["asu_xyz"]), int(n_asu),
            _ptr_f64(sx_c), _ptr_f64(sb_c), _ptr_i32(sp_c), n_hv, float(mean_b),
            _ptr_f64(d_min), _ptr_f64(b_prot), _ptr_f64(b_tb32), _ptr_f64(n_teth),
        )
        if rc != 0:
            raise RuntimeError(f"snf_omp_eval_mobility failed ({rc})")
    return d_min, b_prot, b_tb32, n_teth


def accel_calc_fcalc(hkl, stol2, xr_all, ff_table, atom_elem, atom_biso, atom_occ, n_ops: int, backend: str):
    n_hkl = int(len(stol2))
    n_atoms = int(len(atom_occ))
    hkl_c = _as_c_f64(hkl)
    s2_c = _as_c_f64(stol2)
    xr_c = _as_c_f64(xr_all)
    ff_c = _as_c_f64(ff_table)
    el_c = _as_c_i32(atom_elem)
    bi_c = _as_c_f64(atom_biso)
    oc_c = _as_c_f64(atom_occ)
    out = np.empty(n_hkl, dtype=np.complex128)
    out_v = out.view(np.float64)

    if backend == "cuda":
        lib = ensure_cuda_lib()
        rc = lib.snf_cuda_calc_fcalc(
            _ptr_f64(hkl_c), _ptr_f64(s2_c), n_hkl,
            _ptr_f64(xr_c), n_atoms, int(n_ops),
            _ptr_f64(ff_c), _ptr_i32(el_c), _ptr_f64(bi_c), _ptr_f64(oc_c),
            _ptr_f64(out_v),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_calc_fcalc failed ({rc})")
        return out

    lib = ensure_omp_lib()
    lib.snf_omp_calc_fcalc(
        _ptr_f64(hkl_c), _ptr_f64(s2_c), n_hkl,
        _ptr_f64(xr_c), n_atoms, int(n_ops),
        _ptr_f64(ff_c), _ptr_i32(el_c), _ptr_f64(bi_c), _ptr_f64(oc_c),
        _ptr_f64(out_v),
    )
    return out


def accel_smooth_asu(grid, arr_asu, B_smooth: float, is_adjoint: bool, fft_workers: int, backend: str):
    """Accelerated SpatialSmoother3D forward (`is_adjoint=False`) and adjoint (`is_adjoint=True`)."""
    if backend == "cuda":
        a = _as_c_f64(arr_asu)
        out = np.empty(grid.n_asu, dtype=np.float64)
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_smooth_asu(ctx, _ptr_f64(a), float(B_smooth), int(bool(is_adjoint)), _ptr_f64(out))
        if rc != 0:
            raise RuntimeError(f"snf_cuda_smooth_asu failed ({rc})")
        return out

    from scipy import fft as sp_fft
    if is_adjoint:
        u_3d = accel_asu_to_full_3d(grid, np.asarray(arr_asu, dtype=np.float64) / grid.orbit_mult, "omp")
        G_k = np.exp(-float(B_smooth) * grid.stol2)
        v_3d = sp_fft.irfftn(
            G_k * sp_fft.rfftn(u_3d, axes=(0, 1, 2), workers=fft_workers),
            s=grid.shape, axes=(0, 1, 2), workers=fft_workers,
        )
        return v_3d.ravel()[grid.asu_reps] * grid.orbit_mult

    x_3d = accel_asu_to_full_3d(grid, arr_asu, "omp")
    G_k = np.exp(-float(B_smooth) * grid.stol2)
    y_3d = sp_fft.irfftn(
        G_k * sp_fft.rfftn(x_3d, axes=(0, 1, 2), workers=fft_workers),
        s=grid.shape, axes=(0, 1, 2), workers=fft_workers,
    )
    return y_3d.ravel()[grid.asu_reps]


def accel_blur_single_b_fwd(grid, gO_bar, gH_bar, B_map: float, fft_workers: int, backend: str):
    """Accelerated isotropic `B_map` IT92 water rendering returning `(rho_3d, g_hat_asu)`."""
    if backend == "cuda":
        go_c = _as_c_f64(gO_bar)
        gh_c = _as_c_f64(gH_bar) if gH_bar is not None else None
        rho_3d = np.empty(grid.shape, dtype=np.float64)
        ghat_asu = np.empty(grid.n_asu, dtype=np.float64)
        lib, ctx = get_grid_cuda_ctx(grid)
        rc = lib.snf_cuda_blur_single_b_fwd(
            ctx, _ptr_f64(go_c), _ptr_f64(gh_c), float(B_map), _ptr_f64(rho_3d), _ptr_f64(ghat_asu)
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_blur_single_b_fwd failed ({rc})")
        return rho_3d, ghat_asu

    from scipy import fft as sp_fft
    Kw, Kh = grid.water_kernel(B_map)
    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    gO_3d = np.empty(grid.shape, dtype=np.float64)
    lib.snf_omp_asu_to_full_scaled(
        _ptr_f64(_as_c_f64(gO_bar)), float(grid.n_bulk), _ptr_i32(ht["full_to_asu"]), _ptr_f64(gO_3d), int(grid.nvox)
    )
    F_elec = Kw * sp_fft.rfftn(gO_3d, axes=(0, 1, 2), workers=fft_workers)
    if gH_bar is not None:
        gH_3d = np.empty(grid.shape, dtype=np.float64)
        lib.snf_omp_asu_to_full_scaled(
            _ptr_f64(_as_c_f64(gH_bar)), float(grid.n_bulk), _ptr_i32(ht["full_to_asu"]), _ptr_f64(gH_3d), int(grid.nvox)
        )
        F_elec = F_elec + Kh * sp_fft.rfftn(gH_3d, axes=(0, 1, 2), workers=fft_workers)
    rho_3d = sp_fft.irfftn(F_elec, s=grid.shape, axes=(0, 1, 2), workers=fft_workers)
    ghat_asu = accel_full_3d_to_asu_mean(grid, rho_3d, "omp") / 0.3344
    return rho_3d, ghat_asu


def accel_solv_to_fpart(solv_3d, cell_volume: float, hkl, backend: str):
    """Accelerated `solv_to_fpart` on CUDA (`cuFFT Z2Z`) or OpenMP (`scipy.fft.ifftn` multi-worker)."""
    nu, nv, nw = solv_3d.shape
    hkl_i64 = _as_c_i64(hkl)
    n_hkl = int(len(hkl_i64))
    if n_hkl == 0:
        return np.zeros(0, dtype=np.complex128)

    if backend == "cuda":
        lib = ensure_cuda_lib()
        solv_c = _as_c_f64(solv_3d)
        out = np.empty(n_hkl, dtype=np.complex128)
        out_v = out.view(np.float64)
        rc = lib.snf_cuda_solv_to_fpart_raw(
            int(nu), int(nv), int(nw), _ptr_f64(solv_c), float(cell_volume),
            _ptr_i64(hkl_i64), n_hkl, _ptr_f64(out_v),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_solv_to_fpart_raw failed ({rc})")
        return out

    from scipy import fft as sp_fft
    w_fft = parse_omp_threads(default=4, cap=8)
    F_grid = sp_fft.ifftn(np.asarray(solv_3d, dtype=np.float64), axes=(0, 1, 2), workers=w_fft)
    out = float(cell_volume) * F_grid[hkl_i64[:, 0] % nu, hkl_i64[:, 1] % nv, hkl_i64[:, 2] % nw]
    in_nyq = (
        (hkl_i64[:, 0] >= -(nu // 2)) & (hkl_i64[:, 0] <= (nu - 1) // 2) &
        (hkl_i64[:, 1] >= -(nv // 2)) & (hkl_i64[:, 1] <= (nv - 1) // 2) &
        (hkl_i64[:, 2] >= -(nw // 2)) & (hkl_i64[:, 2] <= (nw - 1) // 2)
    )
    if not np.all(in_nyq):
        out = np.where(in_nyq, out, 0.0 + 0.0j)
    return out


def accel_fpart_grad_to_asu(grid, g_hat, hkl, dL_dFpart, clamp_nonneg: bool, rho_bulk: float, backend: str):
    """Accelerated `fpart_grad_to_asu` on CUDA (`cuFFT Z2Z`) or OpenMP (`scipy.fft.fftn` + OpenMP orbit sum)."""
    hkl_i64 = _as_c_i64(hkl)
    n_hkl = int(len(hkl_i64))
    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        gh_c = _as_c_f64(g_hat) if clamp_nonneg else None
        _, df_v = _as_c_cplx_f64_view(dL_dFpart)
        out = np.empty(grid.n_asu, dtype=np.float64)
        rc = lib.snf_cuda_fpart_grad_to_asu(
            ctx, _ptr_f64(gh_c), _ptr_i64(hkl_i64), _ptr_f64(df_v), n_hkl,
            int(bool(clamp_nonneg)), float(rho_bulk), _ptr_f64(out),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_fpart_grad_to_asu failed ({rc})")
        return out

    from scipy import fft as sp_fft
    w_fft = parse_omp_threads(default=4, cap=8)
    nu, nv, nw = grid.shape
    in_nyq = (
        (hkl_i64[:, 0] >= -(nu // 2)) & (hkl_i64[:, 0] <= (nu - 1) // 2) &
        (hkl_i64[:, 1] >= -(nv // 2)) & (hkl_i64[:, 1] <= (nv - 1) // 2) &
        (hkl_i64[:, 2] >= -(nw // 2)) & (hkl_i64[:, 2] <= (nw - 1) // 2)
    )
    Q = np.zeros((nu, nv, nw), dtype=np.complex128)
    dF = np.asarray(dL_dFpart, dtype=np.complex128)
    if not np.all(in_nyq):
        hkl_i64 = hkl_i64[in_nyq]
        dF = dF[in_nyq]
    np.add.at(Q, (hkl_i64[:, 0] % nu, hkl_i64[:, 1] % nv, hkl_i64[:, 2] % nw), dF)
    dL_dsolv_3d = (float(grid.cell.volume) / float(grid.nvox)) * np.real(
        sp_fft.fftn(Q, axes=(0, 1, 2), workers=w_fft)
    )
    if clamp_nonneg:
        rho_3d = accel_asu_to_full_3d(grid, g_hat, "omp") * float(rho_bulk)
        dL_drho_3d = np.where(rho_3d > 0.0, dL_dsolv_3d, 0.0)
    else:
        dL_drho_3d = dL_dsolv_3d
    return accel_full_3d_to_asu_grad(grid, dL_drho_3d, "omp") * float(rho_bulk)


def _cuda_pose_fhbs_view(grid, F_hbsol, m: int, need_tet: bool):
    if not need_tet or F_hbsol is None:
        return None
    from scipy import fft as sp_fft
    arr = np.asarray(F_hbsol)
    if np.iscomplexobj(arr):
        f_m = arr[m] if arr.ndim == 4 else arr
        return _as_c_cplx_f64_view(f_m)[1]
    s_m = arr[m] if arr.ndim == 2 else arr
    rho_m = accel_asu_to_full_3d(grid, s_m, "cuda")
    f_m = sp_fft.rfftn(rho_m, axes=(0, 1, 2), workers=parse_omp_threads(default=4, cap=8))
    return _as_c_cplx_f64_view(f_m)[1]


def _omp_oz_pauli_batch_fwd(spec, grid, U_batch: np.ndarray, logit_alpha, v_oz, w_tet,
                            F_hbsol, m_indices, need_grad: bool, fft_workers: int):
    """Accelerated OpenMP + batched PocketFFT pose-pure OZ/TetOZ/Pauli forward pass for `B` poses."""
    import math
    from scipy import fft as sp_fft
    from scipy.special import expit
    from .field import (
        OZ_DAMP, N_CAV_MAX, BETA_CAV, _COND_SIG_REF,
        softplus, _extract_pose_fhbs_batch,
    )

    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    B, n_asu = U_batch.shape
    nvox = grid.nvox
    alpha = float(expit(logit_alpha)) if spec.use_langmuir else 0.0
    z0 = float(logit_alpha) if spec.use_langmuir else 0.0
    mw_one = np.array([1.0], dtype=np.float64)

    use_cond = bool(getattr(spec, "use_cond_oz", False))
    u_c = _as_c_f64(U_batch)
    if use_cond:
        s_open = np.empty((B, n_asu), dtype=np.float64)
        f_eff = np.empty((B, n_asu), dtype=np.float64)
        for b in range(B):
            lib.snf_omp_oz_cond_open(
                _ptr_f64(u_c[b]), _ptr_f64(mw_one), 1, int(n_asu), float(_COND_SIG_REF),
                _ptr_f64(s_open[b]), _ptr_f64(f_eff[b]),
            )
    else:
        s_open = None
        f_eff = None

    g0_b = np.empty((B, n_asu), dtype=np.float64)
    g_dummy = np.empty(n_asu, dtype=np.float64)
    for b in range(B):
        lib.snf_omp_oz_activate_and_bar(
            _ptr_f64(u_c[b]), _ptr_f64(None), _ptr_f64(mw_one), 1, int(n_asu),
            int(bool(spec.use_langmuir)), float(z0), float(alpha),
            _ptr_f64(None), _ptr_f64(g0_b[b]), _ptr_f64(g_dummy),
        )
    g_cur = g0_b

    step_tape = []
    rho_sol_b = None
    if spec.use_oz:
        K_steps = max(1, int(spec.n_oz_steps))
        eta = 1.0 if K_steps == 1 else OZ_DAMP
        vox_mol = (float(grid.cell.volume) / float(nvox)) * float(grid.n_bulk)
        xi_bulk = math.log(2.0) / 4.0

        if spec.use_tet_oz:
            w_frust, w_tcoop, w_nc, raw_bsol = [float(x) for x in w_tet]
            beta_sol = float(softplus(raw_bsol, beta=1.0))
            tk = grid.get_tet_kernels()
            K_tet9 = getattr(tk, "_snf_K_tet9", None)
            if K_tet9 is None:
                K_tet9 = np.ascontiguousarray(np.concatenate([tk.K0[None], tk.K1, tk.K2], axis=0))
                tk._snf_K_tet9 = K_tet9
                tk._snf_K_tet9_conj = np.ascontiguousarray(np.conj(K_tet9))
            F_hbs_b, rho_sol_b = _extract_pose_fhbs_batch(grid, F_hbsol, m_indices, need_grad, fft_workers)
        else:
            w_frust = w_tcoop = w_nc = beta_sol = 0.0
            tk = None
            K_tet9 = None
            F_hbs_b = None

        c_bulk = 0.0
        if spec.zero_bulk_offset:
            c_bulk = xi_bulk * float(np.dot(v_oz, grid.oz_dc[:spec.n_oz]))
            if spec.use_tet_oz:
                c_bulk += w_frust * tk.A_frust_0 + w_tcoop * tk.T_coop_0 + w_nc * tk.sat_nc_0

        dU_cum = np.zeros((B, n_asu), dtype=np.float64)
        xi_3d = np.empty((B,) + grid.shape, dtype=np.float64)
        W_hat = np.tensordot(v_oz, grid.oz_kernels[:spec.n_oz], axes=(0, 0))
        for _s in range(K_steps):
            g_in = g_cur
            if use_cond:
                xi_asu = _as_c_f64(f_eff * softplus((g_in / f_eff) - 1.0, beta=4.0))
            else:
                xi_asu = _as_c_f64(softplus(g_in - 1.0, beta=4.0))
            for b in range(B):
                lib.snf_omp_asu_to_full(_ptr_f64(xi_asu[b]), _ptr_i32(ht["full_to_asu"]), _ptr_f64(xi_3d[b]), int(nvox))
            F_xi = sp_fft.rfftn(xi_3d, axes=(1, 2, 3), workers=fft_workers)
            dU_step_3d = np.ascontiguousarray(
                sp_fft.irfftn(W_hat[None, ...] * F_xi, s=grid.shape, axes=(1, 2, 3), workers=fft_workers),
                dtype=np.float64,
            )

            tet_cache = None
            if spec.use_tet_oz:
                F_hb = beta_sol * F_hbs_b + vox_mol * F_xi
                tet9_b = np.ascontiguousarray(
                    sp_fft.irfftn(K_tet9[None, ...] * F_hb[:, None, ...], s=grid.shape, axes=(2, 3, 4), workers=fft_workers),
                    dtype=np.float64,
                )
                cache4_b = np.empty((B, 4, nvox), dtype=np.float64) if need_grad else None
                for b in range(B):
                    lib.snf_omp_tet_oz_fwd(
                        _ptr_f64(tet9_b[b]), int(nvox),
                        float(w_frust), float(w_tcoop), float(w_nc),
                        float(c_bulk) if spec.zero_bulk_offset else 0.0,
                        _ptr_f64(dU_step_3d[b]),
                        _ptr_f64(cache4_b[b]) if need_grad else _ptr_f64(None),
                    )
                if need_grad:
                    tet_cache = (tet9_b, cache4_b)
            elif spec.zero_bulk_offset:
                dU_step_3d = dU_step_3d - c_bulk

            dU_step_asu = np.empty((B, n_asu), dtype=np.float64)
            for b in range(B):
                lib.snf_omp_full_to_asu_mean(
                    _ptr_f64(dU_step_3d[b]), _ptr_i32(ht["orbit_offsets"]), _ptr_i32(ht["orbit_order"]),
                    _ptr_f64(ht["orbit_mult"]), _ptr_f64(dU_step_asu[b]), int(n_asu),
                )
            dU_cum_next = _as_c_f64((1.0 - eta) * dU_cum + eta * dU_step_asu)
            U_tot_next = np.empty((B, n_asu), dtype=np.float64) if need_grad else None
            g_next = np.empty((B, n_asu), dtype=np.float64)
            for b in range(B):
                lib.snf_omp_oz_activate_and_bar(
                    _ptr_f64(u_c[b]), _ptr_f64(dU_cum_next[b]), _ptr_f64(mw_one), 1, int(n_asu),
                    int(bool(spec.use_langmuir)), float(z0), float(alpha),
                    _ptr_f64(U_tot_next[b]) if need_grad else _ptr_f64(None),
                    _ptr_f64(g_next[b]), _ptr_f64(g_dummy),
                )

            if need_grad:
                step_tape.append((g_in, F_xi, tet_cache, U_tot_next, g_next))

            dU_cum = dU_cum_next
            g_cur = g_next

    g_raw = g_cur
    cav_cache = None
    if spec.use_pauli_cap:
        K_cav, K_cav_conj, n_cav_bulk = grid.get_cavity_kernel()
        vox_mol = (float(grid.cell.volume) / float(nvox)) * float(grid.n_bulk)
        g_cav_in = _as_c_f64((g_raw / f_eff) if use_cond else g_raw)
        cav_in_3d = np.empty((B,) + grid.shape, dtype=np.float64)
        for b in range(B):
            lib.snf_omp_asu_to_full_scaled(
                _ptr_f64(g_cav_in[b]), float(vox_mol), _ptr_i32(ht["full_to_asu"]), _ptr_f64(cav_in_3d[b]), int(nvox)
            )
        n_cav_3d = _as_c_f64(sp_fft.irfftn(
            K_cav[None, ...] * sp_fft.rfftn(cav_in_3d, axes=(1, 2, 3), workers=fft_workers),
            s=grid.shape, axes=(1, 2, 3), workers=fft_workers,
        ))
        n_cav_asu = np.empty((B, n_asu), dtype=np.float64)
        for b in range(B):
            lib.snf_omp_full_to_asu_mean(
                _ptr_f64(n_cav_3d[b]), _ptr_i32(ht["orbit_offsets"]), _ptr_i32(ht["orbit_order"]),
                _ptr_f64(ht["orbit_mult"]), _ptr_f64(n_cav_asu[b]), int(n_asu),
            )
        c_cap_0 = float(softplus(n_cav_bulk - N_CAV_MAX, beta=BETA_CAV))
        D_cav = 1.0 + softplus(n_cav_asu - N_CAV_MAX, beta=BETA_CAV) - c_cap_0
        inv_D = 1.0 / D_cav
        gO_b = g_raw * inv_D
        if need_grad:
            cav_cache = (g_raw, n_cav_asu, inv_D, K_cav_conj, vox_mol)
    else:
        gO_b = g_raw

    cond_cache = (s_open, f_eff, g_raw) if (need_grad and use_cond) else None
    btape = (g0_b, alpha, step_tape, cav_cache, rho_sol_b, cond_cache) if need_grad else None
    return gO_b, btape


def _omp_oz_pauli_batch_bwd(spec, grid, U_batch: np.ndarray, v_oz, w_tet, btape, dL_dgO_b: np.ndarray, w_fft: int):
    """Exact reverse-mode pullback of `_omp_oz_pauli_batch_fwd` for `B` poses."""
    import math
    from scipy import fft as sp_fft
    from scipy.special import expit
    from .field import (
        OZ_DAMP, N_CAV_MAX, BETA_CAV, _COND_SIG_REF, _COND_W0,
        softplus,
    )

    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)
    g0_b, alpha, step_tape, cav_cache, rho_sol_b, cond_cache = btape
    B, n_asu = U_batch.shape
    nvox = grid.nvox

    use_cond = cond_cache is not None
    if use_cond:
        s_open, f_eff, g_raw_c = cond_cache
        dL_df_eff = np.zeros((B, n_asu), dtype=np.float64)
    else:
        s_open = f_eff = g_raw_c = dL_df_eff = None

    dL_dg_cur = _as_c_f64(dL_dgO_b)
    if spec.use_pauli_cap and cav_cache is not None:
        g_raw, n_cav_asu, inv_D, K_cav_conj, vox_mol_c = cav_cache
        dL_dgraw = dL_dg_cur * inv_D
        dL_dDcav = -(dL_dg_cur * g_raw) * (inv_D * inv_D)
        dL_dncav_asu = _as_c_f64(dL_dDcav * expit(BETA_CAV * (n_cav_asu - N_CAV_MAX)) / grid.orbit_mult[None, :])
        dL_dncav_3d = np.empty((B,) + grid.shape, dtype=np.float64)
        for b in range(B):
            lib.snf_omp_asu_to_full(
                _ptr_f64(dL_dncav_asu[b]), _ptr_i32(ht["full_to_asu"]), _ptr_f64(dL_dncav_3d[b]), int(nvox)
            )
        dL_dgraw_3d = _as_c_f64(vox_mol_c * sp_fft.irfftn(
            K_cav_conj[None, ...] * sp_fft.rfftn(dL_dncav_3d, axes=(1, 2, 3), workers=w_fft),
            s=grid.shape, axes=(1, 2, 3), workers=w_fft,
        ))
        dL_dgcav = np.empty((B, n_asu), dtype=np.float64)
        for b in range(B):
            lib.snf_omp_full_to_asu_grad(
                _ptr_f64(dL_dgraw_3d[b]), _ptr_i32(ht["orbit_offsets"]), _ptr_i32(ht["orbit_order"]),
                _ptr_f64(dL_dgcav[b]), int(n_asu),
            )
        if use_cond:
            dL_dgraw_add = dL_dgcav / f_eff
            dL_df_eff += -dL_dgcav * (g_raw_c / (f_eff * f_eff))
        else:
            dL_dgraw_add = dL_dgcav
        dL_dg_cur = _as_c_f64(dL_dgraw + dL_dgraw_add)

    dL_dUsol = np.zeros_like(U_batch, dtype=np.float64)
    grad_logit_alpha = 0.0
    grad_voz = np.zeros(spec.n_oz, dtype=np.float64)
    grad_wtet = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None

    if spec.use_oz:
        K_steps = len(step_tape)
        eta = 1.0 if K_steps == 1 else OZ_DAMP
        vox_mol = (float(grid.cell.volume) / float(nvox)) * float(grid.n_bulk)
        xi_bulk = math.log(2.0) / 4.0
        W_hat = np.tensordot(v_oz, grid.oz_kernels[:spec.n_oz], axes=(0, 0))

        if spec.use_tet_oz:
            w_frust, w_tcoop, w_nc, raw_bsol = [float(x) for x in w_tet]
            dsig_bsol = float(expit(raw_bsol))
            tk = grid.get_tet_kernels()
            K_tet9_conj = getattr(tk, "_snf_K_tet9_conj", None)
            if K_tet9_conj is None:
                K_tet9 = np.ascontiguousarray(np.concatenate([tk.K0[None], tk.K1, tk.K2], axis=0))
                tk._snf_K_tet9 = K_tet9
                K_tet9_conj = np.ascontiguousarray(np.conj(K_tet9))
                tk._snf_K_tet9_conj = K_tet9_conj
        else:
            w_frust = w_tcoop = w_nc = dsig_bsol = 0.0
            tk = None
            K_tet9_conj = None

        n2_g = int(grid.shape[2])
        w_rfft = np.full(n2_g // 2 + 1, 2.0 / float(nvox), dtype=np.float64)
        w_rfft[0] = 1.0 / float(nvox)
        if n2_g % 2 == 0:
            w_rfft[-1] = 1.0 / float(nvox)

        dL_ddU_cum_next = np.zeros((B, n_asu), dtype=np.float64)
        G3 = np.empty((B,) + grid.shape, dtype=np.float64)
        for s in range(K_steps - 1, -1, -1):
            g_in, F_xi, tet_cache, U_tot_s, g_m_s = step_tape[s]
            dL_dg_c = _as_c_f64(dL_dg_cur)
            gm_c = _as_c_f64(g_m_s)
            ut_c = _as_c_f64(U_tot_s)
            dL_ddU_step_asu = np.empty((B, n_asu), dtype=np.float64)
            dL_ddU_cum_prev = np.empty((B, n_asu), dtype=np.float64)
            for b in range(B):
                g_al_s = lib.snf_omp_oz_bwd_act(
                    _ptr_f64(dL_dg_c[b]), _ptr_f64(gm_c[b]), _ptr_f64(ut_c[b]), _ptr_f64(dL_ddU_cum_next[b]),
                    1, int(n_asu), int(bool(spec.use_langmuir)), float(alpha), float(eta),
                    _ptr_f64(dL_dUsol[b]), _ptr_f64(dL_ddU_step_asu[b]), _ptr_f64(dL_ddU_cum_prev[b]),
                )
                if spec.use_langmuir:
                    grad_logit_alpha += float(g_al_s)

            step_div = _as_c_f64(dL_ddU_step_asu / grid.orbit_mult[None, :])
            for b in range(B):
                lib.snf_omp_asu_to_full(_ptr_f64(step_div[b]), _ptr_i32(ht["full_to_asu"]), _ptr_f64(G3[b]), int(nvox))
            sum_G3 = float(np.sum(G3)) if spec.zero_bulk_offset else 0.0

            F_G3 = sp_fft.rfftn(G3, axes=(1, 2, 3), workers=w_fft)
            re_prod = np.sum(F_G3.real * F_xi.real + F_G3.imag * F_xi.imag, axis=0)
            grad_voz += np.tensordot(
                grid.oz_kernels[:spec.n_oz], re_prod * w_rfft[None, None, :], axes=((1, 2, 3), (0, 1, 2))
            )
            if spec.zero_bulk_offset:
                grad_voz -= sum_G3 * xi_bulk * grid.oz_dc[:spec.n_oz]

            dL_dxi_3d = sp_fft.irfftn(W_hat[None, ...] * F_G3, s=grid.shape, axes=(1, 2, 3), workers=w_fft)

            if spec.use_tet_oz:
                tet9_b, cache4_b = tet_cache
                dG_tet9 = np.empty((B, 9) + grid.shape, dtype=np.float64)
                gw3 = np.zeros(3, dtype=np.float64)
                for b in range(B):
                    gw3_b = np.zeros(3, dtype=np.float64)
                    lib.snf_omp_tet_oz_bwd(
                        _ptr_f64(G3[b]), _ptr_f64(tet9_b[b]), _ptr_f64(cache4_b[b]), int(nvox),
                        float(w_frust), float(w_tcoop), float(w_nc),
                        _ptr_f64(dG_tet9[b]), _ptr_f64(gw3_b),
                    )
                    gw3 += gw3_b
                grad_wtet[0] += gw3[0] - (sum_G3 * tk.A_frust_0 if spec.zero_bulk_offset else 0.0)
                grad_wtet[1] += gw3[1] - (sum_G3 * tk.T_coop_0 if spec.zero_bulk_offset else 0.0)
                grad_wtet[2] += gw3[2] - (sum_G3 * tk.sat_nc_0 if spec.zero_bulk_offset else 0.0)

                F_dG9 = sp_fft.rfftn(dG_tet9, axes=(2, 3, 4), workers=w_fft)
                F_adj_hb = np.sum(K_tet9_conj[None, ...] * F_dG9, axis=1)
                dL_drho_hb_3d = sp_fft.irfftn(F_adj_hb, s=grid.shape, axes=(1, 2, 3), workers=w_fft)
                dL_dxi_3d = dL_dxi_3d + vox_mol * dL_drho_hb_3d
                if rho_sol_b is not None:
                    grad_wtet[3] += dsig_bsol * float(np.sum(dL_drho_hb_3d * rho_sol_b))

            dL_dxi_c = _as_c_f64(dL_dxi_3d)
            dL_dxi_asu = np.empty((B, n_asu), dtype=np.float64)
            for b in range(B):
                lib.snf_omp_full_to_asu_grad(
                    _ptr_f64(dL_dxi_c[b]), _ptr_i32(ht["orbit_offsets"]), _ptr_i32(ht["orbit_order"]),
                    _ptr_f64(dL_dxi_asu[b]), int(n_asu),
                )
            if use_cond:
                g_cond_s = g_in / f_eff
                sig4 = expit(4.0 * (g_cond_s - 1.0))
                sp_s = softplus(g_cond_s - 1.0, beta=4.0)
                dL_dg_cur = dL_dxi_asu * sig4
                dL_df_eff += dL_dxi_asu * (sp_s - sig4 * g_cond_s)
            else:
                dL_dg_cur = dL_dxi_asu * expit(4.0 * (g_in - 1.0))
            dL_ddU_cum_next = dL_ddU_cum_prev

    dL_dg0_c = _as_c_f64(dL_dg_cur)
    g0_c = _as_c_f64(g0_b)
    usol_c = _as_c_f64(U_batch)
    for b in range(B):
        g_al_0 = lib.snf_omp_oz_bwd_act(
            _ptr_f64(dL_dg0_c[b]), _ptr_f64(g0_c[b]), _ptr_f64(usol_c[b]), _ptr_f64(None),
            1, int(n_asu), int(bool(spec.use_langmuir)), float(alpha), 0.0,
            _ptr_f64(dL_dUsol[b]), _ptr_f64(None), _ptr_f64(None),
        )
        if spec.use_langmuir:
            grad_logit_alpha += float(g_al_0)

    if use_cond:
        u_pos = np.maximum(U_batch, 0.0)
        u2 = u_pos * u_pos
        dpsi_dU = u_pos * (u2 + 2.0) / ((u2 + 1.0) * np.sqrt(u2 + 1.0))
        gamma_f = 0.85 / (_COND_SIG_REF * _COND_W0)
        dL_dUsol += (-gamma_f * dL_df_eff) * (s_open * (1.0 - s_open) * dpsi_dU)

    return dL_dUsol, grad_logit_alpha, grad_voz, grad_wtet


def accel_oz_pauli_forward(spec, grid, U_sol, mw, logit_alpha, v_oz, w_tet, F_hbsol,
                           need_grad: bool, fft_workers: int, backend: str):
    """Accelerated pose-pure radial + tetrahedral OZ + conditional + Rosenfeld Pauli cap forward pass."""
    from .field import _dedup_pose_groups

    u_c = _as_c_f64(U_sol)
    mw_c = _as_c_f64(mw)
    M, n_asu = u_c.shape

    if backend == "cuda":
        need_tet = bool(spec.use_oz and spec.use_tet_oz)
        need_cav = bool(spec.use_pauli_cap)
        lib, ctx = get_grid_cuda_ctx(grid, need_tet=need_tet, need_cav=need_cav)

        mw_one = np.array([1.0], dtype=np.float64)
        voz_c = _as_c_f64(v_oz) if (spec.use_oz and v_oz is not None) else None
        wtet_c = _as_c_f64(w_tet) if (need_tet and w_tet is not None) else None
        gO_m = np.empty((M, n_asu), dtype=np.float64)
        g_dummy = np.empty(n_asu, dtype=np.float64)

        if need_grad and M == 1:
            fhbs_v = _cuda_pose_fhbs_view(grid, F_hbsol, 0, need_tet)
            tape_ptr = c_void_p(0)
            rc = lib.snf_cuda_oz_pauli_forward(
                ctx, 1, _ptr_f64(u_c[0]), _ptr_f64(mw_one),
                int(bool(spec.use_langmuir)), float(logit_alpha) if logit_alpha is not None else 0.0,
                int(bool(spec.use_oz)), int(spec.n_oz), int(max(1, spec.n_oz_steps)) if spec.use_oz else 0,
                _ptr_f64(voz_c),
                int(need_tet), _ptr_f64(wtet_c), _ptr_f64(fhbs_v),
                int(bool(spec.zero_bulk_offset)),
                int(bool(getattr(spec, "use_cond_oz", False))),
                int(need_cav), 1,
                _ptr_f64(gO_m[0]), _ptr_f64(g_dummy),
                ctypes.byref(tape_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"snf_cuda_oz_pauli_forward failed ({rc})")
            tape = _CudaTapeHandle(lib, "snf_cuda_oz_tape_destroy", int(tape_ptr.value or 0))
            return gO_m, mw_c @ gO_m, tape

        reps, groups = _dedup_pose_groups(u_c, F_hbsol, need_tet)
        g_rep = np.empty(n_asu, dtype=np.float64)
        for g_idx, r in enumerate(reps):
            fhbs_v = _cuda_pose_fhbs_view(grid, F_hbsol, r, need_tet)
            tape_ptr = c_void_p(0)
            rc = lib.snf_cuda_oz_pauli_forward(
                ctx, 1, _ptr_f64(u_c[r]), _ptr_f64(mw_one),
                int(bool(spec.use_langmuir)), float(logit_alpha) if logit_alpha is not None else 0.0,
                int(bool(spec.use_oz)), int(spec.n_oz), int(max(1, spec.n_oz_steps)) if spec.use_oz else 0,
                _ptr_f64(voz_c),
                int(need_tet), _ptr_f64(wtet_c), _ptr_f64(fhbs_v),
                int(bool(spec.zero_bulk_offset)),
                int(bool(getattr(spec, "use_cond_oz", False))),
                int(need_cav), 0,
                _ptr_f64(g_rep), _ptr_f64(g_dummy),
                ctypes.byref(tape_ptr),
            )
            if rc != 0:
                raise RuntimeError(f"snf_cuda_oz_pauli_forward failed ({rc})")
            for m_dst in groups[g_idx]:
                gO_m[m_dst] = g_rep

        tape = ("cuda_ckpt", logit_alpha, F_hbsol) if need_grad else None
        return gO_m, mw_c @ gO_m, tape

    # backend == "omp"
    has_tet = bool(spec.use_oz and spec.use_tet_oz)
    chunk = 4 if has_tet else 8
    direct_cap = 4 if has_tet else 32
    if not need_grad:
        reps, groups = _dedup_pose_groups(u_c, F_hbsol, has_tet)
        gO_m = np.empty((M, n_asu), dtype=np.float64)
        for i0 in range(0, len(reps), chunk):
            sub_reps = np.asarray(reps[i0:i0 + chunk], dtype=np.intp)
            gO_sub, _ = _omp_oz_pauli_batch_fwd(
                spec, grid, u_c[sub_reps], logit_alpha, v_oz, w_tet, F_hbsol, sub_reps, False, fft_workers
            )
            for loc_i, g_idx in enumerate(range(i0, i0 + len(sub_reps))):
                for m_dst in groups[g_idx]:
                    gO_m[m_dst] = gO_sub[loc_i]
        return gO_m, mw_c @ gO_m, None

    if M <= direct_cap:
        idx_all = np.arange(M, dtype=np.intp)
        gO_m, btape = _omp_oz_pauli_batch_fwd(
            spec, grid, u_c, logit_alpha, v_oz, w_tet, F_hbsol, idx_all, True, fft_workers
        )
        return gO_m, mw_c @ gO_m, ("omp_direct", btape)

    gO_m = np.empty((M, n_asu), dtype=np.float64)
    for m0 in range(0, M, chunk):
        m1 = min(m0 + chunk, M)
        idx_c = np.arange(m0, m1, dtype=np.intp)
        gO_m[m0:m1], _ = _omp_oz_pauli_batch_fwd(
            spec, grid, u_c[m0:m1], logit_alpha, v_oz, w_tet, F_hbsol, idx_c, False, fft_workers
        )
    return gO_m, mw_c @ gO_m, ("omp_ckpt", logit_alpha, F_hbsol, chunk)


def accel_oz_pauli_backward(spec, grid, mw, U_sol, v_oz, w_tet, tape, dL_dgO_m, w_fft: int, backend: str):
    """Accelerated reverse-mode pullback of pose-pure `accel_oz_pauli_forward`."""
    u_c = _as_c_f64(U_sol)
    dg_c = _as_c_f64(dL_dgO_m)
    M, n_asu = u_c.shape

    if isinstance(tape, _CudaTapeHandle):
        lib, ctx = get_grid_cuda_ctx(
            grid, need_tet=bool(spec.use_oz and spec.use_tet_oz), need_cav=bool(spec.use_pauli_cap)
        )
        dL_dUsol = np.empty_like(u_c, dtype=np.float64)
        g_alpha = c_double(0.0)
        g_voz = np.zeros(spec.n_oz, dtype=np.float64)
        g_wtet = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None
        rc = lib.snf_cuda_oz_pauli_backward(
            ctx, tape.ptr, _ptr_f64(dg_c),
            _ptr_f64(dL_dUsol), ctypes.byref(g_alpha), _ptr_f64(g_voz), _ptr_f64(g_wtet),
        )
        tape.release_after_use()
        if rc != 0:
            raise RuntimeError(f"snf_cuda_oz_pauli_backward failed ({rc})")
        return dL_dUsol, float(g_alpha.value), g_voz, g_wtet

    if isinstance(tape, tuple) and tape[0] == "cuda_ckpt":
        _, logit_alpha, F_hbsol = tape
        need_tet = bool(spec.use_oz and spec.use_tet_oz)
        need_cav = bool(spec.use_pauli_cap)
        lib, ctx = get_grid_cuda_ctx(grid, need_tet=need_tet, need_cav=need_cav)
        mw_one = np.array([1.0], dtype=np.float64)
        voz_c = _as_c_f64(v_oz) if (spec.use_oz and v_oz is not None) else None
        wtet_c = _as_c_f64(w_tet) if (need_tet and w_tet is not None) else None

        dL_dUsol = np.empty((M, n_asu), dtype=np.float64)
        grad_logit_alpha = 0.0
        grad_voz = np.zeros(spec.n_oz, dtype=np.float64)
        grad_wtet = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None
        g_tmp = np.empty(n_asu, dtype=np.float64)
        g_dummy = np.empty(n_asu, dtype=np.float64)

        for m in range(M):
            fhbs_v = _cuda_pose_fhbs_view(grid, F_hbsol, m, need_tet)
            tape_ptr = c_void_p(0)
            rc_f = lib.snf_cuda_oz_pauli_forward(
                ctx, 1, _ptr_f64(u_c[m]), _ptr_f64(mw_one),
                int(bool(spec.use_langmuir)), float(logit_alpha) if logit_alpha is not None else 0.0,
                int(bool(spec.use_oz)), int(spec.n_oz), int(max(1, spec.n_oz_steps)) if spec.use_oz else 0,
                _ptr_f64(voz_c),
                int(need_tet), _ptr_f64(wtet_c), _ptr_f64(fhbs_v),
                int(bool(spec.zero_bulk_offset)),
                int(bool(getattr(spec, "use_cond_oz", False))),
                int(need_cav), 1,
                _ptr_f64(g_tmp), _ptr_f64(g_dummy),
                ctypes.byref(tape_ptr),
            )
            if rc_f != 0:
                raise RuntimeError(f"snf_cuda_oz_pauli_forward ckpt failed ({rc_f})")
            th = _CudaTapeHandle(lib, "snf_cuda_oz_tape_destroy", int(tape_ptr.value or 0))
            ga_m = c_double(0.0)
            gv_m = np.zeros(spec.n_oz, dtype=np.float64)
            gw_m = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None
            rc_b = lib.snf_cuda_oz_pauli_backward(
                ctx, th.ptr, _ptr_f64(dg_c[m]),
                _ptr_f64(dL_dUsol[m]), ctypes.byref(ga_m), _ptr_f64(gv_m), _ptr_f64(gw_m),
            )
            th.release_after_use()
            if rc_b != 0:
                raise RuntimeError(f"snf_cuda_oz_pauli_backward ckpt failed ({rc_b})")
            grad_logit_alpha += float(ga_m.value)
            grad_voz += gv_m
            if grad_wtet is not None and gw_m is not None:
                grad_wtet += gw_m

        return dL_dUsol, grad_logit_alpha, grad_voz, grad_wtet

    # backend == "omp"
    if isinstance(tape, tuple) and tape[0] == "omp_direct":
        return _omp_oz_pauli_batch_bwd(spec, grid, u_c, v_oz, w_tet, tape[1], dg_c, w_fft)

    _, logit_alpha, F_hbsol, chunk = tape
    dL_dUsol = np.empty_like(u_c, dtype=np.float64)
    grad_logit_alpha = 0.0
    grad_voz = np.zeros(spec.n_oz, dtype=np.float64)
    grad_wtet = np.zeros(4, dtype=np.float64) if spec.use_tet_oz else None

    for m0 in range(0, M, chunk):
        m1 = min(m0 + chunk, M)
        idx_c = np.arange(m0, m1, dtype=np.intp)
        _, btape = _omp_oz_pauli_batch_fwd(
            spec, grid, u_c[m0:m1], logit_alpha, v_oz, w_tet, F_hbsol, idx_c, True, w_fft
        )
        du_c, ga_c, gv_c, gw_c = _omp_oz_pauli_batch_bwd(
            spec, grid, u_c[m0:m1], v_oz, w_tet, btape, dg_c[m0:m1], w_fft
        )
        dL_dUsol[m0:m1] = du_c
        grad_logit_alpha += ga_c
        grad_voz += gv_c
        if grad_wtet is not None and gw_c is not None:
            grad_wtet += gw_c

    return dL_dUsol, grad_logit_alpha, grad_voz, grad_wtet


def accel_omp_gemv_fwd(mat_2d, vec_f64, n_cols: int = None):
    """Multi-threaded OpenMP matrix-vector product `mat_2d[:, :n_cols] @ vec_f64` -> `float64[n_rows]`."""
    lib = ensure_omp_lib()
    n_rows, stride = mat_2d.shape
    nc = int(stride if n_cols is None else n_cols)
    x_c = _as_c_f64(vec_f64)
    y_out = np.empty(n_rows, dtype=np.float64)
    if mat_2d.dtype == np.float32 and mat_2d.flags["C_CONTIGUOUS"]:
        lib.snf_omp_gemv_f32_fwd(_ptr_f32(mat_2d), _ptr_f64(x_c), int(n_rows), nc, int(stride), _ptr_f64(y_out))
        return y_out
    if mat_2d.dtype == np.float64 and mat_2d.flags["C_CONTIGUOUS"]:
        lib.snf_omp_gemv_f64_fwd(_ptr_f64(mat_2d), _ptr_f64(x_c), int(n_rows), nc, int(stride), _ptr_f64(y_out))
        return y_out
    m_c = np.ascontiguousarray(mat_2d[:, :nc], dtype=np.float64)
    lib.snf_omp_gemv_f64_fwd(_ptr_f64(m_c), _ptr_f64(x_c), int(n_rows), nc, nc, _ptr_f64(y_out))
    return y_out


def accel_omp_gemv_bwd(dvec_f64, mat_2d, n_cols: int = None):
    """Multi-threaded OpenMP adjoint vector-matrix product `dvec_f64 @ mat_2d[:, :n_cols]` -> `float64[n_cols]`."""
    lib = ensure_omp_lib()
    n_rows, stride = mat_2d.shape
    nc = int(stride if n_cols is None else n_cols)
    dy_c = _as_c_f64(dvec_f64)
    dx_out = np.zeros(nc, dtype=np.float64)
    if mat_2d.dtype == np.float32 and mat_2d.flags["C_CONTIGUOUS"]:
        lib.snf_omp_gemv_f32_bwd(_ptr_f64(dy_c), _ptr_f32(mat_2d), int(n_rows), nc, int(stride), _ptr_f64(dx_out))
        return dx_out
    if mat_2d.dtype == np.float64 and mat_2d.flags["C_CONTIGUOUS"]:
        lib.snf_omp_gemv_f64_bwd(_ptr_f64(dy_c), _ptr_f64(mat_2d), int(n_rows), nc, int(stride), _ptr_f64(dx_out))
        return dx_out
    m_c = np.ascontiguousarray(mat_2d[:, :nc], dtype=np.float64)
    lib.snf_omp_gemv_f64_bwd(_ptr_f64(dy_c), _ptr_f64(m_c), int(n_rows), nc, nc, _ptr_f64(dx_out))
    return dx_out


def accel_multib_render_and_pullback(renderer, gO_m, gH_m, mw, z_raw_m, scale_k: float,
                                     compute_grad: bool, b_intr_asu, return_grad_bintr: bool,
                                     backend: str):
    """Accelerated 13-level Catmull-Rom `MultiBRenderer.render_and_pullback` on CUDA or OpenMP."""
    from .bmob import Z0_BASIS, DZ_BASIS, Z_CLIP_LO, Z_CLIP_HI, BETA_CLIP
    from .field import RHO_BULK

    grid = renderer.grid
    M, n_asu = gO_m.shape
    K = renderer.K
    use_hpol = gH_m is not None
    w_fft = renderer.fft_workers

    z_in_arr = np.asarray(z_raw_m, dtype=np.float64)
    b_intr_arr = np.maximum(np.asarray(b_intr_asu, dtype=np.float64), 0.0) if b_intr_asu is not None else None
    b_intr_2d_multi = (b_intr_arr is not None and b_intr_arr.ndim == 2 and b_intr_arr.shape[0] > 1)

    collapse_m = (z_in_arr.shape[0] == 1) and (M > 1) and (not b_intr_2d_multi)
    if collapse_m:
        gO_eff = _as_c_f64((mw @ gO_m)[None, :])
        gH_eff = _as_c_f64((mw @ gH_m)[None, :]) if use_hpol else None
        mw_eff = np.array([1.0], dtype=np.float64)
        M_eff = 1
    else:
        gO_eff = _as_c_f64(gO_m)
        gH_eff = _as_c_f64(gH_m) if use_hpol else None
        mw_eff = _as_c_f64(mw)
        M_eff = M

    if b_intr_arr is not None:
        b_ext = np.exp(np.clip(z_in_arr, -30.0, 20.0))
        b_intr_bcast = b_intr_arr[None, :] if b_intr_arr.ndim == 1 else b_intr_arr
        b_tot = np.broadcast_to(np.maximum(b_ext + b_intr_bcast, 1e-12), (M_eff, n_asu))
        z_eff_raw = _as_c_f64(np.log(b_tot))
    else:
        b_ext = b_tot = None
        z_eff_raw = _as_c_f64(np.broadcast_to(z_in_arr, (M_eff, n_asu)))

    if backend == "cuda":
        lib, ctx = get_grid_cuda_ctx(grid)
        g_hat = np.empty(n_asu, dtype=np.float64)
        B_eff_asu = np.empty(n_asu, dtype=np.float64)
        tape_ptr = c_void_p(0)
        rc = lib.snf_cuda_multib_forward(
            ctx, int(M_eff),
            _ptr_f64(gO_eff), _ptr_f64(gH_eff), _ptr_f64(mw_eff), _ptr_f64(z_eff_raw),
            float(scale_k), float(Z0_BASIS), float(DZ_BASIS),
            float(Z_CLIP_LO), float(Z_CLIP_HI), float(BETA_CLIP), float(RHO_BULK),
            int(bool(compute_grad)),
            _ptr_f64(g_hat), _ptr_f64(B_eff_asu), ctypes.byref(tape_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"snf_cuda_multib_forward failed ({rc})")
        if not compute_grad:
            return g_hat, B_eff_asu, None

        tape_h = _CudaTapeHandle(lib, "snf_cuda_multib_tape_destroy", int(tape_ptr.value or 0))

        def pullback_cuda(dL_dghat):
            dg_c = _as_c_f64(dL_dghat)
            dL_dgO_eff = np.empty((M_eff, n_asu), dtype=np.float64)
            dL_dgH_eff = np.empty((M_eff, n_asu), dtype=np.float64) if use_hpol else None
            dL_dz_eff_raw = np.empty((M_eff, n_asu), dtype=np.float64)
            dlogk = c_double(0.0)
            rc_b = lib.snf_cuda_multib_backward(
                ctx, tape_h.ptr, _ptr_f64(dg_c), float(scale_k), float(RHO_BULK),
                _ptr_f64(dL_dgO_eff), _ptr_f64(dL_dgH_eff), _ptr_f64(dL_dz_eff_raw),
                ctypes.byref(dlogk),
            )
            if rc_b != 0:
                raise RuntimeError(f"snf_cuda_multib_backward failed ({rc_b})")

            if b_intr_arr is not None:
                dz_full = dL_dz_eff_raw * (b_ext / b_tot)
                dL_dz_raw = np.sum(dz_full, axis=0, keepdims=True) if (z_in_arr.shape[0] == 1 and M_eff > 1) else dz_full
                db_full = dL_dz_eff_raw / b_tot
                if b_intr_arr.ndim == 1:
                    dL_dBintr = np.sum(db_full, axis=0)
                elif b_intr_arr.shape[0] == 1 and M_eff > 1:
                    dL_dBintr = np.sum(db_full, axis=0, keepdims=True)
                else:
                    dL_dBintr = db_full
            else:
                dL_dz_raw = np.sum(dL_dz_eff_raw, axis=0, keepdims=True) if (z_in_arr.shape[0] == 1 and M_eff > 1) else dL_dz_eff_raw
                dL_dBintr = np.zeros(n_asu, dtype=np.float64)

            if collapse_m:
                dL_dgO_m = np.outer(mw, dL_dgO_eff[0])
                dL_dgH_m = np.outer(mw, dL_dgH_eff[0]) if use_hpol else None
            else:
                dL_dgO_m = dL_dgO_eff
                dL_dgH_m = dL_dgH_eff

            if return_grad_bintr:
                return dL_dgO_m, dL_dgH_m, dL_dz_raw, float(dlogk.value), dL_dBintr
            return dL_dgO_m, dL_dgH_m, dL_dz_raw, float(dlogk.value)

        return g_hat, B_eff_asu, pullback_cuda

    # backend == "omp": OpenMP Catmull-Rom scatter/gather + batched PocketFFT
    from scipy import fft as sp_fft
    lib = ensure_omp_lib()
    ht = get_grid_host_tables(grid)

    uO_asu = np.empty((K, n_asu), dtype=np.float64)
    uH_asu = np.empty((K, n_asu), dtype=np.float64) if use_hpol else None
    B_eff_asu = np.empty(n_asu, dtype=np.float64)
    z_saved = np.empty((M_eff, n_asu), dtype=np.float64) if compute_grad else None
    dz_draw = np.empty((M_eff, n_asu), dtype=np.float64) if compute_grad else None
    act_mask = np.zeros(K, dtype=np.int32)

    lib.snf_omp_multib_scatter_fwd(
        _ptr_f64(gO_eff), _ptr_f64(gH_eff), _ptr_f64(mw_eff), _ptr_f64(z_eff_raw),
        int(M_eff), int(n_asu),
        float(Z0_BASIS), float(DZ_BASIS), float(Z_CLIP_LO), float(Z_CLIP_HI), float(BETA_CLIP),
        _ptr_f64(uO_asu), _ptr_f64(uH_asu), _ptr_f64(B_eff_asu),
        _ptr_f64(z_saved), _ptr_f64(dz_draw), _ptr_i32(act_mask),
    )

    active_ks = np.nonzero(act_mask)[0]
    n_act = int(len(active_ks))
    if n_act == 0:
        active_ks = np.array([3], dtype=np.int64)
        n_act = 1

    total_b = (2 * n_act) if use_hpol else n_act
    batch_3d = np.empty((total_b,) + grid.shape, dtype=np.float64)
    for j, k in enumerate(active_ks):
        lib.snf_omp_asu_to_full_scaled(
            _ptr_f64(uO_asu[k]), float(grid.n_bulk), _ptr_i32(ht["full_to_asu"]),
            _ptr_f64(batch_3d[j]), int(grid.nvox),
        )
        if use_hpol:
            lib.snf_omp_asu_to_full_scaled(
                _ptr_f64(uH_asu[k]), float(grid.n_bulk), _ptr_i32(ht["full_to_asu"]),
                _ptr_f64(batch_3d[n_act + j]), int(grid.nvox),
            )

    F_batch = sp_fft.rfftn(batch_3d, axes=(1, 2, 3), workers=w_fft)
    F_elec = np.sum(renderer.Kw_stack[active_ks] * F_batch[:n_act], axis=0)
    if use_hpol:
        F_elec = F_elec + np.sum(renderer.Kh_stack[active_ks] * F_batch[n_act:], axis=0)

    rho_3d = sp_fft.irfftn(F_elec, s=grid.shape, axes=(0, 1, 2), workers=w_fft)
    g_hat = float(scale_k) * (rho_3d.ravel()[ht["asu_reps"]] / RHO_BULK)

    if not compute_grad:
        return g_hat, B_eff_asu, None

    def pullback_omp(dL_dghat):
        dL_dghat = np.asarray(dL_dghat, dtype=np.float64)
        dL_dlogk = float(np.sum(dL_dghat * g_hat))
        dL_dbase = dL_dghat * float(scale_k)

        g_rho_3d = accel_asu_to_full_3d(grid, (dL_dbase / RHO_BULK) / grid.orbit_mult, "omp")
        F_grho = sp_fft.rfftn(g_rho_3d, axes=(0, 1, 2), workers=w_fft)

        if use_hpol:
            F_bwd = np.concatenate(
                [renderer.Kw_stack[active_ks] * F_grho[None, ...],
                 renderer.Kh_stack[active_ks] * F_grho[None, ...]],
                axis=0,
            )
        else:
            F_bwd = renderer.Kw_stack[active_ks] * F_grho[None, ...]

        grad_batch_3d = sp_fft.irfftn(F_bwd, s=grid.shape, axes=(1, 2, 3), workers=w_fft)

        dL_duO_asu = np.zeros((K, n_asu), dtype=np.float64)
        dL_duH_asu = np.zeros((K, n_asu), dtype=np.float64) if use_hpol else None
        w_nb_mult = float(grid.n_bulk) * ht["orbit_mult"]
        reps = ht["asu_reps"]
        for j, k in enumerate(active_ks):
            dL_duO_asu[k] = grad_batch_3d[j].ravel()[reps] * w_nb_mult
            if use_hpol:
                dL_duH_asu[k] = grad_batch_3d[n_act + j].ravel()[reps] * w_nb_mult

        dL_dgO_eff = np.empty((M_eff, n_asu), dtype=np.float64)
        dL_dgH_eff = np.empty((M_eff, n_asu), dtype=np.float64) if use_hpol else None
        dL_dz_eff_raw = np.empty((M_eff, n_asu), dtype=np.float64)
        lib.snf_omp_multib_gather_bwd(
            _ptr_f64(gO_eff), _ptr_f64(gH_eff), _ptr_f64(mw_eff),
            _ptr_f64(z_saved), _ptr_f64(dz_draw),
            _ptr_f64(dL_duO_asu), _ptr_f64(dL_duH_asu),
            int(M_eff), int(n_asu), float(Z0_BASIS), float(DZ_BASIS),
            _ptr_f64(dL_dgO_eff), _ptr_f64(dL_dgH_eff), _ptr_f64(dL_dz_eff_raw),
        )

        if b_intr_arr is not None:
            dz_full = dL_dz_eff_raw * (b_ext / b_tot)
            dL_dz_raw = np.sum(dz_full, axis=0, keepdims=True) if (z_in_arr.shape[0] == 1 and M_eff > 1) else dz_full
            db_full = dL_dz_eff_raw / b_tot
            if b_intr_arr.ndim == 1:
                dL_dBintr = np.sum(db_full, axis=0)
            elif b_intr_arr.shape[0] == 1 and M_eff > 1:
                dL_dBintr = np.sum(db_full, axis=0, keepdims=True)
            else:
                dL_dBintr = db_full
        else:
            dL_dz_raw = np.sum(dL_dz_eff_raw, axis=0, keepdims=True) if (z_in_arr.shape[0] == 1 and M_eff > 1) else dL_dz_eff_raw
            dL_dBintr = np.zeros(n_asu, dtype=np.float64)

        if collapse_m:
            dL_dgO_m = np.outer(mw, dL_dgO_eff[0])
            dL_dgH_m = np.outer(mw, dL_dgH_eff[0]) if use_hpol else None
        else:
            dL_dgO_m = dL_dgO_eff
            dL_dgH_m = dL_dgH_eff

        if return_grad_bintr:
            return dL_dgO_m, dL_dgH_m, dL_dz_raw, dL_dlogk, dL_dBintr
        return dL_dgO_m, dL_dgH_m, dL_dz_raw, dL_dlogk

    return g_hat, B_eff_asu, pullback_omp


def accel_local_asu_fields(grid, sx, st, n_types: int, include_hpol: bool):
    """Zero-KDTree C lattice-box builder for `chemfit._local_asu_fields` returning `(csr_o, csr_h, lster)` or None."""
    lib = ensure_omp_lib()
    if lib is None:
        return None

    from scipy.sparse import csr_matrix
    n_asu = grid.n_asu
    n_pmf = int(n_types) * 14
    nhf = 27
    ht = get_grid_host_tables(grid)

    sx_c = _as_c_f64(sx)
    st_c = _as_c_i32(st)
    n_at = int(len(st_c))

    # Reuse grid-cached scratch buffers across all chemical site states (zero repeated page faults)
    buf_key = f"_local_buf_{n_pmf}"
    if buf_key not in ht:
        ht[buf_key] = (
            np.empty((n_asu, n_pmf), dtype=np.float64),
            np.empty((n_asu, nhf), dtype=np.float64),
        )
    phi_o_rows, phi_h_buf = ht[buf_key]
    phi_h_rows = phi_h_buf if include_hpol else None
    lster = np.zeros(n_asu, dtype=np.float64)

    nu, nv, nw = grid.shape
    n_touched = int(
        lib.snf_omp_local_asu_dense(
            _ptr_f64(ht["asu_xyz"]), int(n_asu),
            _ptr_i32(ht["rep_of_voxel"]), int(nu), int(nv), int(nw),
            _ptr_f64(ht["F_mat"]), _ptr_f64(ht["f_row_norms"]),
            _ptr_f64(sx_c), _ptr_i32(st_c), n_at, int(n_types), int(bool(include_hpol)),
            _ptr_f64(phi_o_rows), _ptr_f64(phi_h_rows), _ptr_f64(lster),
            _ptr_i32(ht["touched_asu"]), _ptr_i32(ht["asu_to_slot"]),
        )
    )

    if n_touched == 0:
        return (
            csr_matrix((n_asu, n_pmf), dtype=np.float64),
            csr_matrix((n_asu, max(nhf, 1)), dtype=np.float64),
            lster,
        )

    rows_idx = ht["touched_asu"][:n_touched].copy()
    sub_o = phi_o_rows[:n_touched]
    nz_r, nz_c = np.nonzero(np.abs(sub_o) > 1e-12)
    csr_o = (
        csr_matrix((sub_o[nz_r, nz_c], (rows_idx[nz_r], nz_c)), shape=(n_asu, n_pmf), dtype=np.float64)
        if len(nz_r) else csr_matrix((n_asu, n_pmf), dtype=np.float64)
    )

    if include_hpol:
        sub_h = phi_h_rows[:n_touched]
        hr, hc = np.nonzero(np.abs(sub_h) > 1e-12)
        csr_h = (
            csr_matrix((sub_h[hr, hc], (rows_idx[hr], hc)), shape=(n_asu, max(nhf, 1)), dtype=np.float64)
            if len(hr) else csr_matrix((n_asu, max(nhf, 1)), dtype=np.float64)
        )
    else:
        csr_h = csr_matrix((n_asu, max(nhf, 1)), dtype=np.float64)

    return csr_o, csr_h, lster

