/*
 * surfNturf IEEE-754 float64 CUDA + cuFFT acceleration backend (accel_cuda.cu)
 *
 * Compiled on demand via nvcc with zero PyTorch / CuPy dependency:
 *   nvcc -O3 -shared -Xcompiler -fPIC accel_cuda.cu -lcufft -lcudart -o _accel_cuda.so
 *
 * All kernels and cuFFT plans operate in IEEE-754 double precision (no fast-math)
 * so forward fields and reverse-mode analytical gradients match the portable Python
 * reference to machine precision (< 1e-11).
 */

#include <cuda_runtime.h>
#include <cufft.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define SNF_EXPORT extern "C" __declspec(dllexport)
#else
#define SNF_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define SNF_R_MIN        1.40
#define SNF_DR           0.30
#define SNF_N_KNOTS      14
#define SNF_R_CUT        5.60

#define SNF_RH_MIN       1.30
#define SNF_DRH          0.25
#define SNF_N_HKNOTS     9
#define SNF_RH_CUT       3.55

#define SNF_CAGE_CUT     4.90
#define SNF_D_LP         0.65

#define SNF_E_CUT        7.50
#define SNF_LAMBDA_DEBYE 5.50
#define SNF_A_THOLE      0.65
#define SNF_E_UNIT       0.10

#define SNF_OZ_DAMP      0.65
#define SNF_N_CAV_MAX    1.05
#define SNF_BETA_CAV     10.0
#define SNF_COND_C0      4.0
#define SNF_COND_W0      0.75

#define SNF_N_BLEVELS    13
#define SNF_MAX_TYPES    32
#define SNF_MAX_BATCH    28
#define SNF_MAX_CACHED_PLANS 6

#define SNF_CUDA_CHECK(call)                                           \
    do {                                                               \
        cudaError_t _err = (call);                                     \
        if (_err != cudaSuccess) {                                     \
            return (int)_err;                                          \
        }                                                              \
    } while (0)

#define SNF_CUFFT_CHECK(call)                                          \
    do {                                                               \
        cufftResult _res = (call);                                     \
        if (_res != CUFFT_SUCCESS) {                                   \
            return 1000 + (int)_res;                                   \
        }                                                              \
    } while (0)

#define SNF_CUDA_GOTO(call, rc_var, label)                             \
    do {                                                               \
        cudaError_t _err = (call);                                     \
        if (_err != cudaSuccess) {                                     \
            (rc_var) = (int)_err;                                      \
            goto label;                                                \
        }                                                              \
    } while (0)

#define SNF_CUFFT_GOTO(call, rc_var, label)                            \
    do {                                                               \
        cufftResult _res = (call);                                     \
        if (_res != CUFFT_SUCCESS) {                                   \
            (rc_var) = 1000 + (int)_res;                               \
            goto label;                                                \
        }                                                              \
    } while (0)

/* =========================================================================
 * Device Math Helpers (IEEE-754 double)
 * ========================================================================= */
__host__ __device__ static inline double snf_d_sigmoid(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

__host__ __device__ static inline double snf_d_softplus(double x, double beta) {
    double bx = beta * x;
    if (bx > 30.0) return x;
    if (bx < -60.0) bx = -60.0;
    return log1p(exp(bx)) / beta;
}

__device__ static inline double snf_d_neg_logaddexp0(double x) {
    if (x > 0.0) return -(x + log1p(exp(-x)));
    return -log1p(exp(x));
}

__device__ static inline double snf_d_cos_taper(double r, double r0, double r1) {
    double span = r1 - r0;
    if (span < 1e-12) span = 1e-12;
    double t = (r - r0) / span;
    if (t <= 0.0) return 1.0;
    if (t >= 1.0) return 0.0;
    return 0.5 * (1.0 + cos(M_PI * t));
}

__device__ static inline void snf_d_bspline4(double d, double r_min, double dr, int n_knots,
                                             int *k_out, double *b_out) {
    double s = (d - r_min) / dr;
    if (s < 0.0) s = 0.0;
    if (s > (double)n_knots) s = (double)n_knots;
    int i = (int)floor(s);
    if (i >= n_knots) i = n_knots - 1;
    if (i < 0) i = 0;
    double f = s - (double)i;
    double omf = 1.0 - f;
    double f2 = f * f;
    double f3 = f2 * f;
    b_out[0] = (omf * omf * omf) * (1.0 / 6.0);
    b_out[1] = (3.0 * f3 - 6.0 * f2 + 4.0) * (1.0 / 6.0);
    b_out[2] = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) * (1.0 / 6.0);
    b_out[3] = f3 * (1.0 / 6.0);
    k_out[0] = (i - 1 > 0) ? (i - 1) : 0;
    k_out[1] = i;
    k_out[2] = i + 1;
    k_out[3] = i + 2;
}

__device__ static inline void snf_atomic_add_f64(double *address, double val) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
    atomicAdd(address, val);
#else
    unsigned long long int *address_as_ull = (unsigned long long int *)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

/* =========================================================================
 * Deterministic 2-Stage Tree Reduction on Device
 * ========================================================================= */
__global__ static void k_reduce_sum_stage1(const double *x, int64_t n, double *block_sums) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    double acc = 0.0;
    for (int64_t i = idx; i < n; i += stride) {
        acc += x[i];
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0];
}

__global__ static void k_reduce_dot_stage1(const double *x, const double *y, int64_t n, double *block_sums) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + tid;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    double acc = 0.0;
    for (int64_t i = idx; i < n; i += stride) {
        acc += x[i] * y[i];
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) block_sums[blockIdx.x] = sdata[0];
}

__global__ static void k_reduce_stage2(const double *block_sums, int n_blocks, double *out_scalar) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    double acc = 0.0;
    for (int i = tid; i < n_blocks; i += 256) {
        acc += block_sums[i];
    }
    sdata[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) out_scalar[0] = sdata[0];
}

/* =========================================================================
 * Persistent GPU Context per ASUGrid
 * ========================================================================= */
struct SnfCudaGridCtx {
    int nu, nv, nw, nw_c;
    int64_t nvox;
    int64_t ncplx;
    int64_t n_asu;
    double cell_vol;
    double n_bulk;
    double oz_dc[5];

    double *d_asu_xyz;       /* [n_asu * 3] */
    double h_min_xyz[3];
    double h_max_xyz[3];

    int32_t *d_full_to_asu;  /* [nvox] */
    int64_t *d_asu_reps;     /* [n_asu] */
    int32_t *d_orbit_offsets;/* [n_asu + 1] */
    int32_t *d_orbit_order;  /* [nvox] */
    double *d_orbit_mult;    /* [n_asu] */

    double *d_stol2;         /* [ncplx] */
    double *d_f_water_0;     /* [ncplx] */
    double *d_f_H_0;         /* [ncplx] */
    double *d_oz_kernels;    /* [5 * ncplx] */
    double *d_B_levels;      /* [13] */

    /* Optional Tetrahedral & Cavity Kernels */
    bool has_tet;
    cufftDoubleComplex *d_tet9_k; /* [9 * ncplx]: K0(1), K1(3), K2(5) */
    double A_frust_0, T_coop_0, sat_nc_0;

    bool has_cav;
    cufftDoubleComplex *d_kcav;   /* [ncplx] */
    double n_cav_bulk;

    /* Cached cuFFT Plans (B=1 permanent; B>=2 LRU-bounded at SNF_MAX_CACHED_PLANS) */
    bool has_d2z[SNF_MAX_BATCH + 1];
    cufftHandle plan_d2z[SNF_MAX_BATCH + 1];
    bool has_z2d[SNF_MAX_BATCH + 1];
    cufftHandle plan_z2d[SNF_MAX_BATCH + 1];
    uint64_t plan_stamp[SNF_MAX_BATCH + 1];
    uint64_t plan_clock;
    bool has_z2z_1;
    cufftHandle plan_z2z_1;

    /* Reusable Device Scratch */
    double *d_scratch_r1;            /* [nvox] */
    double *d_scratch_r2;            /* [nvox] */
    cufftDoubleComplex *d_scratch_c1;/* [ncplx] */
    cufftDoubleComplex *d_scratch_c2;/* [ncplx] */
    double *d_red_blocks;            /* [1024] */
    double *d_red_scalar;            /* [16] */

    int batch_cap;
    double *d_batch_r;               /* [batch_cap * nvox] */
    cufftDoubleComplex *d_batch_c;   /* [batch_cap * ncplx] */
};

static int ensure_batch_plans_and_scratch(SnfCudaGridCtx *ctx, int B) {
    if (B < 1 || B > SNF_MAX_BATCH) return -2;
    int dims[3] = {ctx->nu, ctx->nv, ctx->nw};
    int r_emb[3] = {ctx->nu, ctx->nv, ctx->nw};
    int c_emb[3] = {ctx->nu, ctx->nv, ctx->nw_c};
    int r_dist = (int)ctx->nvox;
    int c_dist = (int)ctx->ncplx;

    if (B >= 2 && (!ctx->has_d2z[B] || !ctx->has_z2d[B])) {
        int active_b2 = 0;
        int oldest_b = -1;
        uint64_t oldest_ts = ~((uint64_t)0);
        for (int k = 2; k <= SNF_MAX_BATCH; ++k) {
            if (ctx->has_d2z[k] || ctx->has_z2d[k]) {
                active_b2++;
                if (ctx->plan_stamp[k] < oldest_ts) {
                    oldest_ts = ctx->plan_stamp[k];
                    oldest_b = k;
                }
            }
        }
        if (active_b2 >= SNF_MAX_CACHED_PLANS && oldest_b >= 2 && oldest_b != B) {
            if (ctx->has_d2z[oldest_b]) { cufftDestroy(ctx->plan_d2z[oldest_b]); ctx->has_d2z[oldest_b] = false; }
            if (ctx->has_z2d[oldest_b]) { cufftDestroy(ctx->plan_z2d[oldest_b]); ctx->has_z2d[oldest_b] = false; }
        }
    }

    if (!ctx->has_d2z[B]) {
        if (B == 1) {
            SNF_CUFFT_CHECK(cufftPlan3d(&ctx->plan_d2z[1], ctx->nu, ctx->nv, ctx->nw, CUFFT_D2Z));
        } else {
            SNF_CUFFT_CHECK(cufftPlanMany(
                &ctx->plan_d2z[B], 3, dims, r_emb, 1, r_dist, c_emb, 1, c_dist, CUFFT_D2Z, B
            ));
        }
        ctx->has_d2z[B] = true;
    }
    if (!ctx->has_z2d[B]) {
        if (B == 1) {
            SNF_CUFFT_CHECK(cufftPlan3d(&ctx->plan_z2d[1], ctx->nu, ctx->nv, ctx->nw, CUFFT_Z2D));
        } else {
            SNF_CUFFT_CHECK(cufftPlanMany(
                &ctx->plan_z2d[B], 3, dims, c_emb, 1, c_dist, r_emb, 1, r_dist, CUFFT_Z2D, B
            ));
        }
        ctx->has_z2d[B] = true;
    }
    ctx->plan_stamp[B] = ++ctx->plan_clock;
    if (B > ctx->batch_cap) {
        double *new_r = NULL;
        cufftDoubleComplex *new_c = NULL;
        cudaError_t e1 = cudaMalloc(&new_r, (size_t)B * (size_t)ctx->nvox * sizeof(double));
        if (e1 != cudaSuccess) return (int)e1;
        cudaError_t e2 = cudaMalloc(&new_c, (size_t)B * (size_t)ctx->ncplx * sizeof(cufftDoubleComplex));
        if (e2 != cudaSuccess) {
            cudaFree(new_r);
            return (int)e2;
        }
        if (ctx->d_batch_r) cudaFree(ctx->d_batch_r);
        if (ctx->d_batch_c) cudaFree(ctx->d_batch_c);
        ctx->d_batch_r = new_r;
        ctx->d_batch_c = new_c;
        ctx->batch_cap = B;
    }
    return 0;
}

static int ensure_z2z_plan(SnfCudaGridCtx *ctx) {
    if (!ctx->has_z2z_1) {
        SNF_CUFFT_CHECK(cufftPlan3d(&ctx->plan_z2z_1, ctx->nu, ctx->nv, ctx->nw, CUFFT_Z2Z));
        ctx->has_z2z_1 = true;
    }
    return 0;
}

static int device_reduce_sum(SnfCudaGridCtx *ctx, const double *d_x, int64_t n, double *h_out) {
    if (n <= 0) { *h_out = 0.0; return 0; }
    int nb = (int)((n + 255) / 256);
    if (nb > 1024) nb = 1024;
    k_reduce_sum_stage1<<<nb, 256>>>(d_x, n, ctx->d_red_blocks);
    k_reduce_stage2<<<1, 256>>>(ctx->d_red_blocks, nb, ctx->d_red_scalar);
    SNF_CUDA_CHECK(cudaMemcpy(h_out, ctx->d_red_scalar, sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

static int device_reduce_dot(SnfCudaGridCtx *ctx, const double *d_x, const double *d_y, int64_t n, double *h_out) {
    if (n <= 0) { *h_out = 0.0; return 0; }
    int nb = (int)((n + 255) / 256);
    if (nb > 1024) nb = 1024;
    k_reduce_dot_stage1<<<nb, 256>>>(d_x, d_y, n, ctx->d_red_blocks);
    k_reduce_stage2<<<1, 256>>>(ctx->d_red_blocks, nb, ctx->d_red_scalar);
    SNF_CUDA_CHECK(cudaMemcpy(h_out, ctx->d_red_scalar, sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

/* =========================================================================
 * Host-Built CSR Cell-List Uploaded to Device for Spatial Kernels
 * ========================================================================= */
struct SnfGpuCellList {
    double ox, oy, oz;
    double inv_h;
    int nx, ny, nz;
    int k_rad;
    int32_t *d_offsets;
    int32_t *d_atoms;
};

static int build_and_upload_cell_list(const SnfCudaGridCtx *ctx,
                                      const double *h_sx, int64_t n_atoms,
                                      double r_max, SnfGpuCellList *gcl) {
    memset(gcl, 0, sizeof(SnfGpuCellList));
    if (n_atoms <= 0 || r_max <= 0.0) return 0;

    double pad = r_max + 0.02;
    double bx0 = ctx->h_min_xyz[0] - pad, bx1 = ctx->h_max_xyz[0] + pad;
    double by0 = ctx->h_min_xyz[1] - pad, by1 = ctx->h_max_xyz[1] + pad;
    double bz0 = ctx->h_min_xyz[2] - pad, bz1 = ctx->h_max_xyz[2] + pad;

    double h = r_max / 1.999;
    if (h < 0.5) h = 0.5;
    double inv_h = 1.0 / h;
    int nx = (int)floor((bx1 - bx0) * inv_h) + 1;
    int ny = (int)floor((by1 - by0) * inv_h) + 1;
    int nz = (int)floor((bz1 - bz0) * inv_h) + 1;
    if (nx < 1) nx = 1;
    if (ny < 1) ny = 1;
    if (nz < 1) nz = 1;

    while ((int64_t)nx * (int64_t)ny * (int64_t)nz > 2000000LL) {
        h *= 1.5;
        inv_h = 1.0 / h;
        nx = (int)floor((bx1 - bx0) * inv_h) + 1;
        ny = (int)floor((by1 - by0) * inv_h) + 1;
        nz = (int)floor((bz1 - bz0) * inv_h) + 1;
    }

    int n_cells = nx * ny * nz;
    int32_t *h_offsets = (int32_t *)calloc((size_t)(n_cells + 1), sizeof(int32_t));
    int32_t *cell_of = (int32_t *)malloc((size_t)n_atoms * sizeof(int32_t));
    if (!h_offsets || !cell_of) {
        free(h_offsets);
        free(cell_of);
        return -1;
    }

    int32_t n_kept = 0;
    for (int64_t a = 0; a < n_atoms; ++a) {
        double x = h_sx[3 * a + 0];
        double y = h_sx[3 * a + 1];
        double z = h_sx[3 * a + 2];
        if (x < bx0 || x > bx1 || y < by0 || y > by1 || z < bz0 || z > bz1) {
            cell_of[a] = -1;
            continue;
        }
        int ix = (int)floor((x - bx0) * inv_h);
        int iy = (int)floor((y - by0) * inv_h);
        int iz = (int)floor((z - bz0) * inv_h);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        int c = (ix * ny + iy) * nz + iz;
        cell_of[a] = c;
        h_offsets[c + 1] += 1;
        n_kept += 1;
    }
    for (int c = 0; c < n_cells; ++c) h_offsets[c + 1] += h_offsets[c];

    int32_t *h_atoms = (int32_t *)malloc((size_t)(n_kept > 0 ? n_kept : 1) * sizeof(int32_t));
    int32_t *cursor = (int32_t *)malloc((size_t)n_cells * sizeof(int32_t));
    if (!h_atoms || !cursor) {
        free(h_offsets); free(cell_of); free(h_atoms); free(cursor);
        return -1;
    }
    memcpy(cursor, h_offsets, (size_t)n_cells * sizeof(int32_t));
    for (int64_t a = 0; a < n_atoms; ++a) {
        int c = cell_of[a];
        if (c >= 0) h_atoms[cursor[c]++] = (int32_t)a;
    }
    free(cell_of);
    free(cursor);

    cudaError_t e1 = cudaMalloc(&gcl->d_offsets, (size_t)(n_cells + 1) * sizeof(int32_t));
    cudaError_t e2 = (e1 == cudaSuccess)
        ? cudaMalloc(&gcl->d_atoms, (size_t)(n_kept > 0 ? n_kept : 1) * sizeof(int32_t))
        : e1;
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        if (gcl->d_offsets) cudaFree(gcl->d_offsets);
        if (gcl->d_atoms) cudaFree(gcl->d_atoms);
        free(h_offsets);
        free(h_atoms);
        return (int)(e1 != cudaSuccess ? e1 : e2);
    }
    cudaMemcpy(gcl->d_offsets, h_offsets, (size_t)(n_cells + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (n_kept > 0) {
        cudaMemcpy(gcl->d_atoms, h_atoms, (size_t)n_kept * sizeof(int32_t), cudaMemcpyHostToDevice);
    }
    free(h_offsets);
    free(h_atoms);

    gcl->ox = bx0; gcl->oy = by0; gcl->oz = bz0;
    gcl->inv_h = inv_h;
    gcl->nx = nx; gcl->ny = ny; gcl->nz = nz;
    gcl->k_rad = (int)ceil(r_max * inv_h + 1e-9);
    return 0;
}

static void free_gpu_cell_list(SnfGpuCellList *gcl) {
    if (gcl) {
        if (gcl->d_offsets) cudaFree(gcl->d_offsets);
        if (gcl->d_atoms) cudaFree(gcl->d_atoms);
        memset(gcl, 0, sizeof(SnfGpuCellList));
    }
}

/* =========================================================================
 * Device Info & Grid Context Exported Functions
 * ========================================================================= */
SNF_EXPORT int snf_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError(); /* clear sticky runtime error on CPU-only hosts */
        return 0;
    }
    return count;
}

SNF_EXPORT int snf_cuda_device_info(char *name_buf, int buf_len, int *cc_major, int *cc_minor) {
    int dev = 0;
    SNF_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    SNF_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    if (name_buf && buf_len > 0) {
        snprintf(name_buf, (size_t)buf_len, "%s", prop.name);
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    return 0;
}

SNF_EXPORT void* snf_cuda_grid_create(
    int nu, int nv, int nw, int64_t n_asu,
    const double *asu_xyz,
    const int32_t *full_to_asu,
    const int64_t *asu_reps,
    const int32_t *orbit_offsets,
    const int32_t *orbit_order,
    const double *orbit_mult,
    const double *stol2,
    const double *f_water_0,
    const double *f_H_0,
    const double *oz_kernels,
    const double *oz_dc,
    double cell_vol,
    double n_bulk
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)calloc(1, sizeof(SnfCudaGridCtx));
    if (!ctx) return NULL;

    ctx->nu = nu; ctx->nv = nv; ctx->nw = nw;
    ctx->nw_c = nw / 2 + 1;
    ctx->nvox = (int64_t)nu * nv * nw;
    ctx->ncplx = (int64_t)nu * nv * ctx->nw_c;
    ctx->n_asu = n_asu;
    ctx->cell_vol = cell_vol;
    ctx->n_bulk = n_bulk;
    for (int q = 0; q < 5; ++q) ctx->oz_dc[q] = oz_dc[q];

    if (n_asu > 0) {
        ctx->h_min_xyz[0] = ctx->h_max_xyz[0] = asu_xyz[0];
        ctx->h_min_xyz[1] = ctx->h_max_xyz[1] = asu_xyz[1];
        ctx->h_min_xyz[2] = ctx->h_max_xyz[2] = asu_xyz[2];
        for (int64_t p = 1; p < n_asu; ++p) {
            for (int d = 0; d < 3; ++d) {
                double v = asu_xyz[3 * p + d];
                if (v < ctx->h_min_xyz[d]) ctx->h_min_xyz[d] = v;
                if (v > ctx->h_max_xyz[d]) ctx->h_max_xyz[d] = v;
            }
        }
    }

    double h_blevels[SNF_N_BLEVELS];
    for (int k = 0; k < SNF_N_BLEVELS; ++k) {
        h_blevels[k] = 5.0 * pow(2.0, (double)(k - 3));
    }

    #define ALLOC_AND_COPY(dst, src, bytes)                                  \
        if (cudaMalloc(&(dst), (bytes)) != cudaSuccess ||                    \
            cudaMemcpy((dst), (src), (bytes), cudaMemcpyHostToDevice) != cudaSuccess) goto fail

    ALLOC_AND_COPY(ctx->d_asu_xyz, asu_xyz, (size_t)n_asu * 3 * sizeof(double));
    ALLOC_AND_COPY(ctx->d_full_to_asu, full_to_asu, (size_t)ctx->nvox * sizeof(int32_t));
    ALLOC_AND_COPY(ctx->d_asu_reps, asu_reps, (size_t)n_asu * sizeof(int64_t));
    ALLOC_AND_COPY(ctx->d_orbit_offsets, orbit_offsets, (size_t)(n_asu + 1) * sizeof(int32_t));
    ALLOC_AND_COPY(ctx->d_orbit_order, orbit_order, (size_t)ctx->nvox * sizeof(int32_t));
    ALLOC_AND_COPY(ctx->d_orbit_mult, orbit_mult, (size_t)n_asu * sizeof(double));
    ALLOC_AND_COPY(ctx->d_stol2, stol2, (size_t)ctx->ncplx * sizeof(double));
    ALLOC_AND_COPY(ctx->d_f_water_0, f_water_0, (size_t)ctx->ncplx * sizeof(double));
    ALLOC_AND_COPY(ctx->d_f_H_0, f_H_0, (size_t)ctx->ncplx * sizeof(double));
    ALLOC_AND_COPY(ctx->d_oz_kernels, oz_kernels, (size_t)5 * (size_t)ctx->ncplx * sizeof(double));
    ALLOC_AND_COPY(ctx->d_B_levels, h_blevels, SNF_N_BLEVELS * sizeof(double));
    #undef ALLOC_AND_COPY

    if (cudaMalloc(&ctx->d_scratch_r1, (size_t)ctx->nvox * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_scratch_r2, (size_t)ctx->nvox * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_scratch_c1, (size_t)ctx->ncplx * sizeof(cufftDoubleComplex)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_scratch_c2, (size_t)ctx->ncplx * sizeof(cufftDoubleComplex)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_red_blocks, 1024 * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc(&ctx->d_red_scalar, 16 * sizeof(double)) != cudaSuccess) goto fail;

    if (ensure_batch_plans_and_scratch(ctx, 1) != 0) goto fail;
    return ctx;

fail:
    /* Clean up partial allocations */
    if (ctx->d_asu_xyz) cudaFree(ctx->d_asu_xyz);
    if (ctx->d_full_to_asu) cudaFree(ctx->d_full_to_asu);
    if (ctx->d_asu_reps) cudaFree(ctx->d_asu_reps);
    if (ctx->d_orbit_offsets) cudaFree(ctx->d_orbit_offsets);
    if (ctx->d_orbit_order) cudaFree(ctx->d_orbit_order);
    if (ctx->d_orbit_mult) cudaFree(ctx->d_orbit_mult);
    if (ctx->d_stol2) cudaFree(ctx->d_stol2);
    if (ctx->d_f_water_0) cudaFree(ctx->d_f_water_0);
    if (ctx->d_f_H_0) cudaFree(ctx->d_f_H_0);
    if (ctx->d_oz_kernels) cudaFree(ctx->d_oz_kernels);
    if (ctx->d_B_levels) cudaFree(ctx->d_B_levels);
    if (ctx->d_scratch_r1) cudaFree(ctx->d_scratch_r1);
    if (ctx->d_scratch_r2) cudaFree(ctx->d_scratch_r2);
    if (ctx->d_scratch_c1) cudaFree(ctx->d_scratch_c1);
    if (ctx->d_scratch_c2) cudaFree(ctx->d_scratch_c2);
    if (ctx->d_red_blocks) cudaFree(ctx->d_red_blocks);
    if (ctx->d_red_scalar) cudaFree(ctx->d_red_scalar);
    if (ctx->d_batch_r) cudaFree(ctx->d_batch_r);
    if (ctx->d_batch_c) cudaFree(ctx->d_batch_c);
    free(ctx);
    return NULL;
}

SNF_EXPORT void snf_cuda_grid_destroy(void *ctx_ptr) {
    if (!ctx_ptr) return;
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    for (int b = 1; b <= SNF_MAX_BATCH; ++b) {
        if (ctx->has_d2z[b]) cufftDestroy(ctx->plan_d2z[b]);
        if (ctx->has_z2d[b]) cufftDestroy(ctx->plan_z2d[b]);
    }
    if (ctx->has_z2z_1) cufftDestroy(ctx->plan_z2z_1);

    cudaFree(ctx->d_asu_xyz);
    cudaFree(ctx->d_full_to_asu);
    cudaFree(ctx->d_asu_reps);
    cudaFree(ctx->d_orbit_offsets);
    cudaFree(ctx->d_orbit_order);
    cudaFree(ctx->d_orbit_mult);
    cudaFree(ctx->d_stol2);
    cudaFree(ctx->d_f_water_0);
    cudaFree(ctx->d_f_H_0);
    cudaFree(ctx->d_oz_kernels);
    cudaFree(ctx->d_B_levels);
    if (ctx->d_tet9_k) cudaFree(ctx->d_tet9_k);
    if (ctx->d_kcav) cudaFree(ctx->d_kcav);
    cudaFree(ctx->d_scratch_r1);
    cudaFree(ctx->d_scratch_r2);
    cudaFree(ctx->d_scratch_c1);
    cudaFree(ctx->d_scratch_c2);
    cudaFree(ctx->d_red_blocks);
    cudaFree(ctx->d_red_scalar);
    if (ctx->d_batch_r) cudaFree(ctx->d_batch_r);
    if (ctx->d_batch_c) cudaFree(ctx->d_batch_c);
    free(ctx);
}

SNF_EXPORT int snf_cuda_grid_upload_tet(
    void *ctx_ptr,
    const double *k0_cplx,
    const double *k1_cplx,
    const double *k2_cplx,
    double A_frust_0, double T_coop_0, double sat_nc_0
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    size_t one = (size_t)ctx->ncplx * sizeof(cufftDoubleComplex);
    if (!ctx->d_tet9_k) {
        SNF_CUDA_CHECK(cudaMalloc(&ctx->d_tet9_k, 9 * one));
    }
    SNF_CUDA_CHECK(cudaMemcpy(ctx->d_tet9_k + 0 * ctx->ncplx, k0_cplx, 1 * one, cudaMemcpyHostToDevice));
    SNF_CUDA_CHECK(cudaMemcpy(ctx->d_tet9_k + 1 * ctx->ncplx, k1_cplx, 3 * one, cudaMemcpyHostToDevice));
    SNF_CUDA_CHECK(cudaMemcpy(ctx->d_tet9_k + 4 * ctx->ncplx, k2_cplx, 5 * one, cudaMemcpyHostToDevice));
    ctx->A_frust_0 = A_frust_0;
    ctx->T_coop_0 = T_coop_0;
    ctx->sat_nc_0 = sat_nc_0;
    ctx->has_tet = true;
    return 0;
}

SNF_EXPORT int snf_cuda_grid_upload_cav(void *ctx_ptr, const double *kcav_cplx, double n_cav_bulk) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    size_t one = (size_t)ctx->ncplx * sizeof(cufftDoubleComplex);
    if (!ctx->d_kcav) {
        SNF_CUDA_CHECK(cudaMalloc(&ctx->d_kcav, one));
    }
    SNF_CUDA_CHECK(cudaMemcpy(ctx->d_kcav, kcav_cplx, one, cudaMemcpyHostToDevice));
    ctx->n_cav_bulk = n_cav_bulk;
    ctx->has_cav = true;
    return 0;
}

/* =========================================================================
 * Basic ASU Gather / Scatter & SpatialSmoother3D / Single-B Blur Kernels
 * ========================================================================= */
__global__ static void k_asu_to_full(const double *asu, const int32_t *full_to_asu,
                                     double scale, double *full, int64_t nvox) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nvox) {
        full[v] = scale * asu[full_to_asu[v]];
    }
}

__global__ static void k_asu_div_mult_to_full(const double *asu, const double *orbit_mult,
                                              const int32_t *full_to_asu, double scale,
                                              double *full, int64_t nvox) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nvox) {
        int32_t p = full_to_asu[v];
        full[v] = scale * asu[p] / orbit_mult[p];
    }
}

__global__ static void k_full_to_asu_grad(const double *full, const int32_t *orbit_offsets,
                                          const int32_t *orbit_order, double scale,
                                          double *asu_grad, int64_t n_asu) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_asu) {
        int32_t k0 = orbit_offsets[p];
        int32_t k1 = orbit_offsets[p + 1];
        double acc = 0.0;
        for (int32_t k = k0; k < k1; ++k) {
            acc += full[orbit_order[k]];
        }
        asu_grad[p] = scale * acc;
    }
}

__global__ static void k_full_to_asu_mean(const double *full, const int32_t *orbit_offsets,
                                          const int32_t *orbit_order, const double *orbit_mult,
                                          double scale, double *asu_mean, int64_t n_asu) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_asu) {
        int32_t k0 = orbit_offsets[p];
        int32_t k1 = orbit_offsets[p + 1];
        double acc = 0.0;
        for (int32_t k = k0; k < k1; ++k) {
            acc += full[orbit_order[k]];
        }
        asu_mean[p] = scale * (acc / orbit_mult[p]);
    }
}

__global__ static void k_gather_asu_reps(const double *full, const int64_t *asu_reps,
                                         const double *orbit_mult, int mult_flag,
                                         double scale, double *out_asu, int64_t n_asu) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_asu) {
        double v = scale * full[asu_reps[p]];
        if (mult_flag) v *= orbit_mult[p];
        out_asu[p] = v;
    }
}

__global__ static void k_mul_gauss_cplx(cufftDoubleComplex *F, const double *stol2,
                                        double B_smooth, int64_t ncplx) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < ncplx) {
        double g = exp(-B_smooth * stol2[c]);
        F[c].x *= g;
        F[c].y *= g;
    }
}

__global__ static void k_water_blur_accum(cufftDoubleComplex *F_acc,
                                          const cufftDoubleComplex *F_in,
                                          const double *f0, const double *stol2,
                                          double B_map, int add_mode, int64_t ncplx) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < ncplx) {
        double w = f0[c] * exp(-B_map * stol2[c]);
        if (add_mode) {
            F_acc[c].x += w * F_in[c].x;
            F_acc[c].y += w * F_in[c].y;
        } else {
            F_acc[c].x = w * F_in[c].x;
            F_acc[c].y = w * F_in[c].y;
        }
    }
}

__global__ static void k_scale_inplace(double *arr, double scale, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] *= scale;
}

SNF_EXPORT int snf_cuda_asu_to_full(void *ctx_ptr, const double *h_asu, double *h_full) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int rc = 0;
    int nb = (int)((ctx->nvox + 255) / 256);
    double *d_asu = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_asu, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_atf);
    SNF_CUDA_GOTO(cudaMemcpy(d_asu, h_asu, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_atf);
    k_asu_to_full<<<nb, 256>>>(d_asu, ctx->d_full_to_asu, 1.0, ctx->d_scratch_r1, ctx->nvox);
    SNF_CUDA_GOTO(cudaMemcpy(h_full, ctx->d_scratch_r1, (size_t)ctx->nvox * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_atf);
    rc = (int)cudaGetLastError();
cleanup_atf:
    if (d_asu) cudaFree(d_asu);
    return rc;
}

SNF_EXPORT int snf_cuda_full_to_asu_grad(void *ctx_ptr, const double *h_full, double *h_grad) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int rc = 0;
    int nb = (int)((ctx->n_asu + 255) / 256);
    double *d_out = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_out, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_ftag);
    SNF_CUDA_GOTO(cudaMemcpy(ctx->d_scratch_r1, h_full, (size_t)ctx->nvox * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_ftag);
    k_full_to_asu_grad<<<nb, 256>>>(ctx->d_scratch_r1, ctx->d_orbit_offsets, ctx->d_orbit_order, 1.0, d_out, ctx->n_asu);
    SNF_CUDA_GOTO(cudaMemcpy(h_grad, d_out, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_ftag);
    rc = (int)cudaGetLastError();
cleanup_ftag:
    if (d_out) cudaFree(d_out);
    return rc;
}

SNF_EXPORT int snf_cuda_full_to_asu_mean(void *ctx_ptr, const double *h_full, double *h_mean) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int rc = 0;
    int nb = (int)((ctx->n_asu + 255) / 256);
    double *d_out = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_out, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_ftam);
    SNF_CUDA_GOTO(cudaMemcpy(ctx->d_scratch_r1, h_full, (size_t)ctx->nvox * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_ftam);
    k_full_to_asu_mean<<<nb, 256>>>(ctx->d_scratch_r1, ctx->d_orbit_offsets, ctx->d_orbit_order, ctx->d_orbit_mult, 1.0, d_out, ctx->n_asu);
    SNF_CUDA_GOTO(cudaMemcpy(h_mean, d_out, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_ftam);
    rc = (int)cudaGetLastError();
cleanup_ftam:
    if (d_out) cudaFree(d_out);
    return rc;
}

SNF_EXPORT int snf_cuda_smooth_asu(void *ctx_ptr, const double *h_in_asu,
                                   double B_smooth, int is_adjoint, double *h_out_asu) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int rc = 0;
    int nb_v = (int)((ctx->nvox + 255) / 256);
    int nb_c = (int)((ctx->ncplx + 255) / 256);
    int nb_p = (int)((ctx->n_asu + 255) / 256);
    double inv_n = 1.0 / (double)ctx->nvox;
    double *d_asu = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_asu, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_sm);
    SNF_CUDA_GOTO(cudaMemcpy(d_asu, h_in_asu, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_sm);

    if (is_adjoint) {
        k_asu_div_mult_to_full<<<nb_v, 256>>>(d_asu, ctx->d_orbit_mult, ctx->d_full_to_asu, 1.0, ctx->d_scratch_r1, ctx->nvox);
    } else {
        k_asu_to_full<<<nb_v, 256>>>(d_asu, ctx->d_full_to_asu, 1.0, ctx->d_scratch_r1, ctx->nvox);
    }
    SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, ctx->d_scratch_c1), rc, cleanup_sm);
    k_mul_gauss_cplx<<<nb_c, 256>>>(ctx->d_scratch_c1, ctx->d_stol2, B_smooth, ctx->ncplx);
    SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c1, ctx->d_scratch_r2), rc, cleanup_sm);

    k_gather_asu_reps<<<nb_p, 256>>>(
        ctx->d_scratch_r2, ctx->d_asu_reps, ctx->d_orbit_mult, is_adjoint ? 1 : 0, inv_n, d_asu, ctx->n_asu
    );
    SNF_CUDA_GOTO(cudaMemcpy(h_out_asu, d_asu, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_sm);
    rc = (int)cudaGetLastError();
cleanup_sm:
    if (d_asu) cudaFree(d_asu);
    return rc;
}

SNF_EXPORT int snf_cuda_blur_single_b_fwd(
    void *ctx_ptr, const double *h_gO_bar, const double *h_gH_bar,
    double B_map, double *h_rho_3d, double *h_ghat_asu
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int rc = 0;
    int nb_v = (int)((ctx->nvox + 255) / 256);
    int nb_c = (int)((ctx->ncplx + 255) / 256);
    int nb_p = (int)((ctx->n_asu + 255) / 256);
    double inv_n = 1.0 / (double)ctx->nvox;
    double *d_asu = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_asu, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_bsb);
    SNF_CUDA_GOTO(cudaMemcpy(d_asu, h_gO_bar, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_bsb);

    k_asu_to_full<<<nb_v, 256>>>(d_asu, ctx->d_full_to_asu, ctx->n_bulk, ctx->d_scratch_r1, ctx->nvox);
    SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, ctx->d_scratch_c1), rc, cleanup_bsb);
    k_water_blur_accum<<<nb_c, 256>>>(ctx->d_scratch_c2, ctx->d_scratch_c1, ctx->d_f_water_0, ctx->d_stol2, B_map, 0, ctx->ncplx);

    if (h_gH_bar) {
        SNF_CUDA_GOTO(cudaMemcpy(d_asu, h_gH_bar, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_bsb);
        k_asu_to_full<<<nb_v, 256>>>(d_asu, ctx->d_full_to_asu, ctx->n_bulk, ctx->d_scratch_r1, ctx->nvox);
        SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, ctx->d_scratch_c1), rc, cleanup_bsb);
        k_water_blur_accum<<<nb_c, 256>>>(ctx->d_scratch_c2, ctx->d_scratch_c1, ctx->d_f_H_0, ctx->d_stol2, B_map, 1, ctx->ncplx);
    }

    SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c2, ctx->d_scratch_r2), rc, cleanup_bsb);
    k_scale_inplace<<<nb_v, 256>>>(ctx->d_scratch_r2, inv_n, ctx->nvox);

    if (h_rho_3d) {
        SNF_CUDA_GOTO(cudaMemcpy(h_rho_3d, ctx->d_scratch_r2, (size_t)ctx->nvox * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_bsb);
    }
    if (h_ghat_asu) {
        k_full_to_asu_mean<<<nb_p, 256>>>(
            ctx->d_scratch_r2, ctx->d_orbit_offsets, ctx->d_orbit_order, ctx->d_orbit_mult, 1.0 / 0.3344, d_asu, ctx->n_asu
        );
        SNF_CUDA_GOTO(cudaMemcpy(h_ghat_asu, d_asu, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_bsb);
    }
    rc = (int)cudaGetLastError();
cleanup_bsb:
    if (d_asu) cudaFree(d_asu);
    return rc;
}

/* =========================================================================
 * Spatial Atom-to-ASU Kernels (Cell-List + Exact Tiled Global d_min)
 * ========================================================================= */
__global__ static void k_eval_pmf_tensors(
    const double *pts, int64_t n_asu,
    const double *sx, const int32_t *st,
    double ox, double oy, double oz, double inv_h,
    int nx, int ny, int nz, int k_rad,
    const int32_t *offsets, const int32_t *atoms,
    int n_types, int include_hpol,
    float *phi_o_out, float *phi_h_out, float *steric_h_out
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    int n_feat = n_types * SNF_N_KNOTS;
    int nhf = 3 * SNF_N_HKNOTS;
    int two_type = (n_types == 2) ? 1 : 0;

    double acc_o[SNF_MAX_TYPES * SNF_N_KNOTS];
    double acc_h[3 * SNF_N_HKNOTS];
    for (int j = 0; j < n_feat; ++j) acc_o[j] = 0.0;
    if (include_hpol) {
        for (int j = 0; j < nhf; ++j) acc_h[j] = 0.0;
    }
    double lst_acc = 0.0;

    double px = pts[3 * p + 0];
    double py = pts[3 * p + 1];
    double pz = pts[3 * p + 2];

    int cx = (int)floor((px - ox) * inv_h);
    int cy = (int)floor((py - oy) * inv_h);
    int cz = (int)floor((pz - oz) * inv_h);

    int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
    int x1 = cx + k_rad; if (x1 >= nx) x1 = nx - 1;
    int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
    int y1 = cy + k_rad; if (y1 >= ny) y1 = ny - 1;
    int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
    int z1 = cz + k_rad; if (z1 >= nz) z1 = nz - 1;

    const double r_cut2 = SNF_R_CUT * SNF_R_CUT;
    for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
            int base_c = (ix * ny + iy) * nz;
            for (int iz = z0; iz <= z1; ++iz) {
                int c = base_c + iz;
                int32_t k_beg = offsets[c];
                int32_t k_end = offsets[c + 1];
                for (int32_t idx = k_beg; idx < k_end; ++idx) {
                    int32_t a = atoms[idx];
                    double dx = px - sx[3 * a + 0];
                    double dy = py - sx[3 * a + 1];
                    double dz = pz - sx[3 * a + 2];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > r_cut2) continue;
                    double d = sqrt(d2);
                    if (d > SNF_R_CUT) continue;
                    int ti = st[a];

                    if (ti >= 0 && ti < n_types) {
                        int kk[4];
                        double bw[4];
                        snf_d_bspline4(d, SNF_R_MIN, SNF_DR, SNF_N_KNOTS, kk, bw);
                        double *row = acc_o + ti * SNF_N_KNOTS;
                        for (int q = 0; q < 4; ++q) {
                            if (kk[q] < SNF_N_KNOTS) row[kk[q]] += bw[q];
                        }
                    }

                    if (include_hpol && (two_type || ti < 10)) {
                        int is_h = (!two_type) && (ti == 4 || ti == 5 || ti == 8);
                        double r_cl = is_h ? 1.25 : 1.55;
                        if (d < r_cl + 0.80) {
                            lst_acc += snf_d_neg_logaddexp0(-(d - r_cl) / 0.12);
                        }
                        int is_acc = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2);
                        if (is_acc && d < SNF_RH_CUT) {
                            int hk[4];
                            double hb[4];
                            snf_d_bspline4(d, SNF_RH_MIN, SNF_DRH, SNF_N_HKNOTS, hk, hb);
                            double *hrow = acc_h + ti * SNF_N_HKNOTS;
                            for (int q = 0; q < 4; ++q) {
                                if (hk[q] < SNF_N_HKNOTS) hrow[hk[q]] += hb[q];
                            }
                        }
                    }
                }
            }
        }
    }

    float *out_o = phi_o_out + p * (int64_t)n_feat;
    for (int j = 0; j < n_feat; ++j) out_o[j] = (float)acc_o[j];
    if (include_hpol && phi_h_out) {
        float *out_h = phi_h_out + p * (int64_t)nhf;
        for (int j = 0; j < nhf; ++j) out_h[j] = (float)acc_h[j];
    }
    if (include_hpol && steric_h_out) {
        steric_h_out[p] = (float)exp(lst_acc);
    }
}

SNF_EXPORT int snf_cuda_eval_pmf_tensors(
    void *ctx_ptr, const double *sx, const int32_t *st, int64_t n_atoms,
    int n_types, int include_hpol,
    float *h_phi_o, float *h_phi_h, float *h_steric_h
) {
    if (n_types < 1 || n_types > SNF_MAX_TYPES) return -2;
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    int n_feat = n_types * SNF_N_KNOTS;
    int nhf = 3 * SNF_N_HKNOTS;

    if (n_atoms <= 0) {
        memset(h_phi_o, 0, (size_t)n_asu * (size_t)n_feat * sizeof(float));
        if (include_hpol && h_phi_h) memset(h_phi_h, 0, (size_t)n_asu * (size_t)nhf * sizeof(float));
        if (include_hpol && h_steric_h) {
            for (int64_t p = 0; p < n_asu; ++p) h_steric_h[p] = 1.0f;
        }
        return 0;
    }

    SnfGpuCellList gcl;
    int rc = build_and_upload_cell_list(ctx, sx, n_atoms, SNF_R_CUT, &gcl);
    if (rc != 0) return rc;

    double *d_sx = NULL;
    int32_t *d_st = NULL;
    float *d_po = NULL, *d_ph = NULL, *d_sh = NULL;

    cudaError_t err = cudaMalloc(&d_sx, (size_t)n_atoms * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_st, (size_t)n_atoms * sizeof(int32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_po, (size_t)n_asu * (size_t)n_feat * sizeof(float));
    if (err == cudaSuccess && include_hpol && h_phi_h) err = cudaMalloc(&d_ph, (size_t)n_asu * (size_t)nhf * sizeof(float));
    if (err == cudaSuccess && include_hpol && h_steric_h) err = cudaMalloc(&d_sh, (size_t)n_asu * sizeof(float));
    if (err != cudaSuccess) {
        cudaFree(d_sx); cudaFree(d_st); cudaFree(d_po); cudaFree(d_ph); cudaFree(d_sh);
        free_gpu_cell_list(&gcl);
        return (int)err;
    }

    cudaMemcpy(d_sx, sx, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, st, (size_t)n_atoms * sizeof(int32_t), cudaMemcpyHostToDevice);

    int nb = (int)((n_asu + 127) / 128);
    k_eval_pmf_tensors<<<nb, 128>>>(
        ctx->d_asu_xyz, n_asu, d_sx, d_st,
        gcl.ox, gcl.oy, gcl.oz, gcl.inv_h, gcl.nx, gcl.ny, gcl.nz, gcl.k_rad,
        gcl.d_offsets, gcl.d_atoms, n_types, include_hpol,
        d_po, d_ph, d_sh
    );

    cudaMemcpy(h_phi_o, d_po, (size_t)n_asu * (size_t)n_feat * sizeof(float), cudaMemcpyDeviceToHost);
    if (include_hpol && h_phi_h) cudaMemcpy(h_phi_h, d_ph, (size_t)n_asu * (size_t)nhf * sizeof(float), cudaMemcpyDeviceToHost);
    if (include_hpol && h_steric_h) cudaMemcpy(h_steric_h, d_sh, (size_t)n_asu * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_sx); cudaFree(d_st); cudaFree(d_po); cudaFree(d_ph); cudaFree(d_sh);
    free_gpu_cell_list(&gcl);
    return (int)cudaGetLastError();
}

__global__ static void k_eval_pmf_direct(
    const double *pts, int64_t n_asu,
    const double *sx, const int32_t *st,
    double ox, double oy, double oz, double inv_h,
    int nx, int ny, int nz, int k_rad,
    const int32_t *offsets, const int32_t *atoms,
    int n_types, int include_hpol,
    const double *w_pmf_pad, const double *w_h_pad,
    double *u_out, double *lst_out, double *rh_out
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    int two_type = (n_types == 2) ? 1 : 0;
    const int stride_o = SNF_N_KNOTS + 3;
    const int stride_h = SNF_N_HKNOTS + 3;
    const double r_cut2 = SNF_R_CUT * SNF_R_CUT;

    double u_acc = 0.0, lst_acc = 0.0, rh_acc = 0.0;
    double px = pts[3 * p + 0];
    double py = pts[3 * p + 1];
    double pz = pts[3 * p + 2];

    int cx = (int)floor((px - ox) * inv_h);
    int cy = (int)floor((py - oy) * inv_h);
    int cz = (int)floor((pz - oz) * inv_h);

    int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
    int x1 = cx + k_rad; if (x1 >= nx) x1 = nx - 1;
    int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
    int y1 = cy + k_rad; if (y1 >= ny) y1 = ny - 1;
    int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
    int z1 = cz + k_rad; if (z1 >= nz) z1 = nz - 1;

    for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
            int base_c = (ix * ny + iy) * nz;
            for (int iz = z0; iz <= z1; ++iz) {
                int c = base_c + iz;
                int32_t k_beg = offsets[c];
                int32_t k_end = offsets[c + 1];
                for (int32_t idx = k_beg; idx < k_end; ++idx) {
                    int32_t a = atoms[idx];
                    double dx = px - sx[3 * a + 0];
                    double dy = py - sx[3 * a + 1];
                    double dz = pz - sx[3 * a + 2];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > r_cut2) continue;
                    double d = sqrt(d2);
                    if (d > SNF_R_CUT) continue;
                    int ti = st[a];

                    if (ti >= 0 && ti < n_types) {
                        int kk[4];
                        double bw[4];
                        snf_d_bspline4(d, SNF_R_MIN, SNF_DR, SNF_N_KNOTS, kk, bw);
                        const double *wrow = w_pmf_pad + ti * stride_o;
                        u_acc += wrow[kk[0]] * bw[0] + wrow[kk[1]] * bw[1]
                               + wrow[kk[2]] * bw[2] + wrow[kk[3]] * bw[3];
                    }

                    if (include_hpol && (two_type || ti < 10)) {
                        int is_h = (!two_type) && (ti == 4 || ti == 5 || ti == 8);
                        double r_cl = is_h ? 1.25 : 1.55;
                        if (d < r_cl + 0.80) {
                            lst_acc += snf_d_neg_logaddexp0(-(d - r_cl) / 0.12);
                        }
                        int is_acc = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2);
                        if (is_acc && d < SNF_RH_CUT && w_h_pad) {
                            int hk[4];
                            double hb[4];
                            snf_d_bspline4(d, SNF_RH_MIN, SNF_DRH, SNF_N_HKNOTS, hk, hb);
                            const double *hwrow = w_h_pad + ti * stride_h;
                            rh_acc += hwrow[hk[0]] * hb[0] + hwrow[hk[1]] * hb[1]
                                    + hwrow[hk[2]] * hb[2] + hwrow[hk[3]] * hb[3];
                        }
                    }
                }
            }
        }
    }

    u_out[p] = u_acc;
    if (include_hpol && lst_out) lst_out[p] = lst_acc;
    if (include_hpol && rh_out) rh_out[p] = rh_acc;
}

SNF_EXPORT int snf_cuda_eval_pmf_direct(
    void *ctx_ptr, const double *sx, const int32_t *st, int64_t n_atoms,
    int n_types, int include_hpol,
    const double *w_pmf_pad, const double *w_h_pad,
    double *h_u, double *h_lst, double *h_rh
) {
    if (n_types < 1 || n_types > SNF_MAX_TYPES) return -2;
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    if (n_atoms <= 0) {
        memset(h_u, 0, (size_t)n_asu * sizeof(double));
        if (include_hpol && h_lst) memset(h_lst, 0, (size_t)n_asu * sizeof(double));
        if (include_hpol && h_rh) memset(h_rh, 0, (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfGpuCellList gcl;
    int rc = build_and_upload_cell_list(ctx, sx, n_atoms, SNF_R_CUT, &gcl);
    if (rc != 0) return rc;

    double *d_sx = NULL, *d_wp = NULL, *d_wh = NULL;
    double *d_u = NULL, *d_lst = NULL, *d_rh = NULL;
    int32_t *d_st = NULL;

    cudaError_t err = cudaMalloc(&d_sx, (size_t)n_atoms * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_st, (size_t)n_atoms * sizeof(int32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_wp, (size_t)n_types * (SNF_N_KNOTS + 3) * sizeof(double));
    if (err == cudaSuccess && include_hpol && w_h_pad) err = cudaMalloc(&d_wh, 3 * (SNF_N_HKNOTS + 3) * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_u, (size_t)n_asu * sizeof(double));
    if (err == cudaSuccess && include_hpol && h_lst) err = cudaMalloc(&d_lst, (size_t)n_asu * sizeof(double));
    if (err == cudaSuccess && include_hpol && h_rh) err = cudaMalloc(&d_rh, (size_t)n_asu * sizeof(double));
    if (err != cudaSuccess) {
        cudaFree(d_sx); cudaFree(d_st); cudaFree(d_wp); cudaFree(d_wh);
        cudaFree(d_u); cudaFree(d_lst); cudaFree(d_rh);
        free_gpu_cell_list(&gcl);
        return (int)err;
    }

    cudaMemcpy(d_sx, sx, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, st, (size_t)n_atoms * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wp, w_pmf_pad, (size_t)n_types * (SNF_N_KNOTS + 3) * sizeof(double), cudaMemcpyHostToDevice);
    if (include_hpol && w_h_pad) {
        cudaMemcpy(d_wh, w_h_pad, 3 * (SNF_N_HKNOTS + 3) * sizeof(double), cudaMemcpyHostToDevice);
    }

    int nb = (int)((n_asu + 255) / 256);
    k_eval_pmf_direct<<<nb, 256>>>(
        ctx->d_asu_xyz, n_asu, d_sx, d_st,
        gcl.ox, gcl.oy, gcl.oz, gcl.inv_h, gcl.nx, gcl.ny, gcl.nz, gcl.k_rad,
        gcl.d_offsets, gcl.d_atoms, n_types, include_hpol, d_wp, d_wh,
        d_u, d_lst, d_rh
    );

    cudaMemcpy(h_u, d_u, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost);
    if (include_hpol && h_lst) cudaMemcpy(h_lst, d_lst, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost);
    if (include_hpol && h_rh) cudaMemcpy(h_rh, d_rh, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_sx); cudaFree(d_st); cudaFree(d_wp); cudaFree(d_wh);
    cudaFree(d_u); cudaFree(d_lst); cudaFree(d_rh);
    free_gpu_cell_list(&gcl);
    return (int)cudaGetLastError();
}

__global__ static void k_eval_cage_pin(
    const double *pts, int64_t n_asu,
    const double *sx, const int32_t *st, const double *sd,
    double ox, double oy, double oz, double inv_h,
    int nx, int ny, int nz, int k_rad,
    const int32_t *offsets, const int32_t *atoms,
    int two_type, double *out18
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    double S0 = 0.0, S1x = 0.0, S1y = 0.0, S1z = 0.0;
    double Mxx = 0.0, Myy = 0.0, Mzz = 0.0, Mxy = 0.0, Mxz = 0.0, Myz = 0.0;
    double L_pol = 0.0, L_pos = 0.0, B_pos1 = 0.0, B_pos2 = 0.0, L_lp = 0.0;
    double lgate = 0.0, tpin_hv = 0.0, pnear_raw = 0.0;

    double px = pts[3 * p + 0];
    double py = pts[3 * p + 1];
    double pz = pts[3 * p + 2];

    int cx = (int)floor((px - ox) * inv_h);
    int cy = (int)floor((py - oy) * inv_h);
    int cz = (int)floor((pz - oz) * inv_h);

    int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
    int x1 = cx + k_rad; if (x1 >= nx) x1 = nx - 1;
    int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
    int y1 = cy + k_rad; if (y1 >= ny) y1 = ny - 1;
    int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
    int z1 = cz + k_rad; if (z1 >= nz) z1 = nz - 1;

    const double cage_cut2 = SNF_CAGE_CUT * SNF_CAGE_CUT;
    for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
            int base_c = (ix * ny + iy) * nz;
            for (int iz = z0; iz <= z1; ++iz) {
                int c = base_c + iz;
                int32_t k_beg = offsets[c];
                int32_t k_end = offsets[c + 1];
                for (int32_t idx = k_beg; idx < k_end; ++idx) {
                    int32_t a = atoms[idx];
                    double rx = px - sx[3 * a + 0];
                    double ry = py - sx[3 * a + 1];
                    double rz = pz - sx[3 * a + 2];
                    double d2 = rx * rx + ry * ry + rz * rz;
                    if (d2 > cage_cut2) continue;

                    int ti = st[a];
                    double rcut_a = SNF_CAGE_CUT;
                    if (!two_type) {
                        if (ti == 4 || ti == 5) rcut_a = 2.86;
                        else if (ti == 8) rcut_a = 2.08;
                        else if (ti >= 10) rcut_a = 2.96;
                    }
                    if (d2 > rcut_a * rcut_a) continue;

                    double d = sqrt(d2);
                    if (d < 1e-6) d = 1e-6;

                    if (two_type || ti < 10) {
                        int is_h = (!two_type) && (ti == 4 || ti == 5 || ti == 8);
                        double r_st = is_h ? 1.32 : 2.05;
                        if (d < r_st + 0.75) {
                            double tap_cl = snf_d_cos_taper(d, r_st + 0.35, r_st + 0.75);
                            lgate += snf_d_neg_logaddexp0(-(d - r_st) / 0.14) * tap_cl;
                        }
                        if (!is_h && d < SNF_CAGE_CUT) {
                            double inv_d = 1.0 / d;
                            double ux = rx * inv_d, uy = ry * inv_d, uz = rz * inv_d;
                            double tap_hv = snf_d_cos_taper(d, 4.10, SNF_CAGE_CUT);
                            double zw = (d - 3.35) / 0.75;
                            double w_wall = exp(-0.5 * zw * zw) * snf_d_sigmoid((d - 2.05) / 0.15) * tap_hv;
                            S0 += w_wall;
                            S1x += w_wall * ux; S1y += w_wall * uy; S1z += w_wall * uz;
                            Mxx += w_wall * ux * ux; Myy += w_wall * uy * uy; Mzz += w_wall * uz * uz;
                            Mxy += w_wall * ux * uy; Mxz += w_wall * ux * uz; Myz += w_wall * uy * uz;
                            pnear_raw += snf_d_sigmoid((4.40 - d) / 0.45) * tap_hv;

                            int pol_hv = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2 || ti == 3);
                            if (pol_hv && d < 4.15) {
                                tpin_hv += snf_d_sigmoid((3.25 - d) / 0.20)
                                         * snf_d_sigmoid((d - 2.25) / 0.15)
                                         * snf_d_cos_taper(d, 3.65, 4.15);
                            }
                        }
                    }

                    if (!two_type) {
                        if ((ti == 4 || ti == 5) && d < 2.85) {
                            double tap_d = snf_d_cos_taper(d, 2.40, 2.85);
                            double bx = sd[3 * a + 0], by = sd[3 * a + 1], bz = sd[3 * a + 2];
                            double b2 = bx * bx + by * by + bz * bz;
                            double ct = 0.75;
                            if (b2 > 0.25) {
                                ct = (bx * rx + by * ry + bz * rz) / d;
                                if (ct < 0.0) ct = 0.0;
                            }
                            double ct2 = ct * ct;
                            double ct4 = ct2 * ct2;
                            double ct6 = ct4 * ct2;
                            if (ti == 4) {
                                double zd = (d - 1.86) / 0.24;
                                L_pol += ct6 * exp(-0.5 * zd * zd) * tap_d;
                            } else {
                                double zd = (d - 1.80) / 0.25;
                                L_pos += ct6 * exp(-0.5 * zd * zd) * tap_d;
                                double zb = (d - 1.92) / 0.36;
                                double b5 = ct4 * exp(-0.5 * zb * zb) * tap_d;
                                B_pos1 += b5;
                                B_pos2 += b5 * b5;
                            }
                        } else if (ti >= 10 && d < 2.95) {
                            double tap_lp = snf_d_cos_taper(d, 2.50, 2.95);
                            double bx = sd[3 * a + 0], by = sd[3 * a + 1], bz = sd[3 * a + 2];
                            double b2 = bx * bx + by * by + bz * bz;
                            double vx = rx + SNF_D_LP * bx;
                            double vy = ry + SNF_D_LP * by;
                            double vz = rz + SNF_D_LP * bz;
                            double r_par = sqrt(vx * vx + vy * vy + vz * vz);
                            if (r_par < 1e-6) r_par = 1e-6;
                            double ctl = 0.75;
                            if (b2 > 0.25) {
                                ctl = (bx * vx + by * vy + bz * vz) / r_par;
                                if (ctl < 0.0) ctl = 0.0;
                            }
                            double ctl2 = ctl * ctl;
                            double ctl6 = ctl2 * ctl2 * ctl2;
                            double zp = (r_par - 2.76) / 0.25;
                            L_lp += ctl6 * exp(-0.5 * zp * zp) * tap_lp;
                        }
                    }
                }
            }
        }
    }

    out18[0 * n_asu + p] = S0;   out18[1 * n_asu + p] = S1x;  out18[2 * n_asu + p] = S1y;
    out18[3 * n_asu + p] = S1z;  out18[4 * n_asu + p] = Mxx;  out18[5 * n_asu + p] = Myy;
    out18[6 * n_asu + p] = Mzz;  out18[7 * n_asu + p] = Mxy;  out18[8 * n_asu + p] = Mxz;
    out18[9 * n_asu + p] = Myz;  out18[10 * n_asu + p] = L_pol; out18[11 * n_asu + p] = L_pos;
    out18[12 * n_asu + p] = B_pos1; out18[13 * n_asu + p] = B_pos2; out18[14 * n_asu + p] = L_lp;
    out18[15 * n_asu + p] = lgate; out18[16 * n_asu + p] = tpin_hv; out18[17 * n_asu + p] = pnear_raw;
}

SNF_EXPORT int snf_cuda_eval_cage_pin_additive(
    void *ctx_ptr, const double *sx, const int32_t *st, const double *sd,
    int64_t n_atoms, int two_type, double *h_out18
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    if (n_atoms <= 0) {
        memset(h_out18, 0, (size_t)18 * (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfGpuCellList gcl;
    int rc = build_and_upload_cell_list(ctx, sx, n_atoms, SNF_CAGE_CUT, &gcl);
    if (rc != 0) return rc;

    double *d_sx = NULL, *d_sd = NULL, *d_out = NULL;
    int32_t *d_st = NULL;
    cudaError_t err = cudaMalloc(&d_sx, (size_t)n_atoms * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_st, (size_t)n_atoms * sizeof(int32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_sd, (size_t)n_atoms * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_out, (size_t)18 * (size_t)n_asu * sizeof(double));
    if (err != cudaSuccess) {
        cudaFree(d_sx); cudaFree(d_st); cudaFree(d_sd); cudaFree(d_out);
        free_gpu_cell_list(&gcl);
        return (int)err;
    }

    cudaMemcpy(d_sx, sx, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, st, (size_t)n_atoms * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sd, sd, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice);

    int nb = (int)((n_asu + 255) / 256);
    k_eval_cage_pin<<<nb, 256>>>(
        ctx->d_asu_xyz, n_asu, d_sx, d_st, d_sd,
        gcl.ox, gcl.oy, gcl.oz, gcl.inv_h, gcl.nx, gcl.ny, gcl.nz, gcl.k_rad,
        gcl.d_offsets, gcl.d_atoms, two_type, d_out
    );
    cudaMemcpy(h_out18, d_out, (size_t)18 * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_sx); cudaFree(d_st); cudaFree(d_sd); cudaFree(d_out);
    free_gpu_cell_list(&gcl);
    return (int)cudaGetLastError();
}

__global__ static void k_eval_epol(
    const double *pts, int64_t n_asu,
    const double *se, const int32_t *st_e, const double *sq_e,
    double ox, double oy, double oz, double inv_h,
    int nx, int ny, int nz, int k_rad,
    const int32_t *offsets, const int32_t *atoms,
    double *out5
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    double ex = 0.0, ey = 0.0, ez = 0.0, es = 0.0, lg = 0.0;
    double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];

    int cx = (int)floor((px - ox) * inv_h);
    int cy = (int)floor((py - oy) * inv_h);
    int cz = (int)floor((pz - oz) * inv_h);

    int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
    int x1 = cx + k_rad; if (x1 >= nx) x1 = nx - 1;
    int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
    int y1 = cy + k_rad; if (y1 >= ny) y1 = ny - 1;
    int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
    int z1 = cz + k_rad; if (z1 >= nz) z1 = nz - 1;

    const double e_cut2 = SNF_E_CUT * SNF_E_CUT;
    for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
            int base_c = (ix * ny + iy) * nz;
            for (int iz = z0; iz <= z1; ++iz) {
                int c = base_c + iz;
                int32_t k_beg = offsets[c];
                int32_t k_end = offsets[c + 1];
                for (int32_t idx = k_beg; idx < k_end; ++idx) {
                    int32_t a = atoms[idx];
                    double rx = px - se[3 * a + 0];
                    double ry = py - se[3 * a + 1];
                    double rz = pz - se[3 * a + 2];
                    double d2 = rx * rx + ry * ry + rz * rz;
                    if (d2 > e_cut2) continue;
                    double d = sqrt(d2);
                    if (d < 1e-6) d = 1e-6;

                    int te = st_e[a];
                    double r_st = (te == 4 || te == 5 || te == 8) ? 1.35 : 2.05;
                    if (d < r_st + 0.75) {
                        lg += snf_d_neg_logaddexp0(-(d - r_st) / 0.14);
                    }

                    double q = sq_e[a];
                    if (fabs(q) > 1e-4) {
                        double u_th = d / SNF_A_THOLE;
                        double f_thole = 1.0 - (1.0 + u_th + 0.5 * u_th * u_th) * exp(-u_th);
                        double eyuk = exp(-d / SNF_LAMBDA_DEBYE) * (1.0 / (d * d) + 1.0 / (SNF_LAMBDA_DEBYE * d));
                        double e_sc = (q * f_thole * eyuk) / (SNF_E_UNIT * d);
                        ex += e_sc * rx;
                        ey += e_sc * ry;
                        ez += e_sc * rz;
                        double em = e_sc * d;
                        es += em * em;
                    }
                }
            }
        }
    }

    out5[0 * n_asu + p] = ex;
    out5[1 * n_asu + p] = ey;
    out5[2 * n_asu + p] = ez;
    out5[3 * n_asu + p] = es;
    out5[4 * n_asu + p] = lg;
}

SNF_EXPORT int snf_cuda_eval_epol_additive(
    void *ctx_ptr, const double *se, const int32_t *st_e, const double *sq_e,
    int64_t n_atoms, double *h_out5
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    if (n_atoms <= 0) {
        memset(h_out5, 0, (size_t)5 * (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfGpuCellList gcl;
    int rc = build_and_upload_cell_list(ctx, se, n_atoms, SNF_E_CUT, &gcl);
    if (rc != 0) return rc;

    double *d_se = NULL, *d_sq = NULL, *d_out = NULL;
    int32_t *d_st = NULL;
    cudaError_t err = cudaMalloc(&d_se, (size_t)n_atoms * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_st, (size_t)n_atoms * sizeof(int32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_sq, (size_t)n_atoms * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_out, (size_t)5 * (size_t)n_asu * sizeof(double));
    if (err != cudaSuccess) {
        cudaFree(d_se); cudaFree(d_st); cudaFree(d_sq); cudaFree(d_out);
        free_gpu_cell_list(&gcl);
        return (int)err;
    }

    cudaMemcpy(d_se, se, (size_t)n_atoms * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_st, st_e, (size_t)n_atoms * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sq, sq_e, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice);

    int nb = (int)((n_asu + 255) / 256);
    k_eval_epol<<<nb, 256>>>(
        ctx->d_asu_xyz, n_asu, d_se, d_st, d_sq,
        gcl.ox, gcl.oy, gcl.oz, gcl.inv_h, gcl.nx, gcl.ny, gcl.nz, gcl.k_rad,
        gcl.d_offsets, gcl.d_atoms, d_out
    );
    cudaMemcpy(h_out5, d_out, (size_t)5 * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_se); cudaFree(d_st); cudaFree(d_sq); cudaFree(d_out);
    free_gpu_cell_list(&gcl);
    return (int)cudaGetLastError();
}

__global__ static void k_eval_sol_hb(
    const double *pts, int64_t n_asu, const double *sp,
    double ox, double oy, double oz, double inv_h,
    int nx, int ny, int nz, int k_rad,
    const int32_t *offsets, const int32_t *atoms,
    double norm_vox, double inv_sig2, double *out
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    double acc = 0.0;
    double px = pts[3 * p + 0], py = pts[3 * p + 1], pz = pts[3 * p + 2];
    int cx = (int)floor((px - ox) * inv_h);
    int cy = (int)floor((py - oy) * inv_h);
    int cz = (int)floor((pz - oz) * inv_h);

    int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
    int x1 = cx + k_rad; if (x1 >= nx) x1 = nx - 1;
    int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
    int y1 = cy + k_rad; if (y1 >= ny) y1 = ny - 1;
    int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
    int z1 = cz + k_rad; if (z1 >= nz) z1 = nz - 1;

    const double r_cut2 = 1.50 * 1.50;
    for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
            int base_c = (ix * ny + iy) * nz;
            for (int iz = z0; iz <= z1; ++iz) {
                int c = base_c + iz;
                int32_t k_beg = offsets[c];
                int32_t k_end = offsets[c + 1];
                for (int32_t idx = k_beg; idx < k_end; ++idx) {
                    int32_t a = atoms[idx];
                    double dx = px - sp[3 * a + 0];
                    double dy = py - sp[3 * a + 1];
                    double dz = pz - sp[3 * a + 2];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= r_cut2) acc += norm_vox * exp(-0.5 * d2 * inv_sig2);
                }
            }
        }
    }
    out[p] = acc;
}

SNF_EXPORT int snf_cuda_eval_sol_hb(
    void *ctx_ptr, const double *sp, int64_t n_pol, double vox_vol, double *h_sol_hb
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    if (n_pol <= 0) {
        memset(h_sol_hb, 0, (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfGpuCellList gcl;
    int rc = build_and_upload_cell_list(ctx, sp, n_pol, 1.50, &gcl);
    if (rc != 0) return rc;

    double *d_sp = NULL, *d_out = NULL;
    cudaError_t err = cudaMalloc(&d_sp, (size_t)n_pol * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_out, (size_t)n_asu * sizeof(double));
    if (err != cudaSuccess) {
        cudaFree(d_sp); cudaFree(d_out); free_gpu_cell_list(&gcl);
        return (int)err;
    }
    cudaMemcpy(d_sp, sp, (size_t)n_pol * 3 * sizeof(double), cudaMemcpyHostToDevice);

    const double sig_b = 0.40;
    const double norm_vox = vox_vol / pow(2.0 * M_PI * sig_b * sig_b, 1.5);
    int nb = (int)((n_asu + 255) / 256);
    k_eval_sol_hb<<<nb, 256>>>(
        ctx->d_asu_xyz, n_asu, d_sp,
        gcl.ox, gcl.oy, gcl.oz, gcl.inv_h, gcl.nx, gcl.ny, gcl.nz, gcl.k_rad,
        gcl.d_offsets, gcl.d_atoms, norm_vox, 1.0 / (sig_b * sig_b), d_out
    );
    cudaMemcpy(h_sol_hb, d_out, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_sp); cudaFree(d_out);
    free_gpu_cell_list(&gcl);
    return (int)cudaGetLastError();
}

/* Cell-list 5.30 A mobility + chunked fallback d_min (eliminates O(n_asu*n_hv) WDDM timeout risk) */
__global__ static void k_eval_mobility_cell(
    const double *pts, int64_t p_offset, int64_t p_count,
    const double *sx_hv, const double *sb_hv, const int32_t *spol_hv, int64_t n_hv,
    double ox, double oy, double oz, double inv_h,
    int nx, int ny, int nz, int k_rad,
    const int32_t *offsets, const int32_t *atoms,
    double *d_min_out, double *b_prot_out, double *b_tb32_out, double *n_teth_out
) {
    int64_t loc = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (loc >= p_count) return;
    int64_t p = p_offset + loc;

    double px = pts[3 * p + 0];
    double py = pts[3 * p + 1];
    double pz = pts[3 * p + 2];

    double best_d2 = 1e30;
    int64_t best_j = 0;
    double w_sum = 0.0, wb_sum = 0.0;
    double wtb_sum = 0.0, wbtb_sum = 0.0;
    double nteth = 0.0;
    const double r_cell2 = 5.30 * 5.30;
    const double r_pair2 = 5.20 * 5.20;

    int cx = (int)floor((px - ox) * inv_h);
    int cy = (int)floor((py - oy) * inv_h);
    int cz = (int)floor((pz - oz) * inv_h);

    int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
    int x1 = cx + k_rad; if (x1 >= nx) x1 = nx - 1;
    int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
    int y1 = cy + k_rad; if (y1 >= ny) y1 = ny - 1;
    int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
    int z1 = cz + k_rad; if (z1 >= nz) z1 = nz - 1;

    for (int ix = x0; ix <= x1; ++ix) {
        for (int iy = y0; iy <= y1; ++iy) {
            int base_c = (ix * ny + iy) * nz;
            for (int iz = z0; iz <= z1; ++iz) {
                int c = base_c + iz;
                int32_t k_beg = offsets[c];
                int32_t k_end = offsets[c + 1];
                for (int32_t idx = k_beg; idx < k_end; ++idx) {
                    int32_t a = atoms[idx];
                    double dx = px - sx_hv[3 * a + 0];
                    double dy = py - sx_hv[3 * a + 1];
                    double dz = pz - sx_hv[3 * a + 2];
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_j = a;
                    }
                    if (d2 <= r_pair2) {
                        double d = sqrt(d2);
                        if (d <= 5.20) {
                            double bi = sb_hv[a];
                            double b_cl = (bi > 2.0) ? bi : 2.0;
                            double inv_b = 20.0 / (b_cl + 10.0);
                            double s_stiff = (spol_hv[a] ? 2.0 : 1.0) * (inv_b * inv_b);

                            double dm24 = (d > 2.4) ? (d - 2.4) : 0.0;
                            double w_c = exp(-dm24 / 0.65) * snf_d_sigmoid((3.8 - d) / 0.30) * s_stiff;
                            w_sum += w_c;
                            wb_sum += w_c * bi;

                            double w_tb = snf_d_sigmoid((3.2 - d) / 0.18) * s_stiff;
                            wtb_sum += w_tb;
                            wbtb_sum += w_tb * bi;

                            if (spol_hv[a]) {
                                nteth += snf_d_sigmoid((3.25 - d) / 0.20)
                                       * snf_d_sigmoid((d - 2.25) / 0.15);
                            }
                        }
                    }
                }
            }
        }
    }

    if (best_d2 > r_cell2) {
        /* Exact global nearest neighbor only for distant bulk voxels (> 5.30 A) */
        for (int64_t j = 0; j < n_hv; ++j) {
            double dx = px - sx_hv[3 * j + 0];
            double dy = py - sx_hv[3 * j + 1];
            double dz = pz - sx_hv[3 * j + 2];
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_j = j;
            }
        }
    }

    double b_near = sb_hv[best_j];
    d_min_out[p] = sqrt(best_d2);
    b_prot_out[p] = (wb_sum + 1e-3 * b_near) / (w_sum + 1e-3);
    b_tb32_out[p] = (wbtb_sum + 1e-3 * b_near) / (wtb_sum + 1e-3);
    n_teth_out[p] = nteth;
}

SNF_EXPORT int snf_cuda_eval_mobility(
    void *ctx_ptr, const double *sx_hv, const double *sb_hv, const int32_t *spol_hv,
    int64_t n_hv, double mean_b,
    double *h_d_min, double *h_b_prot, double *h_b_prot_tb32, double *h_n_tether
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    if (n_hv <= 0) {
        for (int64_t p = 0; p < n_asu; ++p) {
            h_d_min[p] = 15.0;
            h_b_prot[p] = mean_b;
            h_b_prot_tb32[p] = mean_b;
            h_n_tether[p] = 0.0;
        }
        return 0;
    }

    SnfGpuCellList gcl;
    int rc = build_and_upload_cell_list(ctx, sx_hv, n_hv, 5.30, &gcl);
    if (rc != 0) return rc;

    double *d_sx = NULL, *d_sb = NULL;
    int32_t *d_sp = NULL;
    double *d_dm = NULL, *d_bp = NULL, *d_tb = NULL, *d_nt = NULL;

    SNF_CUDA_GOTO(cudaMalloc(&d_sx, (size_t)n_hv * 3 * sizeof(double)), rc, cleanup);
    SNF_CUDA_GOTO(cudaMalloc(&d_sb, (size_t)n_hv * sizeof(double)), rc, cleanup);
    SNF_CUDA_GOTO(cudaMalloc(&d_sp, (size_t)n_hv * sizeof(int32_t)), rc, cleanup);
    SNF_CUDA_GOTO(cudaMalloc(&d_dm, (size_t)n_asu * sizeof(double)), rc, cleanup);
    SNF_CUDA_GOTO(cudaMalloc(&d_bp, (size_t)n_asu * sizeof(double)), rc, cleanup);
    SNF_CUDA_GOTO(cudaMalloc(&d_tb, (size_t)n_asu * sizeof(double)), rc, cleanup);
    SNF_CUDA_GOTO(cudaMalloc(&d_nt, (size_t)n_asu * sizeof(double)), rc, cleanup);

    SNF_CUDA_GOTO(cudaMemcpy(d_sx, sx_hv, (size_t)n_hv * 3 * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup);
    SNF_CUDA_GOTO(cudaMemcpy(d_sb, sb_hv, (size_t)n_hv * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup);
    SNF_CUDA_GOTO(cudaMemcpy(d_sp, spol_hv, (size_t)n_hv * sizeof(int32_t), cudaMemcpyHostToDevice), rc, cleanup);

    /* Launch in bounded chunks (<= 65536 ASU voxels/launch) so 1/32 FP64 consumer GPUs never hit WDDM TDR */
    for (int64_t p0 = 0; p0 < n_asu; p0 += 65536) {
        int64_t cnt = (n_asu - p0 < 65536) ? (n_asu - p0) : 65536;
        int nb = (int)((cnt + 255) / 256);
        k_eval_mobility_cell<<<nb, 256>>>(
            ctx->d_asu_xyz, p0, cnt, d_sx, d_sb, d_sp, n_hv,
            gcl.ox, gcl.oy, gcl.oz, gcl.inv_h, gcl.nx, gcl.ny, gcl.nz, gcl.k_rad,
            gcl.d_offsets, gcl.d_atoms, d_dm, d_bp, d_tb, d_nt
        );
    }

    SNF_CUDA_GOTO(cudaMemcpy(h_d_min, d_dm, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup);
    SNF_CUDA_GOTO(cudaMemcpy(h_b_prot, d_bp, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup);
    SNF_CUDA_GOTO(cudaMemcpy(h_b_prot_tb32, d_tb, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup);
    SNF_CUDA_GOTO(cudaMemcpy(h_n_tether, d_nt, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup);
    rc = (int)cudaGetLastError();

cleanup:
    cudaFree(d_sx); cudaFree(d_sb); cudaFree(d_sp);
    cudaFree(d_dm); cudaFree(d_bp); cudaFree(d_tb); cudaFree(d_nt);
    free_gpu_cell_list(&gcl);
    return rc;
}

/* =========================================================================
 * Full Device-Resident Multi-Step Radial + Tetrahedral OZ + Pauli Cap
 * ========================================================================= */
struct SnfCudaOzTape {
    int M;
    int64_t n_asu;
    int64_t nvox;
    int64_t ncplx;
    int use_langmuir;
    double alpha;
    int use_oz;
    int n_oz;
    int k_steps;
    int use_tet_oz;
    int zero_bulk_offset;
    int use_cond_oz;
    int use_pauli_cap;
    double vox_mol;
    double v_oz[5];
    double w_tet[4];

    double *d_U_sol;         /* [M * n_asu] */
    double *d_mw;            /* [M] */
    double *d_g0_m;          /* [M * n_asu] */
    double *d_s_open;        /* [M * n_asu] or NULL */
    double *d_f_eff;         /* [n_asu] or NULL */
    double *d_g_raw_bar;     /* [n_asu] or NULL */

    /* Per-step OZ saved arrays */
    double *d_g_in_bar_s;    /* [k_steps * n_asu] */
    double *d_psi_xi_s;      /* [k_steps * n_oz * nvox] */
    double *d_U_tot_s;       /* [k_steps * M * n_asu] */
    double *d_g_m_s;         /* [k_steps * M * n_asu] */
    double *d_tet9_s;        /* [k_steps * 9 * nvox] or NULL */
    double *d_tet_cache4_s;  /* [k_steps * 4 * nvox] or NULL */
    double *d_rho_sol_3d;    /* [nvox] or NULL */

    /* Pauli cavity saved arrays */
    double *d_g_raw_m;       /* [M * n_asu] or NULL */
    double *d_n_cav_asu;     /* [n_asu] or NULL */
    double *d_inv_D;         /* [n_asu] or NULL */
};

SNF_EXPORT void snf_cuda_oz_tape_destroy(void *tape_ptr) {
    if (!tape_ptr) return;
    SnfCudaOzTape *t = (SnfCudaOzTape *)tape_ptr;
    if (t->d_U_sol) cudaFree(t->d_U_sol);
    if (t->d_mw) cudaFree(t->d_mw);
    if (t->d_g0_m) cudaFree(t->d_g0_m);
    if (t->d_s_open) cudaFree(t->d_s_open);
    if (t->d_f_eff) cudaFree(t->d_f_eff);
    if (t->d_g_raw_bar) cudaFree(t->d_g_raw_bar);
    if (t->d_g_in_bar_s) cudaFree(t->d_g_in_bar_s);
    if (t->d_psi_xi_s) cudaFree(t->d_psi_xi_s);
    if (t->d_U_tot_s) cudaFree(t->d_U_tot_s);
    if (t->d_g_m_s) cudaFree(t->d_g_m_s);
    if (t->d_tet9_s) cudaFree(t->d_tet9_s);
    if (t->d_tet_cache4_s) cudaFree(t->d_tet_cache4_s);
    if (t->d_rho_sol_3d) cudaFree(t->d_rho_sol_3d);
    if (t->d_g_raw_m) cudaFree(t->d_g_raw_m);
    if (t->d_n_cav_asu) cudaFree(t->d_n_cav_asu);
    if (t->d_inv_D) cudaFree(t->d_inv_D);
    free(t);
}

__global__ static void k_oz_cond_open(const double *U_sol, const double *mw, int M, int64_t n_asu,
                                      double sig_ref, double *s_open, double *f_eff) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double f_acc = 0.0;
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double u = U_sol[idx];
        double u_pos = (u > 0.0) ? u : 0.0;
        double u2 = u_pos * u_pos;
        double psi_rep = u2 / sqrt(u2 + 1.0);
        double so = snf_d_sigmoid((SNF_COND_C0 - psi_rep) / SNF_COND_W0);
        s_open[idx] = so;
        f_acc += mw[m] * so;
    }
    f_eff[p] = 0.15 + 0.85 * (f_acc / sig_ref);
}

__global__ static void k_oz_activate_and_bar(
    const double *U_base, const double *dU_add, const double *mw,
    int M, int64_t n_asu, int use_langmuir, double z0, double alpha,
    double *U_tot_out, double *g_m_out, double *g_bar_out
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double du = dU_add ? dU_add[p] : 0.0;
    double bar = 0.0;
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double ut = U_base[idx] + du;
        if (U_tot_out) U_tot_out[idx] = ut;
        double gm;
        if (use_langmuir) {
            gm = snf_d_sigmoid(z0 - ut) / alpha;
        } else {
            double uc = ut;
            if (uc < -4.5) uc = -4.5;
            if (uc > 40.0) uc = 40.0;
            gm = exp(-uc);
        }
        g_m_out[idx] = gm;
        bar += mw[m] * gm;
    }
    g_bar_out[p] = bar;
}

__global__ static void k_oz_xi_to_full(const double *g_bar, const double *f_eff, int use_cond,
                                       const int32_t *full_to_asu, double *xi_3d, int64_t nvox) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nvox) return;
    int32_t p = full_to_asu[v];
    double g = g_bar[p];
    double xi;
    if (use_cond) {
        double fe = f_eff[p];
        xi = fe * snf_d_softplus(g / fe - 1.0, 4.0);
    } else {
        xi = snf_d_softplus(g - 1.0, 4.0);
    }
    xi_3d[v] = xi;
}

__global__ static void k_oz_mul_real_batch(const double *kernels, const cufftDoubleComplex *F_xi,
                                           int n_oz, int64_t ncplx, cufftDoubleComplex *out_batch) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncplx) return;
    cufftDoubleComplex fx = F_xi[c];
    for (int q = 0; q < n_oz; ++q) {
        double k = kernels[(int64_t)q * ncplx + c];
        out_batch[(int64_t)q * ncplx + c].x = k * fx.x;
        out_batch[(int64_t)q * ncplx + c].y = k * fx.y;
    }
}

__global__ static void k_oz_scale_and_dot_voz(double *psi_xi, int n_oz, int64_t nvox, double inv_nvox,
                                              double v0, double v1, double v2, double v3, double v4,
                                              double c_bulk_only, double *dU_step_3d) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nvox) return;
    double vs[5] = {v0, v1, v2, v3, v4};
    double acc = -c_bulk_only;
    for (int q = 0; q < n_oz; ++q) {
        double val = psi_xi[(int64_t)q * nvox + v] * inv_nvox;
        psi_xi[(int64_t)q * nvox + v] = val;
        acc += vs[q] * val;
    }
    dU_step_3d[v] = acc;
}

__global__ static void k_oz_prep_tet9_cplx(
    const cufftDoubleComplex *tet9_k,
    const cufftDoubleComplex *F_hbs, const cufftDoubleComplex *F_xi,
    double beta_sol, double vox_mol, int64_t ncplx,
    cufftDoubleComplex *out_batch9
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncplx) return;
    double fh_r = vox_mol * F_xi[c].x + (F_hbs ? beta_sol * F_hbs[c].x : 0.0);
    double fh_i = vox_mol * F_xi[c].y + (F_hbs ? beta_sol * F_hbs[c].y : 0.0);
    for (int b = 0; b < 9; ++b) {
        cufftDoubleComplex k = tet9_k[(int64_t)b * ncplx + c];
        out_batch9[(int64_t)b * ncplx + c].x = k.x * fh_r - k.y * fh_i;
        out_batch9[(int64_t)b * ncplx + c].y = k.x * fh_i + k.y * fh_r;
    }
}

__global__ static void k_oz_tet_fwd_elem(
    double *tet9, int64_t nvox, double inv_nvox,
    double w_frust, double w_tcoop, double w_nc, double c_bulk,
    double *dU_step_3d, double *cache4_out
) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nvox) return;

    double vals[9];
    for (int b = 0; b < 9; ++b) {
        double x = tet9[(int64_t)b * nvox + v] * inv_nvox;
        tet9[(int64_t)b * nvox + v] = x;
        vals[b] = x;
    }
    double nc = vals[0];
    double j1_sq = vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
    double q2_sq = vals[4] * vals[4] + vals[5] * vals[5] + vals[6] * vals[6]
                 + vals[7] * vals[7] + vals[8] * vals[8];
    double nc2 = nc * nc;
    double a_frust = (q2_sq + (2.0 / 3.0) * j1_sq) / (1.0 + nc2);
    double sat_nc = nc2 / (1.0 + 0.25 * nc2);
    double exp_af = exp(-2.0 * a_frust);
    double t_coop = sat_nc * exp_af;

    dU_step_3d[v] += w_frust * a_frust + w_tcoop * t_coop + w_nc * sat_nc - c_bulk;
    if (cache4_out) {
        cache4_out[0 * nvox + v] = a_frust;
        cache4_out[1 * nvox + v] = sat_nc;
        cache4_out[2 * nvox + v] = exp_af;
        cache4_out[3 * nvox + v] = t_coop;
    }
}

__global__ static void k_oz_damp_cum(double *dU_cum, const double *dU_step_asu, double eta, int64_t n_asu) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n_asu) {
        dU_cum[p] = (1.0 - eta) * dU_cum[p] + eta * dU_step_asu[p];
    }
}

__global__ static void k_pauli_cav_in_full(const double *g_raw_bar, const double *f_eff, int use_cond,
                                           const int32_t *full_to_asu, double vox_mol,
                                           double *out_3d, int64_t nvox) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nvox) {
        int32_t p = full_to_asu[v];
        double gc = use_cond ? (g_raw_bar[p] / f_eff[p]) : g_raw_bar[p];
        out_3d[v] = vox_mol * gc;
    }
}

__global__ static void k_cplx_mul(const cufftDoubleComplex *A, const cufftDoubleComplex *B,
                                  int conj_A, cufftDoubleComplex *C, int64_t ncplx) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < ncplx) {
        double ar = A[c].x, ai = conj_A ? -A[c].y : A[c].y;
        double br = B[c].x, bi = B[c].y;
        C[c].x = ar * br - ai * bi;
        C[c].y = ar * bi + ai * br;
    }
}

__global__ static void k_pauli_apply_cap(
    const double *g_raw_m, const double *g_raw_bar, const double *n_cav_asu,
    int M, int64_t n_asu, double c_cap_0,
    double *inv_D_out, double *gO_m_out, double *gO_bar_out
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double D_cav = 1.0 + snf_d_softplus(n_cav_asu[p] - SNF_N_CAV_MAX, SNF_BETA_CAV) - c_cap_0;
    double inv_D = 1.0 / D_cav;
    if (inv_D_out) inv_D_out[p] = inv_D;
    gO_bar_out[p] = g_raw_bar[p] * inv_D;
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        gO_m_out[idx] = g_raw_m[idx] * inv_D;
    }
}

SNF_EXPORT int snf_cuda_oz_pauli_forward(
    void *ctx_ptr, int M, const double *h_U_sol, const double *h_mw,
    int use_langmuir, double logit_alpha,
    int use_oz, int n_oz, int k_steps, const double *h_v_oz,
    int use_tet_oz, const double *h_w_tet, const double *h_F_hbsol_cplx,
    int zero_bulk_offset, int use_cond_oz, int use_pauli_cap, int need_grad,
    double *h_gO_m, double *h_gO_bar, void **out_tape_ptr
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    int64_t nvox = ctx->nvox;
    int64_t ncplx = ctx->ncplx;

    if (use_oz && n_oz >= 1) {
        int rc_b = ensure_batch_plans_and_scratch(ctx, n_oz);
        if (rc_b != 0) return rc_b;
    }
    if (use_oz && use_tet_oz) {
        int rc_t = ensure_batch_plans_and_scratch(ctx, 9);
        if (rc_t != 0) return rc_t;
    }

    double alpha = use_langmuir ? snf_d_sigmoid(logit_alpha) : 0.0;
    double z0 = use_langmuir ? logit_alpha : 0.0;
    double vox_mol = (ctx->cell_vol / (double)nvox) * ctx->n_bulk;
    double inv_nvox = 1.0 / (double)nvox;

    SnfCudaOzTape *tape = NULL;
    if (need_grad) {
        tape = (SnfCudaOzTape *)calloc(1, sizeof(SnfCudaOzTape));
        if (!tape) return -1;
        tape->M = M; tape->n_asu = n_asu; tape->nvox = nvox; tape->ncplx = ncplx;
        tape->use_langmuir = use_langmuir; tape->alpha = alpha;
        tape->use_oz = use_oz; tape->n_oz = n_oz; tape->k_steps = k_steps;
        tape->use_tet_oz = use_tet_oz; tape->zero_bulk_offset = zero_bulk_offset;
        tape->use_cond_oz = use_cond_oz; tape->use_pauli_cap = use_pauli_cap;
        tape->vox_mol = vox_mol;
        if (use_oz && h_v_oz) for (int q = 0; q < n_oz; ++q) tape->v_oz[q] = h_v_oz[q];
        if (use_oz && use_tet_oz && h_w_tet) for (int q = 0; q < 4; ++q) tape->w_tet[q] = h_w_tet[q];
    }

    int rc = 0;
    int nb_p = (int)((n_asu + 255) / 256);
    int nb_v = (int)((nvox + 255) / 256);
    int nb_c = (int)((ncplx + 255) / 256);
    double *d_U_sol = NULL, *d_mw = NULL, *d_g0_m = NULL, *d_g_cur_m = NULL, *d_g_cur_bar = NULL;
    double *d_s_open = NULL, *d_f_eff = NULL;
    cufftDoubleComplex *d_F_hbs = NULL, *d_F_xi = NULL;
    double *d_dU_cum = NULL, *d_dU_step_asu = NULL;
    double *d_ncav_asu = NULL, *d_inv_D = NULL;

    SNF_CUDA_GOTO(cudaMalloc(&d_U_sol, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_mw, (size_t)M * sizeof(double)), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_g0_m, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_g_cur_m, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_g_cur_bar, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMemcpy(d_U_sol, h_U_sol, (size_t)M * (size_t)n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMemcpy(d_mw, h_mw, (size_t)M * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_oz_fwd);

    if (use_cond_oz) {
        SNF_CUDA_GOTO(cudaMalloc(&d_s_open, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
        SNF_CUDA_GOTO(cudaMalloc(&d_f_eff, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
        double sig_ref = 1.0 / (1.0 + exp(-SNF_COND_C0 / SNF_COND_W0));
        k_oz_cond_open<<<nb_p, 256>>>(d_U_sol, d_mw, M, n_asu, sig_ref, d_s_open, d_f_eff);
    }

    k_oz_activate_and_bar<<<nb_p, 256>>>(
        d_U_sol, NULL, d_mw, M, n_asu, use_langmuir, z0, alpha, NULL, d_g0_m, d_g_cur_bar
    );
    SNF_CUDA_GOTO(cudaMemcpy(d_g_cur_m, d_g0_m, (size_t)M * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToDevice), rc, cleanup_oz_fwd);

    if (use_oz) {
        int K = (k_steps > 1) ? k_steps : 1;
        double eta = (K == 1) ? 1.0 : SNF_OZ_DAMP;
        double xi_bulk = log(2.0) / 4.0;
        double v_arr[5] = {0, 0, 0, 0, 0};
        for (int q = 0; q < n_oz; ++q) v_arr[q] = h_v_oz[q];

        double w_frust = 0.0, w_tcoop = 0.0, w_nc = 0.0, beta_sol = 0.0;
        if (use_tet_oz) {
            w_frust = h_w_tet[0]; w_tcoop = h_w_tet[1]; w_nc = h_w_tet[2];
            beta_sol = snf_d_softplus(h_w_tet[3], 1.0);
            if (h_F_hbsol_cplx) {
                SNF_CUDA_GOTO(cudaMalloc(&d_F_hbs, (size_t)ncplx * sizeof(cufftDoubleComplex)), rc, cleanup_oz_fwd);
                SNF_CUDA_GOTO(cudaMemcpy(d_F_hbs, h_F_hbsol_cplx, (size_t)ncplx * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice), rc, cleanup_oz_fwd);
                if (need_grad) {
                    SNF_CUDA_GOTO(cudaMalloc(&tape->d_rho_sol_3d, (size_t)nvox * sizeof(double)), rc, cleanup_oz_fwd);
                    SNF_CUDA_GOTO(cudaMemcpy(ctx->d_scratch_c1, d_F_hbs, (size_t)ncplx * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice), rc, cleanup_oz_fwd);
                    SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c1, tape->d_rho_sol_3d), rc, cleanup_oz_fwd);
                    k_scale_inplace<<<nb_v, 256>>>(tape->d_rho_sol_3d, inv_nvox, nvox);
                }
            }
        }

        double c_bulk = 0.0;
        if (zero_bulk_offset) {
            for (int q = 0; q < n_oz; ++q) c_bulk += xi_bulk * v_arr[q] * ctx->oz_dc[q];
            if (use_tet_oz) {
                c_bulk += w_frust * ctx->A_frust_0 + w_tcoop * ctx->T_coop_0 + w_nc * ctx->sat_nc_0;
            }
        }

        SNF_CUDA_GOTO(cudaMalloc(&d_F_xi, (size_t)ncplx * sizeof(cufftDoubleComplex)), rc, cleanup_oz_fwd);
        SNF_CUDA_GOTO(cudaMalloc(&d_dU_cum, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
        SNF_CUDA_GOTO(cudaMalloc(&d_dU_step_asu, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
        SNF_CUDA_GOTO(cudaMemset(d_dU_cum, 0, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);

        if (need_grad) {
            tape->k_steps = K;
            SNF_CUDA_GOTO(cudaMalloc(&tape->d_g_in_bar_s, (size_t)K * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
            SNF_CUDA_GOTO(cudaMalloc(&tape->d_psi_xi_s, (size_t)K * (size_t)n_oz * (size_t)nvox * sizeof(double)), rc, cleanup_oz_fwd);
            SNF_CUDA_GOTO(cudaMalloc(&tape->d_U_tot_s, (size_t)K * (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
            SNF_CUDA_GOTO(cudaMalloc(&tape->d_g_m_s, (size_t)K * (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
            if (use_tet_oz) {
                SNF_CUDA_GOTO(cudaMalloc(&tape->d_tet9_s, (size_t)K * 9 * (size_t)nvox * sizeof(double)), rc, cleanup_oz_fwd);
                SNF_CUDA_GOTO(cudaMalloc(&tape->d_tet_cache4_s, (size_t)K * 4 * (size_t)nvox * sizeof(double)), rc, cleanup_oz_fwd);
            }
        }

        for (int s = 0; s < K; ++s) {
            if (need_grad) {
                SNF_CUDA_GOTO(cudaMemcpy(
                    tape->d_g_in_bar_s + (size_t)s * n_asu, d_g_cur_bar, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToDevice
                ), rc, cleanup_oz_fwd);
            }
            k_oz_xi_to_full<<<nb_v, 256>>>(d_g_cur_bar, d_f_eff, use_cond_oz, ctx->d_full_to_asu, ctx->d_scratch_r1, nvox);
            SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, d_F_xi), rc, cleanup_oz_fwd);

            k_oz_mul_real_batch<<<nb_c, 256>>>(ctx->d_oz_kernels, d_F_xi, n_oz, ncplx, ctx->d_batch_c);
            double *d_psi_dst = need_grad ? (tape->d_psi_xi_s + (size_t)s * n_oz * nvox) : ctx->d_batch_r;
            SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[n_oz], ctx->d_batch_c, d_psi_dst), rc, cleanup_oz_fwd);

            double c_sub_rad = (zero_bulk_offset && !use_tet_oz) ? c_bulk : 0.0;
            k_oz_scale_and_dot_voz<<<nb_v, 256>>>(
                d_psi_dst, n_oz, nvox, inv_nvox,
                v_arr[0], v_arr[1], v_arr[2], v_arr[3], v_arr[4],
                c_sub_rad, ctx->d_scratch_r2
            );

            if (use_tet_oz) {
                k_oz_prep_tet9_cplx<<<nb_c, 256>>>(
                    ctx->d_tet9_k, d_F_hbs, d_F_xi, beta_sol, vox_mol, ncplx, ctx->d_batch_c
                );
                double *d_tet9_dst = need_grad ? (tape->d_tet9_s + (size_t)s * 9 * nvox) : ctx->d_batch_r;
                double *d_cache4_dst = need_grad ? (tape->d_tet_cache4_s + (size_t)s * 4 * nvox) : NULL;
                SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[9], ctx->d_batch_c, d_tet9_dst), rc, cleanup_oz_fwd);
                k_oz_tet_fwd_elem<<<nb_v, 256>>>(
                    d_tet9_dst, nvox, inv_nvox, w_frust, w_tcoop, w_nc,
                    zero_bulk_offset ? c_bulk : 0.0, ctx->d_scratch_r2, d_cache4_dst
                );
            }

            k_full_to_asu_mean<<<nb_p, 256>>>(
                ctx->d_scratch_r2, ctx->d_orbit_offsets, ctx->d_orbit_order, ctx->d_orbit_mult,
                1.0, d_dU_step_asu, n_asu
            );
            k_oz_damp_cum<<<nb_p, 256>>>(d_dU_cum, d_dU_step_asu, eta, n_asu);

            double *d_Utot_dst = need_grad ? (tape->d_U_tot_s + (size_t)s * M * n_asu) : NULL;
            double *d_gms_dst = need_grad ? (tape->d_g_m_s + (size_t)s * M * n_asu) : d_g_cur_m;
            k_oz_activate_and_bar<<<nb_p, 256>>>(
                d_U_sol, d_dU_cum, d_mw, M, n_asu, use_langmuir, z0, alpha,
                d_Utot_dst, d_gms_dst, d_g_cur_bar
            );
            if (need_grad) {
                SNF_CUDA_GOTO(cudaMemcpy(d_g_cur_m, d_gms_dst, (size_t)M * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToDevice), rc, cleanup_oz_fwd);
            }
        }

        if (d_F_hbs) { cudaFree(d_F_hbs); d_F_hbs = NULL; }
        cudaFree(d_F_xi); d_F_xi = NULL;
        cudaFree(d_dU_cum); d_dU_cum = NULL;
        cudaFree(d_dU_step_asu); d_dU_step_asu = NULL;
    }

    if (need_grad && use_cond_oz) {
        SNF_CUDA_GOTO(cudaMalloc(&tape->d_g_raw_bar, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
        SNF_CUDA_GOTO(cudaMemcpy(tape->d_g_raw_bar, d_g_cur_bar, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToDevice), rc, cleanup_oz_fwd);
    }

    if (use_pauli_cap) {
        SNF_CUDA_GOTO(cudaMalloc(&d_ncav_asu, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
        if (need_grad) SNF_CUDA_GOTO(cudaMalloc(&d_inv_D, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);

        k_pauli_cav_in_full<<<nb_v, 256>>>(d_g_cur_bar, d_f_eff, use_cond_oz, ctx->d_full_to_asu, vox_mol, ctx->d_scratch_r1, nvox);
        SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, ctx->d_scratch_c1), rc, cleanup_oz_fwd);
        k_cplx_mul<<<nb_c, 256>>>(ctx->d_kcav, ctx->d_scratch_c1, 0, ctx->d_scratch_c2, ncplx);
        SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c2, ctx->d_scratch_r2), rc, cleanup_oz_fwd);
        k_full_to_asu_mean<<<nb_p, 256>>>(
            ctx->d_scratch_r2, ctx->d_orbit_offsets, ctx->d_orbit_order, ctx->d_orbit_mult,
            inv_nvox, d_ncav_asu, n_asu
        );

        if (need_grad) {
            tape->d_g_raw_m = d_g_cur_m;
            d_g_cur_m = NULL;
            SNF_CUDA_GOTO(cudaMalloc(&d_g_cur_m, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_fwd);
            tape->d_n_cav_asu = d_ncav_asu;
            d_ncav_asu = NULL;
            tape->d_inv_D = d_inv_D;
            d_inv_D = NULL;
        }

        double c_cap_0 = snf_d_softplus(ctx->n_cav_bulk - SNF_N_CAV_MAX, SNF_BETA_CAV);
        k_pauli_apply_cap<<<nb_p, 256>>>(
            need_grad ? tape->d_g_raw_m : d_g_cur_m, d_g_cur_bar,
            need_grad ? tape->d_n_cav_asu : d_ncav_asu,
            M, n_asu, c_cap_0, need_grad ? tape->d_inv_D : NULL, d_g_cur_m, d_g_cur_bar
        );
        if (d_ncav_asu) { cudaFree(d_ncav_asu); d_ncav_asu = NULL; }
    }

    SNF_CUDA_GOTO(cudaMemcpy(h_gO_m, d_g_cur_m, (size_t)M * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_oz_fwd);
    SNF_CUDA_GOTO(cudaMemcpy(h_gO_bar, d_g_cur_bar, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_oz_fwd);

    cudaFree(d_g_cur_m); d_g_cur_m = NULL;
    cudaFree(d_g_cur_bar); d_g_cur_bar = NULL;

    if (need_grad) {
        tape->d_U_sol = d_U_sol; d_U_sol = NULL;
        tape->d_mw = d_mw; d_mw = NULL;
        tape->d_g0_m = d_g0_m; d_g0_m = NULL;
        tape->d_s_open = d_s_open; d_s_open = NULL;
        tape->d_f_eff = d_f_eff; d_f_eff = NULL;
        *out_tape_ptr = tape;
        tape = NULL;
    } else if (out_tape_ptr) {
        *out_tape_ptr = NULL;
    }
    rc = (int)cudaGetLastError();

cleanup_oz_fwd:
    if (d_U_sol) cudaFree(d_U_sol);
    if (d_mw) cudaFree(d_mw);
    if (d_g0_m) cudaFree(d_g0_m);
    if (d_g_cur_m) cudaFree(d_g_cur_m);
    if (d_g_cur_bar) cudaFree(d_g_cur_bar);
    if (d_s_open) cudaFree(d_s_open);
    if (d_f_eff) cudaFree(d_f_eff);
    if (d_F_hbs) cudaFree(d_F_hbs);
    if (d_F_xi) cudaFree(d_F_xi);
    if (d_dU_cum) cudaFree(d_dU_cum);
    if (d_dU_step_asu) cudaFree(d_dU_step_asu);
    if (d_ncav_asu) cudaFree(d_ncav_asu);
    if (d_inv_D) cudaFree(d_inv_D);
    if (tape) snf_cuda_oz_tape_destroy(tape);
    return rc;
}

/* =========================================================================
 * OZ + Pauli Reverse-Mode Pullback Kernels
 * ========================================================================= */
__global__ static void k_pauli_bwd_prep(
    const double *dL_dg_cur, const double *g_raw_m,
    const double *n_cav_asu, const double *inv_D,
    int M, int64_t n_asu,
    double *dL_dgraw_m, double *dL_dncav_asu
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double id = inv_D[p];
    double dot_m = 0.0;
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double g = dL_dg_cur[idx];
        dL_dgraw_m[idx] = g * id;
        dot_m += g * g_raw_m[idx];
    }
    double dL_dDcav = -dot_m * (id * id);
    dL_dncav_asu[p] = dL_dDcav * snf_d_sigmoid(SNF_BETA_CAV * (n_cav_asu[p] - SNF_N_CAV_MAX));
}

__global__ static void k_pauli_bwd_finish(
    const double *dL_dgraw_m, const double *dL_dgcav_bar,
    const double *mw, const double *f_eff, const double *g_raw_bar,
    int use_cond, int M, int64_t n_asu,
    double *dL_dg_cur_out, double *dL_df_eff
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double gbar_adj;
    if (use_cond) {
        double fe = f_eff[p];
        gbar_adj = dL_dgcav_bar[p] / fe;
        dL_df_eff[p] += -dL_dgcav_bar[p] * (g_raw_bar[p] / (fe * fe));
    } else {
        gbar_adj = dL_dgcav_bar[p];
    }
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        dL_dg_cur_out[idx] = dL_dgraw_m[idx] + mw[m] * gbar_adj;
    }
}

__global__ static void k_oz_bwd_act_and_cum(
    const double *dL_dg_cur, const double *g_m_s, const double *U_tot_s,
    const double *dL_ddU_cum_next,
    int M, int64_t n_asu, int use_langmuir, double alpha, double eta,
    double *dL_dUsol_accum, double *dL_dz_buf,
    double *dL_ddU_step_asu, double *dL_ddU_cum_prev
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double sum_u = 0.0;
    double sum_z = 0.0;
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double gm = g_m_s[idx];
        double ut = U_tot_s[idx];
        double dg_dU;
        if (use_langmuir) {
            double s_arr = alpha * gm;
            dg_dU = -gm * (1.0 - s_arr);
            sum_z += dL_dg_cur[idx] * (gm * (alpha - s_arr));
        } else {
            dg_dU = (ut > -4.5 && ut < 40.0) ? -gm : 0.0;
        }
        double du = dL_dg_cur[idx] * dg_dU;
        dL_dUsol_accum[idx] += du;
        sum_u += du;
    }
    if (use_langmuir && dL_dz_buf) dL_dz_buf[p] = sum_z;
    if (dL_ddU_cum_next) {
        double dcum = dL_ddU_cum_next[p] + sum_u;
        dL_ddU_step_asu[p] = eta * dcum;
        dL_ddU_cum_prev[p] = (1.0 - eta) * dcum;
    }
}

__global__ static void k_oz_mul_what_cplx(
    const cufftDoubleComplex *F_G3, const double *oz_kernels, int n_oz,
    double v0, double v1, double v2, double v3, double v4,
    int64_t ncplx, cufftDoubleComplex *out_cplx
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncplx) return;
    double vs[5] = {v0, v1, v2, v3, v4};
    double w = 0.0;
    for (int q = 0; q < n_oz; ++q) {
        w += vs[q] * oz_kernels[(int64_t)q * ncplx + c];
    }
    out_cplx[c].x = w * F_G3[c].x;
    out_cplx[c].y = w * F_G3[c].y;
}

__global__ static void k_oz_tet_bwd_prep(
    const double *G3, const double *tet9, const double *cache4,
    int64_t nvox, double w_frust, double w_tcoop, double w_nc,
    double *dG_tet9_out
) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nvox) return;

    double g3 = G3[v];
    double nc = tet9[0 * nvox + v];
    double a_frust = cache4[0 * nvox + v];
    double exp_af  = cache4[2 * nvox + v];
    double t_coop  = cache4[3 * nvox + v];

    double nc2 = nc * nc;
    double inv_denf = 1.0 / (1.0 + nc2);
    double den_c = 1.0 + 0.25 * nc2;
    double dG_dA = g3 * (w_frust - 2.0 * w_tcoop * t_coop);
    double dG_dsat = g3 * (w_tcoop * exp_af + w_nc);
    double dG_dnum = dG_dA * inv_denf;
    double dsat_dNc = (2.0 * nc) / (den_c * den_c);
    double dG_dNc = dG_dsat * dsat_dNc - dG_dA * (2.0 * nc * a_frust * inv_denf);

    double c_j1 = (4.0 / 3.0) * dG_dnum;
    double c_q2 = 2.0 * dG_dnum;

    dG_tet9_out[0 * nvox + v] = dG_dNc;
    for (int a = 1; a <= 3; ++a) dG_tet9_out[a * nvox + v] = c_j1 * tet9[a * nvox + v];
    for (int q = 4; q <= 8; ++q) dG_tet9_out[q * nvox + v] = c_q2 * tet9[q * nvox + v];
}

__global__ static void k_oz_tet_bwd_sum_cplx(
    const cufftDoubleComplex *tet9_k, const cufftDoubleComplex *F_dG9,
    int64_t ncplx, cufftDoubleComplex *F_adj_hb_out
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncplx) return;
    double sr = 0.0, si = 0.0;
    for (int b = 0; b < 9; ++b) {
        cufftDoubleComplex k = tet9_k[(int64_t)b * ncplx + c];
        cufftDoubleComplex f = F_dG9[(int64_t)b * ncplx + c];
        /* conj(k) * f = (kr - i*ki)*(fr + i*fi) */
        sr += k.x * f.x + k.y * f.y;
        si += k.x * f.y - k.y * f.x;
    }
    F_adj_hb_out[c].x = sr;
    F_adj_hb_out[c].y = si;
}

__global__ static void k_add_scaled_inplace(double *dst, const double *src, double scale_dst, double scale_src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = scale_dst * dst[i] + scale_src * src[i];
}

__global__ static void k_oz_bwd_xi_to_gcur(
    const double *dL_dxi_asu, const double *g_in_bar, const double *f_eff,
    const double *mw, int use_cond, int M, int64_t n_asu,
    double *dL_dg_cur_out, double *dL_df_eff
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double dxi = dL_dxi_asu[p];
    double dg_bar;
    if (use_cond) {
        double fe = f_eff[p];
        double gc = g_in_bar[p] / fe;
        double sig4 = snf_d_sigmoid(4.0 * (gc - 1.0));
        double sp4 = snf_d_softplus(gc - 1.0, 4.0);
        dg_bar = dxi * sig4;
        dL_df_eff[p] += dxi * (sp4 - sig4 * gc);
    } else {
        dg_bar = dxi * snf_d_sigmoid(4.0 * (g_in_bar[p] - 1.0));
    }
    for (int m = 0; m < M; ++m) {
        dL_dg_cur_out[(int64_t)m * n_asu + p] = mw[m] * dg_bar;
    }
}

__global__ static void k_oz_bwd_cond_usol(
    const double *U_sol, const double *s_open, const double *dL_df_eff,
    const double *mw, int M, int64_t n_asu, double gamma_f,
    double *dL_dUsol
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    double coeff_p = -gamma_f * dL_df_eff[p];
    for (int m = 0; m < M; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double u = U_sol[idx];
        if (u > 0.0) {
            double u2 = u * u;
            double dpsi = u * (u2 + 2.0) / ((u2 + 1.0) * sqrt(u2 + 1.0));
            double so = s_open[idx];
            dL_dUsol[idx] += coeff_p * mw[m] * so * (1.0 - so) * dpsi;
        }
    }
}

SNF_EXPORT int snf_cuda_oz_pauli_backward(
    void *ctx_ptr, void *tape_ptr,
    const double *h_dL_dgO_m,
    double *h_dL_dUsol,
    double *out_grad_logit_alpha,
    double *h_grad_voz,
    double *h_grad_wtet
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    SnfCudaOzTape *t = (SnfCudaOzTape *)tape_ptr;
    int M = t->M;
    int64_t n_asu = t->n_asu;
    int64_t nvox = t->nvox;
    int64_t ncplx = t->ncplx;
    double inv_nvox = 1.0 / (double)nvox;

    int nb_p = (int)((n_asu + 255) / 256);
    int nb_v = (int)((nvox + 255) / 256);
    int nb_c = (int)((ncplx + 255) / 256);

    int rc = 0;
    double *d_dL_dg_cur = NULL, *d_dL_dUsol = NULL, *d_dL_df_eff = NULL;
    double *d_dz_buf = NULL, *d_tmp_asu = NULL, *d_dL_dgraw_m = NULL;
    double *d_cum_next = NULL, *d_cum_prev = NULL, *d_step_asu = NULL, *d_G3 = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_dL_dg_cur, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_dL_dUsol, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_tmp_asu, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
    if (t->use_langmuir) SNF_CUDA_GOTO(cudaMalloc(&d_dz_buf, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
    if (t->use_cond_oz) {
        SNF_CUDA_GOTO(cudaMalloc(&d_dL_df_eff, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
        SNF_CUDA_GOTO(cudaMemset(d_dL_df_eff, 0, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
    }

    SNF_CUDA_GOTO(cudaMemcpy(d_dL_dg_cur, h_dL_dgO_m, (size_t)M * (size_t)n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_oz_bwd);
    SNF_CUDA_GOTO(cudaMemset(d_dL_dUsol, 0, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);

    if (t->use_pauli_cap && t->d_g_raw_m) {
        SNF_CUDA_GOTO(cudaMalloc(&d_dL_dgraw_m, (size_t)M * (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
        k_pauli_bwd_prep<<<nb_p, 256>>>(
            d_dL_dg_cur, t->d_g_raw_m, t->d_n_cav_asu, t->d_inv_D, M, n_asu, d_dL_dgraw_m, d_tmp_asu
        );
        k_asu_div_mult_to_full<<<nb_v, 256>>>(
            d_tmp_asu, ctx->d_orbit_mult, ctx->d_full_to_asu, 1.0, ctx->d_scratch_r1, nvox
        );
        SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, ctx->d_scratch_c1), rc, cleanup_oz_bwd);
        k_cplx_mul<<<nb_c, 256>>>(ctx->d_kcav, ctx->d_scratch_c1, 1, ctx->d_scratch_c2, ncplx);
        SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c2, ctx->d_scratch_r2), rc, cleanup_oz_bwd);
        k_full_to_asu_grad<<<nb_p, 256>>>(
            ctx->d_scratch_r2, ctx->d_orbit_offsets, ctx->d_orbit_order,
            t->vox_mol * inv_nvox, d_tmp_asu, n_asu
        );
        k_pauli_bwd_finish<<<nb_p, 256>>>(
            d_dL_dgraw_m, d_tmp_asu, t->d_mw, t->d_f_eff, t->d_g_raw_bar,
            t->use_cond_oz, M, n_asu, d_dL_dg_cur, d_dL_df_eff
        );
        cudaFree(d_dL_dgraw_m); d_dL_dgraw_m = NULL;
    }

    {
        double grad_logit_alpha = 0.0;
        double grad_voz[5] = {0, 0, 0, 0, 0};
        double grad_wtet[4] = {0, 0, 0, 0};

        if (t->use_oz) {
            int K = t->k_steps;
            double eta = (K == 1) ? 1.0 : SNF_OZ_DAMP;
            double xi_bulk = log(2.0) / 4.0;
            double dsig_bsol = t->use_tet_oz ? snf_d_sigmoid(t->w_tet[3]) : 0.0;

            SNF_CUDA_GOTO(cudaMalloc(&d_cum_next, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
            SNF_CUDA_GOTO(cudaMalloc(&d_cum_prev, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
            SNF_CUDA_GOTO(cudaMalloc(&d_step_asu, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);
            SNF_CUDA_GOTO(cudaMalloc(&d_G3, (size_t)nvox * sizeof(double)), rc, cleanup_oz_bwd);
            SNF_CUDA_GOTO(cudaMemset(d_cum_next, 0, (size_t)n_asu * sizeof(double)), rc, cleanup_oz_bwd);

            for (int s = K - 1; s >= 0; --s) {
                const double *d_gin_s = t->d_g_in_bar_s + (size_t)s * n_asu;
                const double *d_psi_s = t->d_psi_xi_s + (size_t)s * t->n_oz * nvox;
                const double *d_Utot_s = t->d_U_tot_s + (size_t)s * M * n_asu;
                const double *d_gms_s = t->d_g_m_s + (size_t)s * M * n_asu;

                k_oz_bwd_act_and_cum<<<nb_p, 256>>>(
                    d_dL_dg_cur, d_gms_s, d_Utot_s, d_cum_next,
                    M, n_asu, t->use_langmuir, t->alpha, eta,
                    d_dL_dUsol, d_dz_buf, d_step_asu, d_cum_prev
                );
                if (t->use_langmuir) {
                    double z_step = 0.0;
                    device_reduce_sum(ctx, d_dz_buf, n_asu, &z_step);
                    grad_logit_alpha += z_step;
                }

                k_asu_div_mult_to_full<<<nb_v, 256>>>(
                    d_step_asu, ctx->d_orbit_mult, ctx->d_full_to_asu, 1.0, d_G3, nvox
                );

                double sum_G3 = 0.0;
                if (t->zero_bulk_offset) {
                    device_reduce_sum(ctx, d_G3, nvox, &sum_G3);
                }

                for (int q = 0; q < t->n_oz; ++q) {
                    double dot_q = 0.0;
                    device_reduce_dot(ctx, d_G3, d_psi_s + (size_t)q * nvox, nvox, &dot_q);
                    grad_voz[q] += dot_q;
                    if (t->zero_bulk_offset) {
                        grad_voz[q] -= sum_G3 * xi_bulk * ctx->oz_dc[q];
                    }
                }

                SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], d_G3, ctx->d_scratch_c1), rc, cleanup_oz_bwd);
                k_oz_mul_what_cplx<<<nb_c, 256>>>(
                    ctx->d_scratch_c1, ctx->d_oz_kernels, t->n_oz,
                    t->v_oz[0], t->v_oz[1], t->v_oz[2], t->v_oz[3], t->v_oz[4],
                    ncplx, ctx->d_scratch_c2
                );
                SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c2, ctx->d_scratch_r1), rc, cleanup_oz_bwd);
                k_scale_inplace<<<nb_v, 256>>>(ctx->d_scratch_r1, inv_nvox, nvox);

                if (t->use_tet_oz) {
                    const double *d_tet9 = t->d_tet9_s + (size_t)s * 9 * nvox;
                    const double *d_c4 = t->d_tet_cache4_s + (size_t)s * 4 * nvox;
                    double d_af = 0.0, d_tc = 0.0, d_sn = 0.0;
                    device_reduce_dot(ctx, d_G3, d_c4 + 0 * nvox, nvox, &d_af);
                    device_reduce_dot(ctx, d_G3, d_c4 + 3 * nvox, nvox, &d_tc);
                    device_reduce_dot(ctx, d_G3, d_c4 + 1 * nvox, nvox, &d_sn);
                    grad_wtet[0] += d_af - (t->zero_bulk_offset ? sum_G3 * ctx->A_frust_0 : 0.0);
                    grad_wtet[1] += d_tc - (t->zero_bulk_offset ? sum_G3 * ctx->T_coop_0 : 0.0);
                    grad_wtet[2] += d_sn - (t->zero_bulk_offset ? sum_G3 * ctx->sat_nc_0 : 0.0);

                    k_oz_tet_bwd_prep<<<nb_v, 256>>>(
                        d_G3, d_tet9, d_c4, nvox, t->w_tet[0], t->w_tet[1], t->w_tet[2], ctx->d_batch_r
                    );
                    SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[9], ctx->d_batch_r, ctx->d_batch_c), rc, cleanup_oz_bwd);
                    k_oz_tet_bwd_sum_cplx<<<nb_c, 256>>>(ctx->d_tet9_k, ctx->d_batch_c, ncplx, ctx->d_scratch_c2);
                    SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c2, ctx->d_scratch_r2), rc, cleanup_oz_bwd);
                    k_scale_inplace<<<nb_v, 256>>>(ctx->d_scratch_r2, inv_nvox, nvox);

                    k_add_scaled_inplace<<<nb_v, 256>>>(ctx->d_scratch_r1, ctx->d_scratch_r2, 1.0, t->vox_mol, nvox);
                    if (t->d_rho_sol_3d) {
                        double dot_sol = 0.0;
                        device_reduce_dot(ctx, ctx->d_scratch_r2, t->d_rho_sol_3d, nvox, &dot_sol);
                        grad_wtet[3] += dsig_bsol * dot_sol;
                    }
                }

                k_full_to_asu_grad<<<nb_p, 256>>>(
                    ctx->d_scratch_r1, ctx->d_orbit_offsets, ctx->d_orbit_order, 1.0, d_tmp_asu, n_asu
                );
                k_oz_bwd_xi_to_gcur<<<nb_p, 256>>>(
                    d_tmp_asu, d_gin_s, t->d_f_eff, t->d_mw, t->use_cond_oz, M, n_asu,
                    d_dL_dg_cur, d_dL_df_eff
                );
                double *sw = d_cum_next; d_cum_next = d_cum_prev; d_cum_prev = sw;
            }

            cudaFree(d_cum_next); d_cum_next = NULL;
            cudaFree(d_cum_prev); d_cum_prev = NULL;
            cudaFree(d_step_asu); d_step_asu = NULL;
            cudaFree(d_G3); d_G3 = NULL;
        }

        k_oz_bwd_act_and_cum<<<nb_p, 256>>>(
            d_dL_dg_cur, t->d_g0_m, t->d_U_sol, NULL,
            M, n_asu, t->use_langmuir, t->alpha, 0.0,
            d_dL_dUsol, d_dz_buf, NULL, NULL
        );
        if (t->use_langmuir) {
            double z0_step = 0.0;
            device_reduce_sum(ctx, d_dz_buf, n_asu, &z0_step);
            grad_logit_alpha += z0_step;
        }

        if (t->use_cond_oz) {
            double sig_ref = 1.0 / (1.0 + exp(-SNF_COND_C0 / SNF_COND_W0));
            double gamma_f = 0.85 / (sig_ref * SNF_COND_W0);
            k_oz_bwd_cond_usol<<<nb_p, 256>>>(
                t->d_U_sol, t->d_s_open, d_dL_df_eff, t->d_mw, M, n_asu, gamma_f, d_dL_dUsol
            );
        }

        SNF_CUDA_GOTO(cudaMemcpy(h_dL_dUsol, d_dL_dUsol, (size_t)M * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_oz_bwd);
        if (out_grad_logit_alpha) *out_grad_logit_alpha = grad_logit_alpha;
        if (h_grad_voz && t->use_oz) {
            for (int q = 0; q < t->n_oz; ++q) h_grad_voz[q] = grad_voz[q];
        }
        if (h_grad_wtet && t->use_tet_oz) {
            for (int q = 0; q < 4; ++q) h_grad_wtet[q] = grad_wtet[q];
        }
    }
    rc = (int)cudaGetLastError();

cleanup_oz_bwd:
    if (d_cum_next) cudaFree(d_cum_next);
    if (d_cum_prev) cudaFree(d_cum_prev);
    if (d_step_asu) cudaFree(d_step_asu);
    if (d_G3) cudaFree(d_G3);
    if (d_dL_dgraw_m) cudaFree(d_dL_dgraw_m);
    if (d_dL_dg_cur) cudaFree(d_dL_dg_cur);
    if (d_dL_dUsol) cudaFree(d_dL_dUsol);
    if (d_tmp_asu) cudaFree(d_tmp_asu);
    if (d_dz_buf) cudaFree(d_dz_buf);
    if (d_dL_df_eff) cudaFree(d_dL_df_eff);
    return rc;
}

/* =========================================================================
 * Full Device-Resident 13-Level Catmull-Rom MultiBRenderer Forward & Pullback
 * ========================================================================= */
struct SnfCudaMultiBTape {
    int M_eff;
    int use_hpol;
    int64_t n_asu;
    double z0_basis;
    double dz_basis;
    int n_act;
    int active_ks[SNF_N_BLEVELS];

    double *d_gO_eff;    /* [M_eff * n_asu] */
    double *d_gH_eff;    /* [M_eff * n_asu] or NULL */
    double *d_mw_eff;    /* [M_eff] */
    double *d_z_saved;   /* [M_eff * n_asu] */
    double *d_dz_draw;   /* [M_eff * n_asu] */
    double *d_ghat;      /* [n_asu] */
};

SNF_EXPORT void snf_cuda_multib_tape_destroy(void *tape_ptr) {
    if (!tape_ptr) return;
    SnfCudaMultiBTape *t = (SnfCudaMultiBTape *)tape_ptr;
    if (t->d_gO_eff) cudaFree(t->d_gO_eff);
    if (t->d_gH_eff) cudaFree(t->d_gH_eff);
    if (t->d_mw_eff) cudaFree(t->d_mw_eff);
    if (t->d_z_saved) cudaFree(t->d_z_saved);
    if (t->d_dz_draw) cudaFree(t->d_dz_draw);
    if (t->d_ghat) cudaFree(t->d_ghat);
    free(t);
}

__global__ static void k_multib_scatter_fwd(
    const double *gO_eff, const double *gH_eff, const double *mw_eff, const double *z_eff_raw,
    int M_eff, int use_h, int64_t n_asu,
    double z0_basis, double dz_basis, double z_clip_lo, double z_clip_hi, double beta_clip,
    double *uO_asu, double *uH_asu, double *B_eff_asu,
    double *z_out, double *dz_draw_out, int32_t *d_act_mask
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    double uO_loc[SNF_N_BLEVELS];
    double uH_loc[SNF_N_BLEVELS];
    for (int k = 0; k < SNF_N_BLEVELS; ++k) { uO_loc[k] = 0.0; uH_loc[k] = 0.0; }
    double gO_sum = 0.0, b_num = 0.0;
    int mask_bits = 0;

    for (int m = 0; m < M_eff; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double zr = z_eff_raw[idx];
        double z = z_clip_lo + snf_d_softplus(zr - z_clip_lo, beta_clip)
                             - snf_d_softplus(zr - z_clip_hi, beta_clip);
        if (z_out) z_out[idx] = z;
        if (dz_draw_out) {
            dz_draw_out[idx] = snf_d_sigmoid(beta_clip * (zr - z_clip_lo))
                             - snf_d_sigmoid(beta_clip * (zr - z_clip_hi));
        }

        double s = (z - z0_basis) / dz_basis;
        int i = (int)floor(s);
        if (i < 1) i = 1;
        if (i > SNF_N_BLEVELS - 3) i = SNF_N_BLEVELS - 3;
        double f = s - (double)i;
        double f2 = f * f;
        double f3 = f2 * f;

        double wm1 = 0.5 * (-f3 + 2.0 * f2 - f);
        double w0  = 0.5 * (3.0 * f3 - 5.0 * f2 + 2.0);
        double w1  = 0.5 * (-3.0 * f3 + 4.0 * f2 + f);
        double w2  = 0.5 * (f3 - f2);

        double mw = mw_eff[m];
        double mgo = mw * gO_eff[idx];
        gO_sum += mgo;
        b_num += mgo * exp(z);

        uO_loc[i - 1] += mgo * wm1;
        uO_loc[i]     += mgo * w0;
        uO_loc[i + 1] += mgo * w1;
        uO_loc[i + 2] += mgo * w2;
        if (use_h) {
            double mgh = mw * gH_eff[idx];
            uH_loc[i - 1] += mgh * wm1;
            uH_loc[i]     += mgh * w0;
            uH_loc[i + 1] += mgh * w1;
            uH_loc[i + 2] += mgh * w2;
        }
        mask_bits |= (0xF << (i - 1));
    }

    for (int k = 0; k < SNF_N_BLEVELS; ++k) {
        uO_asu[(int64_t)k * n_asu + p] = uO_loc[k];
        if (use_h) uH_asu[(int64_t)k * n_asu + p] = uH_loc[k];
    }
    B_eff_asu[p] = b_num / ((gO_sum > 1e-8) ? gO_sum : 1e-8);

    if (mask_bits) {
        atomicOr(d_act_mask, mask_bits);
    }
}

__global__ static void k_multib_pack_batch_3d(
    const double *uO_asu, const double *uH_asu,
    const int32_t *act_ks, int n_act, int use_h,
    const int32_t *full_to_asu, double n_bulk,
    int64_t n_asu, int64_t nvox, double *batch_3d
) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nvox) return;
    int32_t p = full_to_asu[v];
    for (int j = 0; j < n_act; ++j) {
        int k = act_ks[j];
        batch_3d[(int64_t)j * nvox + v] = n_bulk * uO_asu[(int64_t)k * n_asu + p];
        if (use_h) {
            batch_3d[(int64_t)(n_act + j) * nvox + v] = n_bulk * uH_asu[(int64_t)k * n_asu + p];
        }
    }
}

__global__ static void k_multib_accum_felec(
    const cufftDoubleComplex *F_batch,
    const int32_t *act_ks, int n_act, int use_h,
    const double *B_levels, const double *stol2,
    const double *f_water_0, const double *f_H_0,
    int64_t ncplx, cufftDoubleComplex *F_elec_out
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncplx) return;
    double s2 = stol2[c];
    double fw = f_water_0[c];
    double fh = use_h ? f_H_0[c] : 0.0;
    double sr = 0.0, si = 0.0;
    for (int j = 0; j < n_act; ++j) {
        int k = act_ks[j];
        double dw = exp(-B_levels[k] * s2);
        double kw = fw * dw;
        cufftDoubleComplex fo = F_batch[(int64_t)j * ncplx + c];
        sr += kw * fo.x;
        si += kw * fo.y;
        if (use_h) {
            double kh = fh * dw;
            cufftDoubleComplex fhc = F_batch[(int64_t)(n_act + j) * ncplx + c];
            sr += kh * fhc.x;
            si += kh * fhc.y;
        }
    }
    F_elec_out[c].x = sr;
    F_elec_out[c].y = si;
}

SNF_EXPORT int snf_cuda_multib_forward(
    void *ctx_ptr, int M_eff,
    const double *h_gO_eff, const double *h_gH_eff,
    const double *h_mw_eff, const double *h_z_eff_raw,
    double scale_k, double z0_basis, double dz_basis,
    double z_clip_lo, double z_clip_hi, double beta_clip, double rho_bulk,
    int compute_grad,
    double *h_ghat, double *h_Beff_asu, void **out_tape_ptr
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int64_t n_asu = ctx->n_asu;
    int64_t nvox = ctx->nvox;
    int64_t ncplx = ctx->ncplx;
    int use_h = (h_gH_eff != NULL) ? 1 : 0;

    int rc = 0;
    double *d_gO = NULL, *d_gH = NULL, *d_mw = NULL, *d_zraw = NULL;
    double *d_uO_asu = NULL, *d_uH_asu = NULL, *d_Beff = NULL, *d_ghat = NULL;
    double *d_z_saved = NULL, *d_dz_draw = NULL;
    int32_t *d_act_bits = NULL, *d_act_ks = NULL;

    SNF_CUDA_GOTO(cudaMalloc(&d_gO, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    if (use_h) SNF_CUDA_GOTO(cudaMalloc(&d_gH, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_mw, (size_t)M_eff * sizeof(double)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_zraw, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_uO_asu, SNF_N_BLEVELS * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    if (use_h) SNF_CUDA_GOTO(cudaMalloc(&d_uH_asu, SNF_N_BLEVELS * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_Beff, (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_ghat, (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_act_bits, sizeof(int32_t)), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMemset(d_act_bits, 0, sizeof(int32_t)), rc, cleanup_mb_fwd);

    if (compute_grad) {
        SNF_CUDA_GOTO(cudaMalloc(&d_z_saved, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
        SNF_CUDA_GOTO(cudaMalloc(&d_dz_draw, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_fwd);
    }

    SNF_CUDA_GOTO(cudaMemcpy(d_gO, h_gO_eff, (size_t)M_eff * (size_t)n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_mb_fwd);
    if (use_h) SNF_CUDA_GOTO(cudaMemcpy(d_gH, h_gH_eff, (size_t)M_eff * (size_t)n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMemcpy(d_mw, h_mw_eff, (size_t)M_eff * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_mb_fwd);
    SNF_CUDA_GOTO(cudaMemcpy(d_zraw, h_z_eff_raw, (size_t)M_eff * (size_t)n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_mb_fwd);

    {
        int nb_p = (int)((n_asu + 255) / 256);
        int nb_v = (int)((nvox + 255) / 256);
        int nb_c = (int)((ncplx + 255) / 256);

        k_multib_scatter_fwd<<<nb_p, 256>>>(
            d_gO, d_gH, d_mw, d_zraw, M_eff, use_h, n_asu,
            z0_basis, dz_basis, z_clip_lo, z_clip_hi, beta_clip,
            d_uO_asu, d_uH_asu, d_Beff, d_z_saved, d_dz_draw, d_act_bits
        );

        int32_t h_bits = 0;
        SNF_CUDA_GOTO(cudaMemcpy(&h_bits, d_act_bits, sizeof(int32_t), cudaMemcpyDeviceToHost), rc, cleanup_mb_fwd);
        cudaFree(d_act_bits); d_act_bits = NULL;

        int32_t h_act_ks[SNF_N_BLEVELS];
        int n_act = 0;
        for (int k = 0; k < SNF_N_BLEVELS; ++k) {
            if (h_bits & (1 << k)) h_act_ks[n_act++] = k;
        }
        if (n_act == 0) { h_act_ks[0] = 3; n_act = 1; }

        int total_b = use_h ? (2 * n_act) : n_act;
        int rc_bp = ensure_batch_plans_and_scratch(ctx, total_b);
        if (rc_bp != 0) { rc = rc_bp; goto cleanup_mb_fwd; }

        SNF_CUDA_GOTO(cudaMalloc(&d_act_ks, SNF_N_BLEVELS * sizeof(int32_t)), rc, cleanup_mb_fwd);
        SNF_CUDA_GOTO(cudaMemcpy(d_act_ks, h_act_ks, (size_t)n_act * sizeof(int32_t), cudaMemcpyHostToDevice), rc, cleanup_mb_fwd);

        k_multib_pack_batch_3d<<<nb_v, 256>>>(
            d_uO_asu, d_uH_asu, d_act_ks, n_act, use_h, ctx->d_full_to_asu, ctx->n_bulk, n_asu, nvox, ctx->d_batch_r
        );
        SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[total_b], ctx->d_batch_r, ctx->d_batch_c), rc, cleanup_mb_fwd);
        k_multib_accum_felec<<<nb_c, 256>>>(
            ctx->d_batch_c, d_act_ks, n_act, use_h,
            ctx->d_B_levels, ctx->d_stol2, ctx->d_f_water_0, ctx->d_f_H_0,
            ncplx, ctx->d_scratch_c1
        );
        SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[1], ctx->d_scratch_c1, ctx->d_scratch_r1), rc, cleanup_mb_fwd);

        double g_scale = (scale_k / rho_bulk) / (double)nvox;
        k_gather_asu_reps<<<nb_p, 256>>>(ctx->d_scratch_r1, ctx->d_asu_reps, ctx->d_orbit_mult, 0, g_scale, d_ghat, n_asu);

        SNF_CUDA_GOTO(cudaMemcpy(h_ghat, d_ghat, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_mb_fwd);
        SNF_CUDA_GOTO(cudaMemcpy(h_Beff_asu, d_Beff, (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_mb_fwd);

        if (compute_grad) {
            SnfCudaMultiBTape *tape = (SnfCudaMultiBTape *)calloc(1, sizeof(SnfCudaMultiBTape));
            if (!tape) { rc = -1; goto cleanup_mb_fwd; }
            tape->M_eff = M_eff; tape->use_hpol = use_h; tape->n_asu = n_asu;
            tape->z0_basis = z0_basis; tape->dz_basis = dz_basis;
            tape->n_act = n_act;
            for (int j = 0; j < n_act; ++j) tape->active_ks[j] = h_act_ks[j];
            tape->d_gO_eff = d_gO; d_gO = NULL;
            tape->d_gH_eff = d_gH; d_gH = NULL;
            tape->d_mw_eff = d_mw; d_mw = NULL;
            tape->d_z_saved = d_z_saved; d_z_saved = NULL;
            tape->d_dz_draw = d_dz_draw; d_dz_draw = NULL;
            tape->d_ghat = d_ghat; d_ghat = NULL;
            *out_tape_ptr = tape;
        } else if (out_tape_ptr) {
            *out_tape_ptr = NULL;
        }
    }
    rc = (int)cudaGetLastError();

cleanup_mb_fwd:
    if (d_gO) cudaFree(d_gO);
    if (d_gH) cudaFree(d_gH);
    if (d_mw) cudaFree(d_mw);
    if (d_zraw) cudaFree(d_zraw);
    if (d_uO_asu) cudaFree(d_uO_asu);
    if (d_uH_asu) cudaFree(d_uH_asu);
    if (d_Beff) cudaFree(d_Beff);
    if (d_ghat) cudaFree(d_ghat);
    if (d_z_saved) cudaFree(d_z_saved);
    if (d_dz_draw) cudaFree(d_dz_draw);
    if (d_act_bits) cudaFree(d_act_bits);
    if (d_act_ks) cudaFree(d_act_ks);
    return rc;
}

__global__ static void k_multib_prep_bwd_cplx(
    const cufftDoubleComplex *F_grho,
    const int32_t *act_ks, int n_act, int use_h,
    const double *B_levels, const double *stol2,
    const double *f_water_0, const double *f_H_0,
    int64_t ncplx, cufftDoubleComplex *F_batch_out
) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncplx) return;
    double s2 = stol2[c];
    double fw = f_water_0[c];
    double fh = use_h ? f_H_0[c] : 0.0;
    cufftDoubleComplex fg = F_grho[c];
    for (int j = 0; j < n_act; ++j) {
        int k = act_ks[j];
        double dw = exp(-B_levels[k] * s2);
        double kw = fw * dw;
        F_batch_out[(int64_t)j * ncplx + c].x = kw * fg.x;
        F_batch_out[(int64_t)j * ncplx + c].y = kw * fg.y;
        if (use_h) {
            double kh = fh * dw;
            F_batch_out[(int64_t)(n_act + j) * ncplx + c].x = kh * fg.x;
            F_batch_out[(int64_t)(n_act + j) * ncplx + c].y = kh * fg.y;
        }
    }
}

__global__ static void k_multib_unpack_bwd_asu(
    const double *batch_3d,
    const int32_t *act_ks, int n_act, int use_h,
    const int64_t *asu_reps, const double *orbit_mult,
    double scale_fac, int64_t n_asu, int64_t nvox,
    double *dL_duO_asu, double *dL_duH_asu
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;
    int64_t rep = asu_reps[p];
    double w = scale_fac * orbit_mult[p];
    for (int j = 0; j < n_act; ++j) {
        int k = act_ks[j];
        dL_duO_asu[(int64_t)k * n_asu + p] = w * batch_3d[(int64_t)j * nvox + rep];
        if (use_h) {
            dL_duH_asu[(int64_t)k * n_asu + p] = w * batch_3d[(int64_t)(n_act + j) * nvox + rep];
        }
    }
}

__global__ static void k_multib_gather_bwd(
    const double *gO_eff, const double *gH_eff, const double *mw_eff,
    const double *z_saved, const double *dz_draw,
    const double *dL_duO_asu, const double *dL_duH_asu,
    int M_eff, int use_h, int64_t n_asu, double z0_basis, double dz_basis,
    double *dL_dgO_eff, double *dL_dgH_eff, double *dL_dz_eff_raw
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_asu) return;

    double vO[SNF_N_BLEVELS];
    double vH[SNF_N_BLEVELS];
    for (int k = 0; k < SNF_N_BLEVELS; ++k) {
        vO[k] = dL_duO_asu[(int64_t)k * n_asu + p];
        if (use_h) vH[k] = dL_duH_asu[(int64_t)k * n_asu + p];
    }

    const double inv_dz = 0.5 / dz_basis;
    for (int m = 0; m < M_eff; ++m) {
        int64_t idx = (int64_t)m * n_asu + p;
        double z = z_saved[idx];
        double s = (z - z0_basis) / dz_basis;
        int i = (int)floor(s);
        if (i < 1) i = 1;
        if (i > SNF_N_BLEVELS - 3) i = SNF_N_BLEVELS - 3;
        double f = s - (double)i;
        double f2 = f * f;
        double f3 = f2 * f;

        double wm1 = 0.5 * (-f3 + 2.0 * f2 - f);
        double w0  = 0.5 * (3.0 * f3 - 5.0 * f2 + 2.0);
        double w1  = 0.5 * (-3.0 * f3 + 4.0 * f2 + f);
        double w2  = 0.5 * (f3 - f2);

        double dwm1 = inv_dz * (-3.0 * f2 + 4.0 * f - 1.0);
        double dw0  = inv_dz * (9.0 * f2 - 10.0 * f);
        double dw1  = inv_dz * (-9.0 * f2 + 8.0 * f + 1.0);
        double dw2  = inv_dz * (3.0 * f2 - 2.0 * f);

        double mw = mw_eff[m];
        double o0 = vO[i - 1], o1 = vO[i], o2 = vO[i + 1], o3 = vO[i + 2];
        dL_dgO_eff[idx] = mw * (wm1 * o0 + w0 * o1 + w1 * o2 + w2 * o3);
        double dz_val = (mw * gO_eff[idx]) * (dwm1 * o0 + dw0 * o1 + dw1 * o2 + dw2 * o3);

        if (use_h) {
            double h0 = vH[i - 1], h1 = vH[i], h2 = vH[i + 1], h3 = vH[i + 2];
            dL_dgH_eff[idx] = mw * (wm1 * h0 + w0 * h1 + w1 * h2 + w2 * h3);
            dz_val += (mw * gH_eff[idx]) * (dwm1 * h0 + dw0 * h1 + dw1 * h2 + dw2 * h3);
        }
        dL_dz_eff_raw[idx] = dz_val * dz_draw[idx];
    }
}

SNF_EXPORT int snf_cuda_multib_backward(
    void *ctx_ptr, void *tape_ptr,
    const double *h_dL_dghat, double scale_k, double rho_bulk,
    double *h_dL_dgO_eff, double *h_dL_dgH_eff,
    double *h_dL_dz_eff_raw, double *out_dL_dlogk
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    SnfCudaMultiBTape *t = (SnfCudaMultiBTape *)tape_ptr;
    int M_eff = t->M_eff;
    int use_h = t->use_hpol;
    int64_t n_asu = t->n_asu;
    int64_t nvox = ctx->nvox;
    int64_t ncplx = ctx->ncplx;
    int n_act = t->n_act;
    int total_b = use_h ? (2 * n_act) : n_act;
    int rc_bp = ensure_batch_plans_and_scratch(ctx, total_b);
    if (rc_bp != 0) return rc_bp;

    int rc = 0;
    double *d_dghat = NULL, *d_duO = NULL, *d_duH = NULL;
    double *d_dgO = NULL, *d_dgH = NULL, *d_dz = NULL;
    int32_t *d_act_ks = NULL;

    SNF_CUDA_GOTO(cudaMalloc(&d_dghat, (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_duO, SNF_N_BLEVELS * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    if (use_h) SNF_CUDA_GOTO(cudaMalloc(&d_duH, SNF_N_BLEVELS * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_dgO, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    if (use_h) SNF_CUDA_GOTO(cudaMalloc(&d_dgH, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_dz, (size_t)M_eff * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    SNF_CUDA_GOTO(cudaMalloc(&d_act_ks, SNF_N_BLEVELS * sizeof(int32_t)), rc, cleanup_mb_bwd);

    SNF_CUDA_GOTO(cudaMemcpy(d_dghat, h_dL_dghat, (size_t)n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_mb_bwd);
    SNF_CUDA_GOTO(cudaMemcpy(d_act_ks, t->active_ks, (size_t)n_act * sizeof(int32_t), cudaMemcpyHostToDevice), rc, cleanup_mb_bwd);
    SNF_CUDA_GOTO(cudaMemset(d_duO, 0, SNF_N_BLEVELS * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);
    if (use_h) SNF_CUDA_GOTO(cudaMemset(d_duH, 0, SNF_N_BLEVELS * (size_t)n_asu * sizeof(double)), rc, cleanup_mb_bwd);

    {
        double dlogk = 0.0;
        device_reduce_dot(ctx, d_dghat, t->d_ghat, n_asu, &dlogk);
        if (out_dL_dlogk) *out_dL_dlogk = dlogk;

        int nb_p = (int)((n_asu + 255) / 256);
        int nb_v = (int)((nvox + 255) / 256);
        int nb_c = (int)((ncplx + 255) / 256);

        k_asu_div_mult_to_full<<<nb_v, 256>>>(
            d_dghat, ctx->d_orbit_mult, ctx->d_full_to_asu, scale_k / rho_bulk, ctx->d_scratch_r1, nvox
        );
        SNF_CUFFT_GOTO(cufftExecD2Z(ctx->plan_d2z[1], ctx->d_scratch_r1, ctx->d_scratch_c1), rc, cleanup_mb_bwd);

        k_multib_prep_bwd_cplx<<<nb_c, 256>>>(
            ctx->d_scratch_c1, d_act_ks, n_act, use_h,
            ctx->d_B_levels, ctx->d_stol2, ctx->d_f_water_0, ctx->d_f_H_0,
            ncplx, ctx->d_batch_c
        );
        SNF_CUFFT_GOTO(cufftExecZ2D(ctx->plan_z2d[total_b], ctx->d_batch_c, ctx->d_batch_r), rc, cleanup_mb_bwd);

        k_multib_unpack_bwd_asu<<<nb_p, 256>>>(
            ctx->d_batch_r, d_act_ks, n_act, use_h,
            ctx->d_asu_reps, ctx->d_orbit_mult, ctx->n_bulk / (double)nvox,
            n_asu, nvox, d_duO, d_duH
        );

        k_multib_gather_bwd<<<nb_p, 256>>>(
            t->d_gO_eff, t->d_gH_eff, t->d_mw_eff, t->d_z_saved, t->d_dz_draw,
            d_duO, d_duH, M_eff, use_h, n_asu, t->z0_basis, t->dz_basis,
            d_dgO, d_dgH, d_dz
        );

        SNF_CUDA_GOTO(cudaMemcpy(h_dL_dgO_eff, d_dgO, (size_t)M_eff * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_mb_bwd);
        if (use_h && h_dL_dgH_eff) {
            SNF_CUDA_GOTO(cudaMemcpy(h_dL_dgH_eff, d_dgH, (size_t)M_eff * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_mb_bwd);
        }
        SNF_CUDA_GOTO(cudaMemcpy(h_dL_dz_eff_raw, d_dz, (size_t)M_eff * (size_t)n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_mb_bwd);
    }
    rc = (int)cudaGetLastError();

cleanup_mb_bwd:
    if (d_dghat) cudaFree(d_dghat);
    if (d_duO) cudaFree(d_duO);
    if (d_duH) cudaFree(d_duH);
    if (d_dgO) cudaFree(d_dgO);
    if (d_dgH) cudaFree(d_dgH);
    if (d_dz) cudaFree(d_dz);
    if (d_act_ks) cudaFree(d_act_ks);
    return rc;
}

/* =========================================================================
 * Reciprocal-Space F_part FFT Gather / Scatter & Direct IT92 F_calc
 * ========================================================================= */
__global__ static void k_real_to_cplx(const double *r, cufftDoubleComplex *z, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { z[i].x = r[i]; z[i].y = 0.0; }
}

__global__ static void k_gather_hkl(
    const cufftDoubleComplex *F_grid, int nu, int nv, int nw,
    const int64_t *hkl, int64_t n_hkl, double scale, cufftDoubleComplex *out
) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_hkl) return;
    int64_t h = hkl[3 * r + 0];
    int64_t k = hkl[3 * r + 1];
    int64_t l = hkl[3 * r + 2];
    bool in_nyq = (h >= -(nu / 2)) && (h <= (nu - 1) / 2)
               && (k >= -(nv / 2)) && (k <= (nv - 1) / 2)
               && (l >= -(nw / 2)) && (l <= (nw - 1) / 2);
    if (!in_nyq) {
        out[r].x = 0.0;
        out[r].y = 0.0;
        return;
    }
    int64_t iu = ((h % nu) + nu) % nu;
    int64_t iv = ((k % nv) + nv) % nv;
    int64_t iw = ((l % nw) + nw) % nw;
    cufftDoubleComplex val = F_grid[(iu * nv + iv) * nw + iw];
    out[r].x = scale * val.x;
    out[r].y = scale * val.y;
}

__global__ static void k_scatter_hkl(
    const int64_t *hkl, const cufftDoubleComplex *dF, int64_t n_hkl,
    int nu, int nv, int nw, cufftDoubleComplex *Q
) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_hkl) return;
    int64_t h = hkl[3 * r + 0];
    int64_t k = hkl[3 * r + 1];
    int64_t l = hkl[3 * r + 2];
    bool in_nyq = (h >= -(nu / 2)) && (h <= (nu - 1) / 2)
               && (k >= -(nv / 2)) && (k <= (nv - 1) / 2)
               && (l >= -(nw / 2)) && (l <= (nw - 1) / 2);
    if (!in_nyq) return;
    int64_t iu = ((h % nu) + nu) % nu;
    int64_t iv = ((k % nv) + nv) % nv;
    int64_t iw = ((l % nw) + nw) % nw;
    int64_t lin = (iu * nv + iv) * nw + iw;
    snf_atomic_add_f64(&Q[lin].x, dF[r].x);
    snf_atomic_add_f64(&Q[lin].y, dF[r].y);
}

__global__ static void k_cplx_real_clamp_grad(
    const cufftDoubleComplex *Z, const double *ghat, const int32_t *full_to_asu,
    double scale_re, double rho_bulk, int clamp_nonneg, double *out_3d, int64_t nvox
) {
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nvox) return;
    double val = scale_re * Z[v].x;
    if (clamp_nonneg) {
        double rho = ghat[full_to_asu[v]] * rho_bulk;
        if (rho <= 0.0) val = 0.0;
    }
    out_3d[v] = val;
}

SNF_EXPORT int snf_cuda_solv_to_fpart(
    void *ctx_ptr, const double *h_solv_3d, double cell_vol,
    const int64_t *h_hkl, int64_t n_hkl, double *h_out_cplx
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    if (n_hkl <= 0) return 0;
    int rc_z = ensure_z2z_plan(ctx);
    if (rc_z != 0) return rc_z;

    int rc = 0;
    cufftDoubleComplex *d_z = NULL, *d_out = NULL;
    int64_t *d_hkl = NULL;
    SNF_CUDA_GOTO(cudaMalloc(&d_z, (size_t)ctx->nvox * sizeof(cufftDoubleComplex)), rc, cleanup_fpart);
    SNF_CUDA_GOTO(cudaMalloc(&d_hkl, (size_t)n_hkl * 3 * sizeof(int64_t)), rc, cleanup_fpart);
    SNF_CUDA_GOTO(cudaMalloc(&d_out, (size_t)n_hkl * sizeof(cufftDoubleComplex)), rc, cleanup_fpart);

    SNF_CUDA_GOTO(cudaMemcpy(ctx->d_scratch_r1, h_solv_3d, (size_t)ctx->nvox * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_fpart);
    SNF_CUDA_GOTO(cudaMemcpy(d_hkl, h_hkl, (size_t)n_hkl * 3 * sizeof(int64_t), cudaMemcpyHostToDevice), rc, cleanup_fpart);

    {
        int nb_v = (int)((ctx->nvox + 255) / 256);
        int nb_h = (int)((n_hkl + 255) / 256);
        k_real_to_cplx<<<nb_v, 256>>>(ctx->d_scratch_r1, d_z, ctx->nvox);
        SNF_CUFFT_GOTO(cufftExecZ2Z(ctx->plan_z2z_1, d_z, d_z, CUFFT_INVERSE), rc, cleanup_fpart);
        k_gather_hkl<<<nb_h, 256>>>(
            d_z, ctx->nu, ctx->nv, ctx->nw, d_hkl, n_hkl, cell_vol / (double)ctx->nvox, d_out
        );
        SNF_CUDA_GOTO(cudaMemcpy(h_out_cplx, d_out, (size_t)n_hkl * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost), rc, cleanup_fpart);
    }
    rc = (int)cudaGetLastError();

cleanup_fpart:
    if (d_z) cudaFree(d_z);
    if (d_hkl) cudaFree(d_hkl);
    if (d_out) cudaFree(d_out);
    return rc;
}

/* Shape-cached standalone Z2Z plan for solv_to_fpart(solv_3d, cell_vol, hkl) */
static int g_z2z_dims[3] = {0, 0, 0};
static bool g_has_z2z = false;
static cufftHandle g_plan_z2z;

SNF_EXPORT int snf_cuda_solv_to_fpart_raw(
    int nu, int nv, int nw,
    const double *h_solv_3d, double cell_vol,
    const int64_t *h_hkl, int64_t n_hkl, double *h_out_cplx
) {
    if (n_hkl <= 0) return 0;
    int64_t nvox = (int64_t)nu * nv * nw;
    if (!g_has_z2z || g_z2z_dims[0] != nu || g_z2z_dims[1] != nv || g_z2z_dims[2] != nw) {
        if (g_has_z2z) {
            cufftDestroy(g_plan_z2z);
            g_has_z2z = false;
        }
        SNF_CUFFT_CHECK(cufftPlan3d(&g_plan_z2z, nu, nv, nw, CUFFT_Z2Z));
        g_z2z_dims[0] = nu; g_z2z_dims[1] = nv; g_z2z_dims[2] = nw;
        g_has_z2z = true;
    }

    double *d_r = NULL;
    cufftDoubleComplex *d_z = NULL, *d_out = NULL;
    int64_t *d_hkl = NULL;
    cudaError_t err = cudaMalloc(&d_r, (size_t)nvox * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_z, (size_t)nvox * sizeof(cufftDoubleComplex));
    if (err == cudaSuccess) err = cudaMalloc(&d_hkl, (size_t)n_hkl * 3 * sizeof(int64_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_out, (size_t)n_hkl * sizeof(cufftDoubleComplex));
    if (err != cudaSuccess) {
        cudaFree(d_r); cudaFree(d_z); cudaFree(d_hkl); cudaFree(d_out);
        return (int)err;
    }

    cudaMemcpy(d_r, h_solv_3d, (size_t)nvox * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hkl, h_hkl, (size_t)n_hkl * 3 * sizeof(int64_t), cudaMemcpyHostToDevice);

    int nb_v = (int)((nvox + 255) / 256);
    int nb_h = (int)((n_hkl + 255) / 256);
    k_real_to_cplx<<<nb_v, 256>>>(d_r, d_z, nvox);
    cufftResult cres = cufftExecZ2Z(g_plan_z2z, d_z, d_z, CUFFT_INVERSE);
    if (cres != CUFFT_SUCCESS) {
        cudaFree(d_r); cudaFree(d_z); cudaFree(d_hkl); cudaFree(d_out);
        return 1000 + (int)cres;
    }
    k_gather_hkl<<<nb_h, 256>>>(d_z, nu, nv, nw, d_hkl, n_hkl, cell_vol / (double)nvox, d_out);
    cudaMemcpy(h_out_cplx, d_out, (size_t)n_hkl * sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost);

    cudaFree(d_r); cudaFree(d_z); cudaFree(d_hkl); cudaFree(d_out);
    return (int)cudaGetLastError();
}

SNF_EXPORT int snf_cuda_fpart_grad_to_asu(
    void *ctx_ptr, const double *h_ghat,
    const int64_t *h_hkl, const double *h_dF_cplx, int64_t n_hkl,
    int clamp_nonneg, double rho_bulk, double *h_out_grad_asu
) {
    SnfCudaGridCtx *ctx = (SnfCudaGridCtx *)ctx_ptr;
    int rc_z = ensure_z2z_plan(ctx);
    if (rc_z != 0) return rc_z;

    int rc = 0;
    cufftDoubleComplex *d_Q = NULL, *d_dF = NULL;
    int64_t *d_hkl = NULL;
    double *d_ghat = NULL, *d_out_asu = NULL;

    SNF_CUDA_GOTO(cudaMalloc(&d_Q, (size_t)ctx->nvox * sizeof(cufftDoubleComplex)), rc, cleanup_fpgrad);
    SNF_CUDA_GOTO(cudaMemset(d_Q, 0, (size_t)ctx->nvox * sizeof(cufftDoubleComplex)), rc, cleanup_fpgrad);
    SNF_CUDA_GOTO(cudaMalloc(&d_out_asu, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_fpgrad);
    if (clamp_nonneg) {
        SNF_CUDA_GOTO(cudaMalloc(&d_ghat, (size_t)ctx->n_asu * sizeof(double)), rc, cleanup_fpgrad);
        SNF_CUDA_GOTO(cudaMemcpy(d_ghat, h_ghat, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyHostToDevice), rc, cleanup_fpgrad);
    }
    if (n_hkl > 0) {
        SNF_CUDA_GOTO(cudaMalloc(&d_hkl, (size_t)n_hkl * 3 * sizeof(int64_t)), rc, cleanup_fpgrad);
        SNF_CUDA_GOTO(cudaMalloc(&d_dF, (size_t)n_hkl * sizeof(cufftDoubleComplex)), rc, cleanup_fpgrad);
        SNF_CUDA_GOTO(cudaMemcpy(d_hkl, h_hkl, (size_t)n_hkl * 3 * sizeof(int64_t), cudaMemcpyHostToDevice), rc, cleanup_fpgrad);
        SNF_CUDA_GOTO(cudaMemcpy(d_dF, h_dF_cplx, (size_t)n_hkl * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice), rc, cleanup_fpgrad);
        int nb_h = (int)((n_hkl + 255) / 256);
        k_scatter_hkl<<<nb_h, 256>>>(d_hkl, d_dF, n_hkl, ctx->nu, ctx->nv, ctx->nw, d_Q);
    }

    SNF_CUFFT_GOTO(cufftExecZ2Z(ctx->plan_z2z_1, d_Q, d_Q, CUFFT_FORWARD), rc, cleanup_fpgrad);
    {
        int nb_v = (int)((ctx->nvox + 255) / 256);
        int nb_p = (int)((ctx->n_asu + 255) / 256);
        k_cplx_real_clamp_grad<<<nb_v, 256>>>(
            d_Q, d_ghat, ctx->d_full_to_asu, ctx->cell_vol / (double)ctx->nvox,
            rho_bulk, clamp_nonneg, ctx->d_scratch_r1, ctx->nvox
        );
        k_full_to_asu_grad<<<nb_p, 256>>>(
            ctx->d_scratch_r1, ctx->d_orbit_offsets, ctx->d_orbit_order, rho_bulk, d_out_asu, ctx->n_asu
        );
        SNF_CUDA_GOTO(cudaMemcpy(h_out_grad_asu, d_out_asu, (size_t)ctx->n_asu * sizeof(double), cudaMemcpyDeviceToHost), rc, cleanup_fpgrad);
    }
    rc = (int)cudaGetLastError();

cleanup_fpgrad:
    if (d_Q) cudaFree(d_Q);
    if (d_dF) cudaFree(d_dF);
    if (d_hkl) cudaFree(d_hkl);
    if (d_ghat) cudaFree(d_ghat);
    if (d_out_asu) cudaFree(d_out_asu);
    return rc;
}

__global__ static void k_calc_fcalc(
    const double *hkl, const double *stol2, int64_t n_hkl,
    const double *xr_all, int n_atoms, int n_ops,
    const double *ff_table, const int32_t *atom_elem,
    const double *atom_biso, const double *atom_occ,
    double *out_cplx
) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_hkl) return;

    double h = hkl[3 * r + 0];
    double k = hkl[3 * r + 1];
    double l = hkl[3 * r + 2];
    double s2 = stol2[r];
    double acc_re = 0.0, acc_im = 0.0;
    const double twopi = 2.0 * M_PI;

    for (int a = 0; a < n_atoms; ++a) {
        double ff = ff_table[(int64_t)atom_elem[a] * n_hkl + r];
        double amp = atom_occ[a] * ff * exp(-atom_biso[a] * s2);
        const double *xra = xr_all + (int64_t)a * n_ops * 3;
        double ph_re = 0.0, ph_im = 0.0;
        for (int op = 0; op < n_ops; ++op) {
            double ang = twopi * (h * xra[3 * op + 0] + k * xra[3 * op + 1] + l * xra[3 * op + 2]);
            double s, c;
            sincos(ang, &s, &c);
            ph_re += c;
            ph_im += s;
        }
        acc_re += amp * ph_re;
        acc_im += amp * ph_im;
    }
    out_cplx[2 * r + 0] = acc_re;
    out_cplx[2 * r + 1] = acc_im;
}

SNF_EXPORT int snf_cuda_calc_fcalc(
    const double *h_hkl, const double *h_stol2, int64_t n_hkl,
    const double *h_xr_all, int n_atoms, int n_ops,
    const double *h_ff_table, const int32_t *h_atom_elem,
    const double *h_atom_biso, const double *h_atom_occ,
    double *h_out_cplx
) {
    if (n_hkl <= 0 || n_atoms <= 0) {
        if (n_hkl > 0) memset(h_out_cplx, 0, (size_t)n_hkl * 2 * sizeof(double));
        return 0;
    }

    int max_el = 0;
    for (int a = 0; a < n_atoms; ++a) {
        if (h_atom_elem[a] + 1 > max_el) max_el = h_atom_elem[a] + 1;
    }

    double *d_hkl = NULL, *d_s2 = NULL, *d_xr = NULL, *d_ff = NULL;
    double *d_bi = NULL, *d_oc = NULL, *d_out = NULL;
    int32_t *d_el = NULL;

    cudaError_t err = cudaMalloc(&d_hkl, (size_t)n_hkl * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_s2, (size_t)n_hkl * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_xr, (size_t)n_atoms * (size_t)n_ops * 3 * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_ff, (size_t)max_el * (size_t)n_hkl * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_el, (size_t)n_atoms * sizeof(int32_t));
    if (err == cudaSuccess) err = cudaMalloc(&d_bi, (size_t)n_atoms * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_oc, (size_t)n_atoms * sizeof(double));
    if (err == cudaSuccess) err = cudaMalloc(&d_out, (size_t)n_hkl * 2 * sizeof(double));
    if (err != cudaSuccess) {
        cudaFree(d_hkl); cudaFree(d_s2); cudaFree(d_xr); cudaFree(d_ff);
        cudaFree(d_el); cudaFree(d_bi); cudaFree(d_oc); cudaFree(d_out);
        return (int)err;
    }

    cudaMemcpy(d_hkl, h_hkl, (size_t)n_hkl * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s2, h_stol2, (size_t)n_hkl * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xr, h_xr_all, (size_t)n_atoms * (size_t)n_ops * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ff, h_ff_table, (size_t)max_el * (size_t)n_hkl * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_el, h_atom_elem, (size_t)n_atoms * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bi, h_atom_biso, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_oc, h_atom_occ, (size_t)n_atoms * sizeof(double), cudaMemcpyHostToDevice);

    int nb = (int)((n_hkl + 255) / 256);
    k_calc_fcalc<<<nb, 256>>>(d_hkl, d_s2, n_hkl, d_xr, n_atoms, n_ops, d_ff, d_el, d_bi, d_oc, d_out);
    cudaMemcpy(h_out_cplx, d_out, (size_t)n_hkl * 2 * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_hkl); cudaFree(d_s2); cudaFree(d_xr); cudaFree(d_ff);
    cudaFree(d_el); cudaFree(d_bi); cudaFree(d_oc); cudaFree(d_out);
    return (int)cudaGetLastError();
}
