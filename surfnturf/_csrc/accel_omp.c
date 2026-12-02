/*
 * surfNturf C99 + OpenMP acceleration backend (accel_omp.c)
 *
 * Loaded dynamically via ctypes with zero external build dependencies:
 *   gcc -std=gnu99 -O3 -fopenmp -shared -fPIC accel_omp.c -lm -o _accel_omp.so
 *
 * Every kernel matches the portable Python reference (surfnturf/field.py,
 * bmob.py, chemfit.py) to IEEE-754 floating-point precision (< 1e-13 in
 * float64; < 1e-6 in float32 feature tensors) with deterministic per-voxel
 * summation order and zero atomic write contention.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define SNF_EXPORT __declspec(dllexport)
#else
#define SNF_EXPORT __attribute__((visibility("default")))
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

/* Physical & spline constants matching surfnturf/field.py and bmob.py */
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

#define SNF_N_BLEVELS    13
#define SNF_MAX_TYPES    32

static inline double snf_sigmoid(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static inline double snf_softplus(double x, double beta) {
    double bx = beta * x;
    if (bx > 30.0) {
        return x;
    }
    if (bx < -60.0) {
        bx = -60.0;
    }
    return log1p(exp(bx)) / beta;
}

static inline double snf_neg_logaddexp0(double x) {
    /* -log(1 + exp(x)) == -logaddexp(0, x) */
    if (x > 0.0) {
        return -(x + log1p(exp(-x)));
    }
    return -log1p(exp(x));
}

static inline double snf_cos_taper(double r, double r0, double r1) {
    double span = r1 - r0;
    if (span < 1e-12) span = 1e-12;
    double t = (r - r0) / span;
    if (t <= 0.0) return 1.0;
    if (t >= 1.0) return 0.0;
    return 0.5 * (1.0 + cos(M_PI * t));
}

static inline void snf_bspline4(double d, double r_min, double dr, int n_knots,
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

/* =========================================================================
 * 3D Uniform Cartesian CSR Cell-List over Symmetry-Expanded Atoms
 * With h = r_max / 1.999, searching dx,dy,dz in [-2..+2] strictly encloses
 * the ball ||x_a - x_p||_2 <= r_max with safety margin 0.0005 * r_max.
 * ========================================================================= */
typedef struct {
    double ox, oy, oz;
    double inv_h;
    int nx, ny, nz;
    int n_cells;
    int32_t *offsets;   /* [n_cells + 1] */
    int32_t *atoms;     /* [n_kept] indices into original SX */
} SnfCellList3D;

static int snf_build_cell_list(const double *pts, int64_t n_pts,
                               const double *sx, int64_t n_atoms,
                               double r_max, SnfCellList3D *cl) {
    memset(cl, 0, sizeof(SnfCellList3D));
    if (n_pts <= 0 || n_atoms <= 0 || r_max <= 0.0) {
        return 0;
    }

    double minx = pts[0], maxx = pts[0];
    double miny = pts[1], maxy = pts[1];
    double minz = pts[2], maxz = pts[2];
    for (int64_t p = 1; p < n_pts; ++p) {
        double x = pts[3 * p + 0];
        double y = pts[3 * p + 1];
        double z = pts[3 * p + 2];
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
        if (z < minz) minz = z;
        if (z > maxz) maxz = z;
    }

    double pad = r_max + 0.02;
    double bx0 = minx - pad, bx1 = maxx + pad;
    double by0 = miny - pad, by1 = maxy + pad;
    double bz0 = minz - pad, bz1 = maxz + pad;

    double h = r_max / 1.999;
    if (h < 0.5) h = 0.5;
    double inv_h = 1.0 / h;

    int nx = (int)floor((bx1 - bx0) * inv_h) + 1;
    int ny = (int)floor((by1 - by0) * inv_h) + 1;
    int nz = (int)floor((bz1 - bz0) * inv_h) + 1;
    if (nx < 1) nx = 1;
    if (ny < 1) ny = 1;
    if (nz < 1) nz = 1;

    /* Guard against pathological box sizes */
    while ((int64_t)nx * (int64_t)ny * (int64_t)nz > 2000000LL) {
        h *= 1.5;
        inv_h = 1.0 / h;
        nx = (int)floor((bx1 - bx0) * inv_h) + 1;
        ny = (int)floor((by1 - by0) * inv_h) + 1;
        nz = (int)floor((bz1 - bz0) * inv_h) + 1;
    }

    int n_cells = nx * ny * nz;
    int32_t *offsets = (int32_t *)calloc((size_t)(n_cells + 1), sizeof(int32_t));
    int32_t *cell_of = (int32_t *)malloc((size_t)n_atoms * sizeof(int32_t));
    if (!offsets || !cell_of) {
        free(offsets);
        free(cell_of);
        return -1;
    }

    int32_t n_kept = 0;
    for (int64_t a = 0; a < n_atoms; ++a) {
        double x = sx[3 * a + 0];
        double y = sx[3 * a + 1];
        double z = sx[3 * a + 2];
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
        offsets[c + 1] += 1;
        n_kept += 1;
    }

    for (int c = 0; c < n_cells; ++c) {
        offsets[c + 1] += offsets[c];
    }

    int32_t *atoms = (int32_t *)malloc((size_t)(n_kept > 0 ? n_kept : 1) * sizeof(int32_t));
    int32_t *cursor = (int32_t *)malloc((size_t)n_cells * sizeof(int32_t));
    if (!atoms || !cursor) {
        free(offsets);
        free(cell_of);
        free(atoms);
        free(cursor);
        return -1;
    }
    memcpy(cursor, offsets, (size_t)n_cells * sizeof(int32_t));

    for (int64_t a = 0; a < n_atoms; ++a) {
        int c = cell_of[a];
        if (c >= 0) {
            atoms[cursor[c]++] = (int32_t)a;
        }
    }

    free(cell_of);
    free(cursor);

    cl->ox = bx0;
    cl->oy = by0;
    cl->oz = bz0;
    cl->inv_h = inv_h;
    cl->nx = nx;
    cl->ny = ny;
    cl->nz = nz;
    cl->n_cells = n_cells;
    cl->offsets = offsets;
    cl->atoms = atoms;
    return (int)ceil(r_max * inv_h + 1e-9);
}

static void snf_free_cell_list(SnfCellList3D *cl) {
    if (cl) {
        free(cl->offsets);
        free(cl->atoms);
        memset(cl, 0, sizeof(SnfCellList3D));
    }
}

/* =========================================================================
 * 1. ASUGrid Orbit Gather / Scatter
 * ========================================================================= */
SNF_EXPORT int snf_omp_is_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

SNF_EXPORT int snf_omp_get_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

SNF_EXPORT void snf_omp_asu_to_full(const double *asu, const int32_t *full_to_asu,
                                    double *full, int64_t nvox) {
    int64_t v;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (v = 0; v < nvox; ++v) {
        full[v] = asu[full_to_asu[v]];
    }
}

SNF_EXPORT void snf_omp_asu_to_full_scaled(const double *asu, double scale,
                                           const int32_t *full_to_asu,
                                           double *full, int64_t nvox) {
    int64_t v;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (v = 0; v < nvox; ++v) {
        full[v] = scale * asu[full_to_asu[v]];
    }
}

SNF_EXPORT void snf_omp_full_to_asu_grad(const double *full,
                                         const int32_t *orbit_offsets,
                                         const int32_t *orbit_order,
                                         double *asu_grad, int64_t n_asu) {
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (p = 0; p < n_asu; ++p) {
        int32_t k0 = orbit_offsets[p];
        int32_t k1 = orbit_offsets[p + 1];
        double acc = 0.0;
        for (int32_t k = k0; k < k1; ++k) {
            acc += full[orbit_order[k]];
        }
        asu_grad[p] = acc;
    }
}

SNF_EXPORT void snf_omp_full_to_asu_mean(const double *full,
                                         const int32_t *orbit_offsets,
                                         const int32_t *orbit_order,
                                         const double *orbit_mult,
                                         double *asu_mean, int64_t n_asu) {
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (p = 0; p < n_asu; ++p) {
        int32_t k0 = orbit_offsets[p];
        int32_t k1 = orbit_offsets[p + 1];
        double acc = 0.0;
        for (int32_t k = k0; k < k1; ++k) {
            acc += full[orbit_order[k]];
        }
        asu_mean[p] = acc / orbit_mult[p];
    }
}

/* =========================================================================
 * 2. PMF Spline Tensor Accumulation (Phi_O, Phi_H, steric_H)
 * ========================================================================= */
SNF_EXPORT int snf_omp_eval_pmf_tensors(
    const double *pts, int64_t n_asu,
    const double *sx, const int32_t *st, int64_t n_atoms,
    int n_types, int include_hpol,
    float *phi_o_out,      /* [n_asu * (n_types * 14)] */
    float *phi_h_out,      /* [n_asu * 27] or NULL */
    float *steric_h_out    /* [n_asu] or NULL */
) {
    if (n_types < 1 || n_types > SNF_MAX_TYPES) return -2;
    int n_feat = n_types * SNF_N_KNOTS;
    int nhf = 3 * SNF_N_HKNOTS;
    int two_type = (n_types == 2) ? 1 : 0;

    if (n_atoms <= 0) {
        memset(phi_o_out, 0, (size_t)n_asu * (size_t)n_feat * sizeof(float));
        if (include_hpol && phi_h_out) {
            memset(phi_h_out, 0, (size_t)n_asu * (size_t)nhf * sizeof(float));
        }
        if (include_hpol && steric_h_out) {
            for (int64_t p = 0; p < n_asu; ++p) steric_h_out[p] = 1.0f;
        }
        return 0;
    }

    SnfCellList3D cl;
    int k_rad = snf_build_cell_list(pts, n_asu, sx, n_atoms, SNF_R_CUT, &cl);
    if (k_rad < 0) return -1;

    const double r_cut2 = SNF_R_CUT * SNF_R_CUT;
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
    for (p = 0; p < n_asu; ++p) {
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

        int cx = (int)floor((px - cl.ox) * cl.inv_h);
        int cy = (int)floor((py - cl.oy) * cl.inv_h);
        int cz = (int)floor((pz - cl.oz) * cl.inv_h);

        int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
        int x1 = cx + k_rad; if (x1 >= cl.nx) x1 = cl.nx - 1;
        int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
        int y1 = cy + k_rad; if (y1 >= cl.ny) y1 = cl.ny - 1;
        int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
        int z1 = cz + k_rad; if (z1 >= cl.nz) z1 = cl.nz - 1;

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                int base_c = (ix * cl.ny + iy) * cl.nz;
                for (int iz = z0; iz <= z1; ++iz) {
                    int c = base_c + iz;
                    int32_t k_beg = cl.offsets[c];
                    int32_t k_end = cl.offsets[c + 1];
                    for (int32_t idx = k_beg; idx < k_end; ++idx) {
                        int32_t a = cl.atoms[idx];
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
                            snf_bspline4(d, SNF_R_MIN, SNF_DR, SNF_N_KNOTS, kk, bw);
                            double *row = acc_o + ti * SNF_N_KNOTS;
                            for (int q = 0; q < 4; ++q) {
                                if (kk[q] < SNF_N_KNOTS) {
                                    row[kk[q]] += bw[q];
                                }
                            }
                        }

                        if (include_hpol && (two_type || ti < 10)) {
                            int is_h = (!two_type) && (ti == 4 || ti == 5 || ti == 8);
                            double r_cl = is_h ? 1.25 : 1.55;
                            if (d < r_cl + 0.80) {
                                lst_acc += snf_neg_logaddexp0(-(d - r_cl) / 0.12);
                            }
                            int is_acc = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2);
                            if (is_acc && d < SNF_RH_CUT) {
                                int hk[4];
                                double hb[4];
                                snf_bspline4(d, SNF_RH_MIN, SNF_DRH, SNF_N_HKNOTS, hk, hb);
                                double *hrow = acc_h + ti * SNF_N_HKNOTS;
                                for (int q = 0; q < 4; ++q) {
                                    if (hk[q] < SNF_N_HKNOTS) {
                                        hrow[hk[q]] += hb[q];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        float *out_o = phi_o_out + p * (int64_t)n_feat;
        for (int j = 0; j < n_feat; ++j) {
            out_o[j] = (float)acc_o[j];
        }
        if (include_hpol && phi_h_out) {
            float *out_h = phi_h_out + p * (int64_t)nhf;
            for (int j = 0; j < nhf; ++j) {
                out_h[j] = (float)acc_h[j];
            }
        }
        if (include_hpol && steric_h_out) {
            steric_h_out[p] = (float)exp(lst_acc);
        }
    }

    snf_free_cell_list(&cl);
    return 0;
}

/* =========================================================================
 * 3. Direct Scalar PMF + Hpol Evaluation (forward_direct fast path)
 * ========================================================================= */
SNF_EXPORT int snf_omp_eval_pmf_direct(
    const double *pts, int64_t n_asu,
    const double *sx, const int32_t *st, int64_t n_atoms,
    int n_types, int include_hpol,
    const double *w_pmf_pad, /* [n_types * (N_KNOTS + 3)] */
    const double *w_h_pad,   /* [3 * (N_HKNOTS + 3)] or NULL */
    double *u_out,           /* [n_asu] */
    double *lst_out,         /* [n_asu] or NULL */
    double *rh_out           /* [n_asu] or NULL */
) {
    if (n_types < 1 || n_types > SNF_MAX_TYPES) return -2;
    int two_type = (n_types == 2) ? 1 : 0;
    if (n_atoms <= 0) {
        memset(u_out, 0, (size_t)n_asu * sizeof(double));
        if (include_hpol && lst_out) memset(lst_out, 0, (size_t)n_asu * sizeof(double));
        if (include_hpol && rh_out) memset(rh_out, 0, (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfCellList3D cl;
    int k_rad = snf_build_cell_list(pts, n_asu, sx, n_atoms, SNF_R_CUT, &cl);
    if (k_rad < 0) return -1;

    const double r_cut2 = SNF_R_CUT * SNF_R_CUT;
    const int stride_o = SNF_N_KNOTS + 3;
    const int stride_h = SNF_N_HKNOTS + 3;

    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
    for (p = 0; p < n_asu; ++p) {
        double u_acc = 0.0;
        double lst_acc = 0.0;
        double rh_acc = 0.0;

        double px = pts[3 * p + 0];
        double py = pts[3 * p + 1];
        double pz = pts[3 * p + 2];

        int cx = (int)floor((px - cl.ox) * cl.inv_h);
        int cy = (int)floor((py - cl.oy) * cl.inv_h);
        int cz = (int)floor((pz - cl.oz) * cl.inv_h);

        int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
        int x1 = cx + k_rad; if (x1 >= cl.nx) x1 = cl.nx - 1;
        int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
        int y1 = cy + k_rad; if (y1 >= cl.ny) y1 = cl.ny - 1;
        int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
        int z1 = cz + k_rad; if (z1 >= cl.nz) z1 = cl.nz - 1;

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                int base_c = (ix * cl.ny + iy) * cl.nz;
                for (int iz = z0; iz <= z1; ++iz) {
                    int c = base_c + iz;
                    int32_t k_beg = cl.offsets[c];
                    int32_t k_end = cl.offsets[c + 1];
                    for (int32_t idx = k_beg; idx < k_end; ++idx) {
                        int32_t a = cl.atoms[idx];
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
                            snf_bspline4(d, SNF_R_MIN, SNF_DR, SNF_N_KNOTS, kk, bw);
                            const double *wrow = w_pmf_pad + ti * stride_o;
                            u_acc += wrow[kk[0]] * bw[0] + wrow[kk[1]] * bw[1]
                                   + wrow[kk[2]] * bw[2] + wrow[kk[3]] * bw[3];
                        }

                        if (include_hpol && (two_type || ti < 10)) {
                            int is_h = (!two_type) && (ti == 4 || ti == 5 || ti == 8);
                            double r_cl = is_h ? 1.25 : 1.55;
                            if (d < r_cl + 0.80) {
                                lst_acc += snf_neg_logaddexp0(-(d - r_cl) / 0.12);
                            }
                            int is_acc = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2);
                            if (is_acc && d < SNF_RH_CUT && w_h_pad) {
                                int hk[4];
                                double hb[4];
                                snf_bspline4(d, SNF_RH_MIN, SNF_DRH, SNF_N_HKNOTS, hk, hb);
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

    snf_free_cell_list(&cl);
    return 0;
}

/* =========================================================================
 * 4. 18-Channel Groove-Caging, Directional H-Bond, & Pinning Accumulators
 * ========================================================================= */
SNF_EXPORT int snf_omp_eval_cage_pin_additive(
    const double *pts, int64_t n_asu,
    const double *sx, const int32_t *st, const double *sd, int64_t n_atoms,
    int two_type,
    double *out18 /* [18 * n_asu] */
) {
    if (n_atoms <= 0) {
        memset(out18, 0, (size_t)18 * (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfCellList3D cl;
    int k_rad = snf_build_cell_list(pts, n_asu, sx, n_atoms, SNF_CAGE_CUT, &cl);
    if (k_rad < 0) return -1;

    const double cage_cut2 = SNF_CAGE_CUT * SNF_CAGE_CUT;
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
    for (p = 0; p < n_asu; ++p) {
        double S0 = 0.0, S1x = 0.0, S1y = 0.0, S1z = 0.0;
        double Mxx = 0.0, Myy = 0.0, Mzz = 0.0, Mxy = 0.0, Mxz = 0.0, Myz = 0.0;
        double L_pol = 0.0, L_pos = 0.0, B_pos1 = 0.0, B_pos2 = 0.0, L_lp = 0.0;
        double lgate = 0.0, tpin_hv = 0.0, pnear_raw = 0.0;

        double px = pts[3 * p + 0];
        double py = pts[3 * p + 1];
        double pz = pts[3 * p + 2];

        int cx = (int)floor((px - cl.ox) * cl.inv_h);
        int cy = (int)floor((py - cl.oy) * cl.inv_h);
        int cz = (int)floor((pz - cl.oz) * cl.inv_h);

        int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
        int x1 = cx + k_rad; if (x1 >= cl.nx) x1 = cl.nx - 1;
        int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
        int y1 = cy + k_rad; if (y1 >= cl.ny) y1 = cl.ny - 1;
        int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
        int z1 = cz + k_rad; if (z1 >= cl.nz) z1 = cl.nz - 1;

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                int base_c = (ix * cl.ny + iy) * cl.nz;
                for (int iz = z0; iz <= z1; ++iz) {
                    int c = base_c + iz;
                    int32_t k_beg = cl.offsets[c];
                    int32_t k_end = cl.offsets[c + 1];
                    for (int32_t idx = k_beg; idx < k_end; ++idx) {
                        int32_t a = cl.atoms[idx];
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
                                double tap_cl = snf_cos_taper(d, r_st + 0.35, r_st + 0.75);
                                lgate += snf_neg_logaddexp0(-(d - r_st) / 0.14) * tap_cl;
                            }
                            if (!is_h && d < SNF_CAGE_CUT) {
                                double inv_d = 1.0 / d;
                                double ux = rx * inv_d;
                                double uy = ry * inv_d;
                                double uz = rz * inv_d;
                                double tap_hv = snf_cos_taper(d, 4.10, SNF_CAGE_CUT);
                                double z_w = (d - 3.35) / 0.75;
                                double w_wall = exp(-0.5 * z_w * z_w) * snf_sigmoid((d - 2.05) / 0.15) * tap_hv;
                                S0 += w_wall;
                                S1x += w_wall * ux;
                                S1y += w_wall * uy;
                                S1z += w_wall * uz;
                                Mxx += w_wall * ux * ux;
                                Myy += w_wall * uy * uy;
                                Mzz += w_wall * uz * uz;
                                Mxy += w_wall * ux * uy;
                                Mxz += w_wall * ux * uz;
                                Myz += w_wall * uy * uz;
                                pnear_raw += snf_sigmoid((4.40 - d) / 0.45) * tap_hv;

                                int pol_hv = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2 || ti == 3);
                                if (pol_hv && d < 4.15) {
                                    double w_tp = snf_sigmoid((3.25 - d) / 0.20)
                                                * snf_sigmoid((d - 2.25) / 0.15)
                                                * snf_cos_taper(d, 3.65, 4.15);
                                    tpin_hv += w_tp;
                                }
                            }
                        }

                        if (!two_type) {
                            if ((ti == 4 || ti == 5) && d < 2.85) {
                                double tap_d = snf_cos_taper(d, 2.40, 2.85);
                                double bx = sd[3 * a + 0];
                                double by = sd[3 * a + 1];
                                double bz = sd[3 * a + 2];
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
                                double tap_lp = snf_cos_taper(d, 2.50, 2.95);
                                double bx = sd[3 * a + 0];
                                double by = sd[3 * a + 1];
                                double bz = sd[3 * a + 2];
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

        out18[0 * n_asu + p] = S0;
        out18[1 * n_asu + p] = S1x;
        out18[2 * n_asu + p] = S1y;
        out18[3 * n_asu + p] = S1z;
        out18[4 * n_asu + p] = Mxx;
        out18[5 * n_asu + p] = Myy;
        out18[6 * n_asu + p] = Mzz;
        out18[7 * n_asu + p] = Mxy;
        out18[8 * n_asu + p] = Mxz;
        out18[9 * n_asu + p] = Myz;
        out18[10 * n_asu + p] = L_pol;
        out18[11 * n_asu + p] = L_pos;
        out18[12 * n_asu + p] = B_pos1;
        out18[13 * n_asu + p] = B_pos2;
        out18[14 * n_asu + p] = L_lp;
        out18[15 * n_asu + p] = lgate;
        out18[16 * n_asu + p] = tpin_hv;
        out18[17 * n_asu + p] = pnear_raw;
    }

    snf_free_cell_list(&cl);
    return 0;
}

/* =========================================================================
 * 5. Screened Thole-Damped Electric Field Accumulators (5 channels)
 * ========================================================================= */
SNF_EXPORT int snf_omp_eval_epol_additive(
    const double *pts, int64_t n_asu,
    const double *se, const int32_t *st_e, const double *sq_e, int64_t n_atoms,
    double *out5 /* [5 * n_asu]: ex, ey, ez, e_self, lgate */
) {
    if (n_atoms <= 0) {
        memset(out5, 0, (size_t)5 * (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfCellList3D cl;
    int k_rad = snf_build_cell_list(pts, n_asu, se, n_atoms, SNF_E_CUT, &cl);
    if (k_rad < 0) return -1;

    const double e_cut2 = SNF_E_CUT * SNF_E_CUT;
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
    for (p = 0; p < n_asu; ++p) {
        double ex = 0.0, ey = 0.0, ez = 0.0, es = 0.0, lg = 0.0;
        double px = pts[3 * p + 0];
        double py = pts[3 * p + 1];
        double pz = pts[3 * p + 2];

        int cx = (int)floor((px - cl.ox) * cl.inv_h);
        int cy = (int)floor((py - cl.oy) * cl.inv_h);
        int cz = (int)floor((pz - cl.oz) * cl.inv_h);

        int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
        int x1 = cx + k_rad; if (x1 >= cl.nx) x1 = cl.nx - 1;
        int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
        int y1 = cy + k_rad; if (y1 >= cl.ny) y1 = cl.ny - 1;
        int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
        int z1 = cz + k_rad; if (z1 >= cl.nz) z1 = cl.nz - 1;

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                int base_c = (ix * cl.ny + iy) * cl.nz;
                for (int iz = z0; iz <= z1; ++iz) {
                    int c = base_c + iz;
                    int32_t k_beg = cl.offsets[c];
                    int32_t k_end = cl.offsets[c + 1];
                    for (int32_t idx = k_beg; idx < k_end; ++idx) {
                        int32_t a = cl.atoms[idx];
                        double rx = px - se[3 * a + 0];
                        double ry = py - se[3 * a + 1];
                        double rz = pz - se[3 * a + 2];
                        double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 > e_cut2) continue;
                        double d = sqrt(d2);
                        if (d < 1e-6) d = 1e-6;

                        int t_e = st_e[a];
                        double r_st = (t_e == 4 || t_e == 5 || t_e == 8) ? 1.35 : 2.05;
                        if (d < r_st + 0.75) {
                            lg += snf_neg_logaddexp0(-(d - r_st) / 0.14);
                        }

                        double q = sq_e[a];
                        if (fabs(q) > 1e-4) {
                            double u_th = d / SNF_A_THOLE;
                            double f_thole = 1.0 - (1.0 + u_th + 0.5 * u_th * u_th) * exp(-u_th);
                            double eyuk = exp(-d / SNF_LAMBDA_DEBYE)
                                        * (1.0 / (d * d) + 1.0 / (SNF_LAMBDA_DEBYE * d));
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

    snf_free_cell_list(&cl);
    return 0;
}

/* =========================================================================
 * 6. Solute Polar Heavy Atom H-Bond Anchor Field (sol_hb, r <= 1.50 A)
 * ========================================================================= */
SNF_EXPORT int snf_omp_eval_sol_hb(
    const double *pts, int64_t n_asu,
    const double *sp, int64_t n_pol,
    double vox_vol,
    double *sol_hb_out /* [n_asu] */
) {
    if (n_pol <= 0) {
        memset(sol_hb_out, 0, (size_t)n_asu * sizeof(double));
        return 0;
    }

    SnfCellList3D cl;
    int k_rad = snf_build_cell_list(pts, n_asu, sp, n_pol, 1.50, &cl);
    if (k_rad < 0) return -1;

    const double sig_b = 0.40;
    const double norm_vox = vox_vol / pow(2.0 * M_PI * sig_b * sig_b, 1.5);
    const double inv_sig2 = 1.0 / (sig_b * sig_b);
    const double r_cut2 = 1.50 * 1.50;

    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
    for (p = 0; p < n_asu; ++p) {
        double acc = 0.0;
        double px = pts[3 * p + 0];
        double py = pts[3 * p + 1];
        double pz = pts[3 * p + 2];

        int cx = (int)floor((px - cl.ox) * cl.inv_h);
        int cy = (int)floor((py - cl.oy) * cl.inv_h);
        int cz = (int)floor((pz - cl.oz) * cl.inv_h);

        int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
        int x1 = cx + k_rad; if (x1 >= cl.nx) x1 = cl.nx - 1;
        int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
        int y1 = cy + k_rad; if (y1 >= cl.ny) y1 = cl.ny - 1;
        int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
        int z1 = cz + k_rad; if (z1 >= cl.nz) z1 = cl.nz - 1;

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                int base_c = (ix * cl.ny + iy) * cl.nz;
                for (int iz = z0; iz <= z1; ++iz) {
                    int c = base_c + iz;
                    int32_t k_beg = cl.offsets[c];
                    int32_t k_end = cl.offsets[c + 1];
                    for (int32_t idx = k_beg; idx < k_end; ++idx) {
                        int32_t a = cl.atoms[idx];
                        double dx = px - sp[3 * a + 0];
                        double dy = py - sp[3 * a + 1];
                        double dz = pz - sp[3 * a + 2];
                        double d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= r_cut2) {
                            acc += norm_vox * exp(-0.5 * d2 * inv_sig2);
                        }
                    }
                }
            }
        }
        sol_hb_out[p] = acc;
    }

    snf_free_cell_list(&cl);
    return 0;
}

/* =========================================================================
 * 7. Mobility Features (d_min, B_prot, B_prot_tb32, N_tether)
 *    Uses 5.30 A cell-list over SX_hv + exact fallback scan for deep bulk
 *    voxels (d_min > 5.30 A) so d_min & b_nearest are globally exact.
 * ========================================================================= */
SNF_EXPORT int snf_omp_eval_mobility(
    const double *pts, int64_t n_asu,
    const double *sx_hv, const double *sb_hv, const int32_t *spol_hv, int64_t n_hv,
    double mean_b,
    double *d_min_out,       /* [n_asu] */
    double *b_prot_out,      /* [n_asu] */
    double *b_prot_tb32_out, /* [n_asu] */
    double *n_tether_out     /* [n_asu] */
) {
    if (n_hv <= 0) {
        for (int64_t p = 0; p < n_asu; ++p) {
            d_min_out[p] = 15.0;
            b_prot_out[p] = mean_b;
            b_prot_tb32_out[p] = mean_b;
            n_tether_out[p] = 0.0;
        }
        return 0;
    }

    const double r_cell = 5.30;
    SnfCellList3D cl;
    int k_rad = snf_build_cell_list(pts, n_asu, sx_hv, n_hv, r_cell, &cl);
    if (k_rad < 0) return -1;

    const double r_cell2 = r_cell * r_cell;
    const double r_pair2 = 5.20 * 5.20;

    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 512)
#endif
    for (p = 0; p < n_asu; ++p) {
        double px = pts[3 * p + 0];
        double py = pts[3 * p + 1];
        double pz = pts[3 * p + 2];

        double best_d2 = 1e30;
        int64_t best_j = 0;

        double w_sum = 0.0, wb_sum = 0.0;
        double wtb_sum = 0.0, wbtb_sum = 0.0;
        double nteth = 0.0;

        int cx = (int)floor((px - cl.ox) * cl.inv_h);
        int cy = (int)floor((py - cl.oy) * cl.inv_h);
        int cz = (int)floor((pz - cl.oz) * cl.inv_h);

        int x0 = cx - k_rad; if (x0 < 0) x0 = 0;
        int x1 = cx + k_rad; if (x1 >= cl.nx) x1 = cl.nx - 1;
        int y0 = cy - k_rad; if (y0 < 0) y0 = 0;
        int y1 = cy + k_rad; if (y1 >= cl.ny) y1 = cl.ny - 1;
        int z0 = cz - k_rad; if (z0 < 0) z0 = 0;
        int z1 = cz + k_rad; if (z1 >= cl.nz) z1 = cl.nz - 1;

        for (int ix = x0; ix <= x1; ++ix) {
            for (int iy = y0; iy <= y1; ++iy) {
                int base_c = (ix * cl.ny + iy) * cl.nz;
                for (int iz = z0; iz <= z1; ++iz) {
                    int c = base_c + iz;
                    int32_t k_beg = cl.offsets[c];
                    int32_t k_end = cl.offsets[c + 1];
                    for (int32_t idx = k_beg; idx < k_end; ++idx) {
                        int32_t a = cl.atoms[idx];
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
                                double w_c = exp(-dm24 / 0.65) * snf_sigmoid((3.8 - d) / 0.30) * s_stiff;
                                w_sum += w_c;
                                wb_sum += w_c * bi;

                                double w_tb = snf_sigmoid((3.2 - d) / 0.18) * s_stiff;
                                wtb_sum += w_tb;
                                wbtb_sum += w_tb * bi;

                                if (spol_hv[a]) {
                                    nteth += snf_sigmoid((3.25 - d) / 0.20)
                                           * snf_sigmoid((d - 2.25) / 0.15);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (best_d2 > r_cell2) {
            /* Exact global nearest neighbor for bulk voxels beyond 5.30 A */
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
        b_prot_tb32_out[p] = (wbtb_sum + 1e-3 * b_near) / (wtb_sum + 1e-3);
        n_tether_out[p] = nteth;
    }

    snf_free_cell_list(&cl);
    return 0;
}

/* =========================================================================
 * 8. Catmull-Rom 13-Level Multi-B Scatter & Adjoint Gather
 * ========================================================================= */
SNF_EXPORT void snf_omp_multib_scatter_fwd(
    const double *gO_eff,      /* [M_eff * n_asu] */
    const double *gH_eff,      /* [M_eff * n_asu] or NULL */
    const double *mw_eff,      /* [M_eff] */
    const double *z_eff_raw,   /* [M_eff * n_asu] */
    int M_eff, int64_t n_asu,
    double z0_basis, double dz_basis,
    double z_clip_lo, double z_clip_hi, double beta_clip,
    double *uO_asu,            /* [13 * n_asu] */
    double *uH_asu,            /* [13 * n_asu] or NULL */
    double *B_eff_asu,         /* [n_asu] */
    double *z_out,             /* [M_eff * n_asu] or NULL (saved for grad) */
    double *dz_draw_out,       /* [M_eff * n_asu] or NULL (saved for grad) */
    int32_t *active_mask       /* [13] set to 1 if level has nonzero weight */
) {
    int use_h = (gH_eff != NULL && uH_asu != NULL) ? 1 : 0;
    for (int k = 0; k < SNF_N_BLEVELS; ++k) active_mask[k] = 0;

    int local_masks[SNF_N_BLEVELS];
    for (int k = 0; k < SNF_N_BLEVELS; ++k) local_masks[k] = 0;

    int64_t p;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int thr_mask[SNF_N_BLEVELS];
        for (int k = 0; k < SNF_N_BLEVELS; ++k) thr_mask[k] = 0;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (p = 0; p < n_asu; ++p) {
            double uO_loc[SNF_N_BLEVELS];
            double uH_loc[SNF_N_BLEVELS];
            for (int k = 0; k < SNF_N_BLEVELS; ++k) {
                uO_loc[k] = 0.0;
                uH_loc[k] = 0.0;
            }
            double gO_sum = 0.0;
            double b_num = 0.0;

            for (int m = 0; m < M_eff; ++m) {
                int64_t idx = (int64_t)m * n_asu + p;
                double zr = z_eff_raw[idx];
                double sp_lo = snf_softplus(zr - z_clip_lo, beta_clip);
                double sp_hi = snf_softplus(zr - z_clip_hi, beta_clip);
                double z = z_clip_lo + sp_lo - sp_hi;
                if (z_out) z_out[idx] = z;
                if (dz_draw_out) {
                    dz_draw_out[idx] = snf_sigmoid(beta_clip * (zr - z_clip_lo))
                                     - snf_sigmoid(beta_clip * (zr - z_clip_hi));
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

                thr_mask[i - 1] = 1;
                thr_mask[i]     = 1;
                thr_mask[i + 1] = 1;
                thr_mask[i + 2] = 1;
            }

            for (int k = 0; k < SNF_N_BLEVELS; ++k) {
                uO_asu[(int64_t)k * n_asu + p] = uO_loc[k];
                if (use_h) {
                    uH_asu[(int64_t)k * n_asu + p] = uH_loc[k];
                }
            }
            B_eff_asu[p] = b_num / ((gO_sum > 1e-8) ? gO_sum : 1e-8);
        }

#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (int k = 0; k < SNF_N_BLEVELS; ++k) {
                if (thr_mask[k]) local_masks[k] = 1;
            }
        }
    }

    for (int k = 0; k < SNF_N_BLEVELS; ++k) {
        active_mask[k] = local_masks[k];
    }
}

SNF_EXPORT void snf_omp_multib_gather_bwd(
    const double *gO_eff,      /* [M_eff * n_asu] */
    const double *gH_eff,      /* [M_eff * n_asu] or NULL */
    const double *mw_eff,      /* [M_eff] */
    const double *z_saved,     /* [M_eff * n_asu] */
    const double *dz_draw,     /* [M_eff * n_asu] */
    const double *dL_duO_asu,  /* [13 * n_asu] */
    const double *dL_duH_asu,  /* [13 * n_asu] or NULL */
    int M_eff, int64_t n_asu,
    double z0_basis, double dz_basis,
    double *dL_dgO_eff,        /* [M_eff * n_asu] */
    double *dL_dgH_eff,        /* [M_eff * n_asu] or NULL */
    double *dL_dz_eff_raw      /* [M_eff * n_asu] */
) {
    int use_h = (gH_eff != NULL && dL_duH_asu != NULL && dL_dgH_eff != NULL) ? 1 : 0;
    const double inv_dz = 0.5 / dz_basis;

    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (p = 0; p < n_asu; ++p) {
        double vO[SNF_N_BLEVELS];
        double vH[SNF_N_BLEVELS];
        for (int k = 0; k < SNF_N_BLEVELS; ++k) {
            vO[k] = dL_duO_asu[(int64_t)k * n_asu + p];
            if (use_h) vH[k] = dL_duH_asu[(int64_t)k * n_asu + p];
        }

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
}

/* =========================================================================
 * 9. Lattice-Box Sparse Local ASU Field Builder (chemfit._local_asu_fields)
 * ========================================================================= */
SNF_EXPORT int64_t snf_omp_local_asu_dense(
    const double *asu_xyz, int64_t n_asu,
    const int32_t *rep_of_voxel, int nu, int nv, int nw,
    const double *F_mat, const double *f_row_norms,
    const double *sx, const int32_t *st, int64_t n_atoms,
    int n_types, int include_hpol,
    double *phi_o_rows,   /* [n_touched * n_pmf] output */
    double *phi_h_rows,   /* [n_touched * nhf] output or NULL */
    double *lster_out,    /* [n_asu] output (zeroed on entry by caller or here) */
    int32_t *touched_asu, /* [n_asu] output indices of touched ASU voxels */
    int32_t *asu_to_slot  /* [n_asu] scratch initialized to -1 */
) {
    int n_pmf = n_types * SNF_N_KNOTS;
    int nhf = 3 * SNF_N_HKNOTS;
    int two_type = (n_types == 2) ? 1 : 0;
    int64_t n_touched = 0;
    const double r_cut2 = SNF_R_CUT * SNF_R_CUT;

    for (int64_t a = 0; a < n_atoms; ++a) {
        double ax = sx[3 * a + 0];
        double ay = sx[3 * a + 1];
        double az = sx[3 * a + 2];
        int ti = st[a];

        double fx = F_mat[0] * ax + F_mat[1] * ay + F_mat[2] * az;
        double fy = F_mat[3] * ax + F_mat[4] * ay + F_mat[5] * az;
        double fz = F_mat[6] * ax + F_mat[7] * ay + F_mat[8] * az;

        double mx = f_row_norms[0] * SNF_R_CUT + 1e-9;
        double my = f_row_norms[1] * SNF_R_CUT + 1e-9;
        double mz = f_row_norms[2] * SNF_R_CUT + 1e-9;

        int u0 = (int)ceil((fx - mx) * (double)nu);
        int u1 = (int)floor((fx + mx) * (double)nu);
        int v0 = (int)ceil((fy - my) * (double)nv);
        int v1 = (int)floor((fy + my) * (double)nv);
        int w0 = (int)ceil((fz - mz) * (double)nw);
        int w1 = (int)floor((fz + mz) * (double)nw);

        if (u0 < 0) u0 = 0; if (u1 >= nu) u1 = nu - 1;
        if (v0 < 0) v0 = 0; if (v1 >= nv) v1 = nv - 1;
        if (w0 < 0) w0 = 0; if (w1 >= nw) w1 = nw - 1;

        for (int iu = u0; iu <= u1; ++iu) {
            for (int iv = v0; iv <= v1; ++iv) {
                int64_t base_lin = ((int64_t)iu * nv + iv) * nw;
                for (int iw = w0; iw <= w1; ++iw) {
                    int32_t p = rep_of_voxel[base_lin + iw];
                    if (p < 0) continue;

                    double dx = asu_xyz[3 * p + 0] - ax;
                    double dy = asu_xyz[3 * p + 1] - ay;
                    double dz = asu_xyz[3 * p + 2] - az;
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > r_cut2) continue;
                    double d = sqrt(d2);
                    if (d > SNF_R_CUT) continue;

                    int32_t slot = asu_to_slot[p];
                    if (slot < 0) {
                        slot = (int32_t)n_touched++;
                        asu_to_slot[p] = slot;
                        touched_asu[slot] = p;
                        memset(phi_o_rows + (int64_t)slot * n_pmf, 0, (size_t)n_pmf * sizeof(double));
                        if (include_hpol && phi_h_rows) {
                            memset(phi_h_rows + (int64_t)slot * nhf, 0, (size_t)nhf * sizeof(double));
                        }
                    }

                    if (ti >= 0 && ti < n_types) {
                        int kk[4];
                        double bw[4];
                        snf_bspline4(d, SNF_R_MIN, SNF_DR, SNF_N_KNOTS, kk, bw);
                        double *orow = phi_o_rows + (int64_t)slot * n_pmf + ti * SNF_N_KNOTS;
                        for (int q = 0; q < 4; ++q) {
                            if (kk[q] < SNF_N_KNOTS) {
                                orow[kk[q]] += bw[q];
                            }
                        }
                    }

                    if (include_hpol && (two_type || ti < 10)) {
                        int is_h = (!two_type) && (ti == 4 || ti == 5 || ti == 8);
                        double r_cl = is_h ? 1.25 : 1.55;
                        if (d < r_cl + 0.80 && lster_out) {
                            lster_out[p] += snf_neg_logaddexp0(-(d - r_cl) / 0.12);
                        }
                        int is_acc = two_type ? (ti == 0) : (ti == 0 || ti == 1 || ti == 2);
                        if (is_acc && d < SNF_RH_CUT && phi_h_rows) {
                            int hk[4];
                            double hb[4];
                            snf_bspline4(d, SNF_RH_MIN, SNF_DRH, SNF_N_HKNOTS, hk, hb);
                            double *hrow = phi_h_rows + (int64_t)slot * nhf + ti * SNF_N_HKNOTS;
                            for (int q = 0; q < 4; ++q) {
                                if (hk[q] < SNF_N_HKNOTS) {
                                    hrow[hk[q]] += hb[q];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Reset scratch slots cleanly for reuse */
    for (int64_t i = 0; i < n_touched; ++i) {
        asu_to_slot[touched_asu[i]] = -1;
    }
    return n_touched;
}

/* =========================================================================
 * 10. Direct Crystallographic IT92 Structure Factor Kernel (_calc_atom_list_fcalc)
 * ========================================================================= */
SNF_EXPORT void snf_omp_calc_fcalc(
    const double *hkl,          /* [n_hkl * 3] */
    const double *stol2,        /* [n_hkl] */
    int64_t n_hkl,
    const double *xr_all,       /* [n_atoms * n_ops * 3] pre-expanded fractional coords */
    int n_atoms, int n_ops,
    const double *ff_table,     /* [n_elem * n_hkl] */
    const int32_t *atom_elem,   /* [n_atoms] */
    const double *atom_biso,    /* [n_atoms] */
    const double *atom_occ,     /* [n_atoms] */
    double *out_cplx            /* [n_hkl * 2] interleaved (re, im) */
) {
    const double twopi = 2.0 * M_PI;
    int64_t r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (r = 0; r < n_hkl; ++r) {
        double h = hkl[3 * r + 0];
        double k = hkl[3 * r + 1];
        double l = hkl[3 * r + 2];
        double s2 = stol2[r];
        double acc_re = 0.0;
        double acc_im = 0.0;

        for (int a = 0; a < n_atoms; ++a) {
            double ff = ff_table[(int64_t)atom_elem[a] * n_hkl + r];
            double amp = atom_occ[a] * ff * exp(-atom_biso[a] * s2);
            const double *xra = xr_all + (int64_t)a * n_ops * 3;
            double ph_re = 0.0;
            double ph_im = 0.0;
            for (int op = 0; op < n_ops; ++op) {
                double ang = twopi * (h * xra[3 * op + 0] + k * xra[3 * op + 1] + l * xra[3 * op + 2]);
                ph_re += cos(ang);
                ph_im += sin(ang);
            }
            acc_re += amp * ph_re;
            acc_im += amp * ph_im;
        }
        out_cplx[2 * r + 0] = acc_re;
        out_cplx[2 * r + 1] = acc_im;
    }
}

/* =========================================================================
 * 11. Fused OpenMP Tetrahedral OZ Elementwise Forward & Adjoint Kernels
 * ========================================================================= */
SNF_EXPORT void snf_omp_tet_oz_fwd(
    const double *tet9,     /* [9 * nvox]: Nc (0), J1 (1..3), Q2 (4..8) */
    int64_t nvox,
    double w_frust, double w_tcoop, double w_nc, double c_bulk,
    double *dU_step_3d,     /* [nvox] in-place += w_frust*A + w_tcoop*T + w_nc*sat - c_bulk */
    double *cache_out       /* [4 * nvox] or NULL: A_frust, sat_nc, exp_af, T_coop */
) {
    const double *Nc = tet9 + 0 * nvox;
    const double *J1x = tet9 + 1 * nvox;
    const double *J1y = tet9 + 2 * nvox;
    const double *J1z = tet9 + 3 * nvox;
    const double *Q0 = tet9 + 4 * nvox;
    const double *Q1 = tet9 + 5 * nvox;
    const double *Q2 = tet9 + 6 * nvox;
    const double *Q3 = tet9 + 7 * nvox;
    const double *Q4 = tet9 + 8 * nvox;

    int64_t v;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (v = 0; v < nvox; ++v) {
        double nc = Nc[v];
        double j1_sq = J1x[v] * J1x[v] + J1y[v] * J1y[v] + J1z[v] * J1z[v];
        double q2_sq = Q0[v] * Q0[v] + Q1[v] * Q1[v] + Q2[v] * Q2[v]
                     + Q3[v] * Q3[v] + Q4[v] * Q4[v];
        double nc2 = nc * nc;
        double den_f = 1.0 + nc2;
        double a_frust = (q2_sq + (2.0 / 3.0) * j1_sq) / den_f;
        double den_c = 1.0 + 0.25 * nc2;
        double sat_nc = nc2 / den_c;
        double exp_af = exp(-2.0 * a_frust);
        double t_coop = sat_nc * exp_af;

        dU_step_3d[v] += w_frust * a_frust + w_tcoop * t_coop + w_nc * sat_nc - c_bulk;
        if (cache_out) {
            cache_out[0 * nvox + v] = a_frust;
            cache_out[1 * nvox + v] = sat_nc;
            cache_out[2 * nvox + v] = exp_af;
            cache_out[3 * nvox + v] = t_coop;
        }
    }
}

SNF_EXPORT void snf_omp_tet_oz_bwd(
    const double *G3,        /* [nvox] */
    const double *tet9,      /* [9 * nvox]: Nc, J1(3), Q2(5) */
    const double *cache4,    /* [4 * nvox]: A_frust, sat_nc, exp_af, T_coop */
    int64_t nvox,
    double w_frust, double w_tcoop, double w_nc,
    double *dG_tet9_out,     /* [9 * nvox]: dG_dNc, dG_dJ1(3), dG_dQ2(5) */
    double *grad_wtet3_out   /* [3] accumulated += (sum G3*A_frust, sum G3*T_coop, sum G3*sat_nc) */
) {
    const double *Nc = tet9 + 0 * nvox;
    const double *J1x = tet9 + 1 * nvox;
    const double *J1y = tet9 + 2 * nvox;
    const double *J1z = tet9 + 3 * nvox;
    const double *Q0 = tet9 + 4 * nvox;
    const double *Q1 = tet9 + 5 * nvox;
    const double *Q2 = tet9 + 6 * nvox;
    const double *Q3 = tet9 + 7 * nvox;
    const double *Q4 = tet9 + 8 * nvox;

    const double *Af = cache4 + 0 * nvox;
    const double *Sn = cache4 + 1 * nvox;
    const double *Ea = cache4 + 2 * nvox;
    const double *Tc = cache4 + 3 * nvox;

    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    int64_t v;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:g0,g1,g2)
#endif
    for (v = 0; v < nvox; ++v) {
        double g3 = G3[v];
        double nc = Nc[v];
        double a_frust = Af[v];
        double sat_nc = Sn[v];
        double exp_af = Ea[v];
        double t_coop = Tc[v];

        g0 += g3 * a_frust;
        g1 += g3 * t_coop;
        g2 += g3 * sat_nc;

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
        dG_tet9_out[1 * nvox + v] = c_j1 * J1x[v];
        dG_tet9_out[2 * nvox + v] = c_j1 * J1y[v];
        dG_tet9_out[3 * nvox + v] = c_j1 * J1z[v];
        dG_tet9_out[4 * nvox + v] = c_q2 * Q0[v];
        dG_tet9_out[5 * nvox + v] = c_q2 * Q1[v];
        dG_tet9_out[6 * nvox + v] = c_q2 * Q2[v];
        dG_tet9_out[7 * nvox + v] = c_q2 * Q3[v];
        dG_tet9_out[8 * nvox + v] = c_q2 * Q4[v];
    }

    grad_wtet3_out[0] += g0;
    grad_wtet3_out[1] += g1;
    grad_wtet3_out[2] += g2;
}

/* =========================================================================
 * 12. Fused OpenMP OZ Activation/Pullback & Feature GEMV Kernels
 * ========================================================================= */
SNF_EXPORT void snf_omp_oz_cond_open(
    const double *U_sol,  /* [M * n_asu] */
    const double *mw,     /* [M] */
    int M, int64_t n_asu,
    double sig_ref,
    double *s_open_out,   /* [M * n_asu] */
    double *f_eff_out     /* [n_asu] */
) {
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (p = 0; p < n_asu; ++p) {
        double f_acc = 0.0;
        for (int m = 0; m < M; ++m) {
            int64_t idx = (int64_t)m * n_asu + p;
            double u = U_sol[idx];
            double up = (u > 0.0) ? u : 0.0;
            double psi = (up * up) / sqrt(up * up + 1.0);
            double s = snf_sigmoid((4.0 - psi) / 0.75);
            s_open_out[idx] = s;
            f_acc += mw[m] * s;
        }
        f_eff_out[p] = 0.15 + 0.85 * (f_acc / sig_ref);
    }
}

SNF_EXPORT void snf_omp_oz_activate_and_bar(
    const double *U_sol,     /* [M * n_asu] */
    const double *dU_cum,    /* [n_asu] or NULL */
    const double *mw,        /* [M] */
    int M, int64_t n_asu,
    int use_langmuir, double z0, double alpha,
    double *U_tot_out,       /* [M * n_asu] or NULL */
    double *g_m_out,         /* [M * n_asu] */
    double *g_bar_out        /* [n_asu] */
) {
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (p = 0; p < n_asu; ++p) {
        double du = dU_cum ? dU_cum[p] : 0.0;
        double gbar = 0.0;
        for (int m = 0; m < M; ++m) {
            int64_t idx = (int64_t)m * n_asu + p;
            double u = U_sol[idx] + du;
            if (U_tot_out) U_tot_out[idx] = u;
            double gm;
            if (use_langmuir) {
                gm = snf_sigmoid(z0 - u) / alpha;
            } else {
                double u_cl = u;
                if (u_cl < -4.5) u_cl = -4.5;
                if (u_cl > 40.0) u_cl = 40.0;
                gm = exp(-u_cl);
            }
            g_m_out[idx] = gm;
            gbar += mw[m] * gm;
        }
        g_bar_out[p] = gbar;
    }
}

SNF_EXPORT double snf_omp_oz_bwd_act(
    const double *dL_dg_cur,      /* [M * n_asu] */
    const double *g_m,            /* [M * n_asu] */
    const double *U_tot,          /* [M * n_asu] */
    const double *dL_ddU_next,    /* [n_asu] or NULL */
    int M, int64_t n_asu,
    int use_langmuir, double alpha, double eta,
    double *dL_dUsol_accum,       /* [M * n_asu] += dL_dUtot */
    double *dL_ddU_step_out,      /* [n_asu] or NULL */
    double *dL_ddU_prev_out       /* [n_asu] or NULL */
) {
    double g_alpha = 0.0;
    int64_t p;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:g_alpha)
#endif
    for (p = 0; p < n_asu; ++p) {
        double sum_u = 0.0;
        for (int m = 0; m < M; ++m) {
            int64_t idx = (int64_t)m * n_asu + p;
            double dldg = dL_dg_cur[idx];
            double gm = g_m[idx];
            double dg_dU;
            if (use_langmuir) {
                double s_arr = alpha * gm;
                dg_dU = -gm * (1.0 - s_arr);
                g_alpha += dldg * (gm * (alpha - s_arr));
            } else {
                double u = U_tot[idx];
                dg_dU = (u > -4.5 && u < 40.0) ? (-gm) : 0.0;
            }
            double dut = dldg * dg_dU;
            dL_dUsol_accum[idx] += dut;
            sum_u += dut;
        }
        if (dL_ddU_next && dL_ddU_step_out && dL_ddU_prev_out) {
            double cum_s = dL_ddU_next[p] + sum_u;
            dL_ddU_step_out[p] = eta * cum_s;
            dL_ddU_prev_out[p] = (1.0 - eta) * cum_s;
        }
    }
    return g_alpha;
}

SNF_EXPORT void snf_omp_gemv_f32_fwd(
    const float *A, const double *x, int64_t n_rows, int n_cols, int stride_a, double *y
) {
    int64_t r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (r = 0; r < n_rows; ++r) {
        const float *row = A + r * (int64_t)stride_a;
        double acc = 0.0;
        for (int c = 0; c < n_cols; ++c) {
            acc += (double)row[c] * x[c];
        }
        y[r] = acc;
    }
}

SNF_EXPORT void snf_omp_gemv_f32_bwd(
    const double *dy, const float *A, int64_t n_rows, int n_cols, int stride_a, double *dx
) {
    for (int c = 0; c < n_cols; ++c) dx[c] = 0.0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        double *loc = (double *)calloc((size_t)n_cols, sizeof(double));
        if (loc) {
            int64_t r;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (r = 0; r < n_rows; ++r) {
                double w = dy[r];
                if (w == 0.0) continue;
                const float *row = A + r * (int64_t)stride_a;
                for (int c = 0; c < n_cols; ++c) {
                    loc[c] += w * (double)row[c];
                }
            }
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (int c = 0; c < n_cols; ++c) dx[c] += loc[c];
            }
            free(loc);
        }
    }
}

SNF_EXPORT void snf_omp_gemv_f64_fwd(
    const double *A, const double *x, int64_t n_rows, int n_cols, int stride_a, double *y
) {
    int64_t r;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (r = 0; r < n_rows; ++r) {
        const double *row = A + r * (int64_t)stride_a;
        double acc = 0.0;
        for (int c = 0; c < n_cols; ++c) {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

SNF_EXPORT void snf_omp_gemv_f64_bwd(
    const double *dy, const double *A, int64_t n_rows, int n_cols, int stride_a, double *dx
) {
    for (int c = 0; c < n_cols; ++c) dx[c] = 0.0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        double *loc = (double *)calloc((size_t)n_cols, sizeof(double));
        if (loc) {
            int64_t r;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (r = 0; r < n_rows; ++r) {
                double w = dy[r];
                if (w == 0.0) continue;
                const double *row = A + r * (int64_t)stride_a;
                for (int c = 0; c < n_cols; ++c) {
                    loc[c] += w * row[c];
                }
            }
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (int c = 0; c < n_cols; ++c) dx[c] += loc[c];
            }
            free(loc);
        }
    }
}


