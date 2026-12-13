// High-speed exact C++ port + exact discrete adjoint of the PC-90030 MovingChannel
// MAC finite-volume Boussinesq solver (solver.py + solver_banded.py + solver_moving_frame.py).
// Compiled with: clang++ -O3 -mcpu=apple-m1 -shared -fPIC -framework Accelerate fast_solver.cpp -o libfast_solver.dylib

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double RE = 500.0;
constexpr double PR = 1.0;
constexpr double J_PARAM = 0.1;
constexpr double DELTA = 0.025;
constexpr double NU = 1.0 / RE;
constexpr double KAPPA = 1.0 / (RE * PR);

// Banded LU with partial pivoting for kl=3, ku=3.
// Storage: row-major bands of width 2*kl + ku + 1 = 10:
// band(r, c) stored at ab[r * 10 + (c - r + 3)]? Wait: for partial pivoting
// during elimination of column k, rows k..k+kl are swapped, so columns reach
// up to k + kl + ku = k + 6. Storing row r's entries for columns [r - 3 .. r + 6]
//Wait: when row r is swapped with row p (p <= r + 3), row p's entries for column c
// need c up to r + 6. Actually standard column-major or row-major with width 10:
// Let's use standard banded storage: for column j, entry (i, j) with
// j - (kl+ku) <= i <= j + kl is at U[j * 10 + (i - j + 6)] -> i - j in [-6, 3].
// Even simpler & cache-friendly for triangular solve:
// Store L (subdiagonals 1..3 for each col j) and U (diag + superdiagonals 1..6 for each row i)!
struct BandedLU33 {
    int n = 0;
    std::vector<int> piv;       // length n, pivot row >= k in [k, min(n-1, k+3)]
    std::vector<double> L;      // length 3*n: L[3*k + m] = multiplier for row k+1+m (m=0,1,2)
    std::vector<double> Uinv;   // length n: 1.0 / U(i, i)
    std::vector<double> U;      // length 6*n: U[6*i + m] = U(i, i+1+m) (m=0..5)

    // Factorize real banded matrix given as dense-in-band:
    // A(r, c) for r in [0, n-1], c in [max(0, r-3), min(n-1, r+3)]
    // Passed via row-major array A_in of shape (n, 10) where col c is at A_in[r*10 + (c - r + 3)]
    // Wait: during elimination, row r can gain fill up to col r + 6!
    // So pass W of shape (n, 10) where W[r*10 + offset] holds A(r, r + offset - 3) for offset in [0..9] (c in [r-3 .. r+6]).
    void factor(int n_, std::vector<double>& W) {
        n = n_;
        piv.resize(n);
        L.assign(3 * n, 0.0);
        Uinv.resize(n);
        U.assign(6 * n, 0.0);

        // During elimination of col k:
        // Active entries in row r (r >= k) are for cols c in [k .. min(n-1, k+6)].
        // To avoid shifting offsets on row swaps, keep a small rolling window of 4 rows x 7 cols,
        // OR simply store row r's cols [k..k+6] in a clean array?
        // Actually n <= 2303, kl=3, ku=3! Standard LAPACK column-major layout ab[col*10 + (kl+ku + row - col)]
        // is 25 lines and handles pivoting cleanly without index shift!
        // Let's convert W to column-major ab[col*10 + (6 + row - col)].
        std::vector<double> ab(10 * n, 0.0);
        for (int r = 0; r < n; ++r) {
            int cmin = std::max(0, r - 3);
            int cmax = std::min(n - 1, r + 3);
            for (int c = cmin; c <= cmax; ++c) {
                ab[c * 10 + (6 + r - c)] = W[r * 10 + (c - r + 3)];
            }
        }

        for (int k = 0; k < n; ++k) {
            int rmax = std::min(n - 1, k + 3);
            int p = k;
            double best = std::abs(ab[k * 10 + 6]);
            for (int r = k + 1; r <= rmax; ++r) {
                double v = std::abs(ab[k * 10 + (6 + r - k)]);
                if (v > best) {
                    best = v;
                    p = r;
                }
            }
            piv[k] = p;
            int cmax = std::min(n - 1, k + 6);
            if (p != k) {
                for (int c = k; c <= cmax; ++c) {
                    std::swap(ab[c * 10 + (6 + k - c)], ab[c * 10 + (6 + p - c)]);
                }
            }
            double diag = ab[k * 10 + 6];
            double invd = 1.0 / diag;
            Uinv[k] = invd;
            for (int m = 0; m < 6; ++m) {
                int c = k + 1 + m;
                U[6 * k + m] = (c < n) ? ab[c * 10 + (6 + k - c)] : 0.0;
            }
            for (int r = k + 1; r <= rmax; ++r) {
                double mult = ab[k * 10 + (6 + r - k)] * invd;
                L[3 * k + (r - k - 1)] = mult;
                for (int c = k + 1; c <= cmax; ++c) {
                    ab[c * 10 + (6 + r - c)] -= mult * ab[c * 10 + (6 + k - c)];
                }
            }
        }
    }

    inline void solve_1rhs(double* __restrict x) const {
        const int* __restrict p = piv.data();
        const double* __restrict l = L.data();
        const double* __restrict uinv = Uinv.data();
        const double* __restrict u = U.data();
        // Forward substitution with pivoting
        for (int k = 0; k < n; ++k) {
            int pk = p[k];
            if (pk != k) {
                double tmp = x[k];
                x[k] = x[pk];
                x[pk] = tmp;
            }
            double xk = x[k];
            if (k + 3 < n) {
                x[k + 1] -= l[3 * k + 0] * xk;
                x[k + 2] -= l[3 * k + 1] * xk;
                x[k + 3] -= l[3 * k + 2] * xk;
            } else {
                for (int m = 0; m < n - 1 - k; ++m) {
                    x[k + 1 + m] -= l[3 * k + m] * xk;
                }
            }
        }
        // Back substitution
        for (int k = n - 1; k >= 0; --k) {
            double s = x[k];
            const double* uk = u + 6 * k;
            if (k + 6 < n) {
                s -= uk[0] * x[k + 1] + uk[1] * x[k + 2] + uk[2] * x[k + 3] +
                     uk[3] * x[k + 4] + uk[4] * x[k + 5] + uk[5] * x[k + 6];
            } else {
                for (int m = 0; m < n - 1 - k; ++m) {
                    s -= uk[m] * x[k + 1 + m];
                }
            }
            x[k] = s * uinv[k];
        }
    }

    // Interleaved complex SIMD solve for a single mode (x[2*k] = re, x[2*k+1] = im)
    inline void solve_2rhs_interleaved(double* __restrict x) const {
        const int* __restrict p = piv.data();
        const double* __restrict l = L.data();
        const double* __restrict uinv = Uinv.data();
        const double* __restrict u = U.data();
        float64x2_t* __restrict xv = reinterpret_cast<float64x2_t*>(x);
        const int n3 = n - 3;
        for (int k = 0; k < n3; ++k) {
            int pk = p[k];
            float64x2_t xk = xv[pk];
            xv[pk] = xv[k];
            xv[k] = xk;
            const double* lk = l + 3 * k;
            xv[k + 1] = vfmsq_n_f64(xv[k + 1], xk, lk[0]);
            xv[k + 2] = vfmsq_n_f64(xv[k + 2], xk, lk[1]);
            xv[k + 3] = vfmsq_n_f64(xv[k + 3], xk, lk[2]);
        }
        for (int k = std::max(0, n3); k < n; ++k) {
            int pk = p[k];
            float64x2_t xk = xv[pk];
            xv[pk] = xv[k];
            xv[k] = xk;
            for (int m = 0; m < n - 1 - k; ++m) {
                xv[k + 1 + m] = vfmsq_n_f64(xv[k + 1 + m], xk, l[3 * k + m]);
            }
        }
        for (int k = n - 1; k >= std::max(0, n - 6); --k) {
            float64x2_t s = xv[k];
            const double* uk = u + 6 * k;
            for (int m = 0; m < n - 1 - k; ++m) {
                s = vfmsq_n_f64(s, xv[k + 1 + m], uk[m]);
            }
            xv[k] = vmulq_n_f64(s, uinv[k]);
        }
        for (int k = n - 7; k >= 0; --k) {
            const double* uk = u + 6 * k;
            float64x2_t s0 = xv[k];
            float64x2_t s1 = vmulq_n_f64(xv[k + 1], uk[0]);
            float64x2_t s2 = vmulq_n_f64(xv[k + 2], uk[1]);
            s1 = vfmaq_n_f64(s1, xv[k + 3], uk[2]);
            s2 = vfmaq_n_f64(s2, xv[k + 4], uk[3]);
            s1 = vfmaq_n_f64(s1, xv[k + 5], uk[4]);
            s2 = vfmaq_n_f64(s2, xv[k + 6], uk[5]);
            s0 = vsubq_f64(s0, vaddq_f64(s1, s2));
            xv[k] = vmulq_n_f64(s0, uinv[k]);
        }
    }

    // Solve two independent modes simultaneously to saturate Apple M1 FP64 pipelines!
    static inline void solve_pair_interleaved(const BandedLU33& A, double* __restrict xa,
                                              const BandedLU33& B, double* __restrict xb) {
        const int n = A.n;
        const int* __restrict pa = A.piv.data();
        const int* __restrict pb = B.piv.data();
        const double* __restrict la = A.L.data();
        const double* __restrict lb = B.L.data();
        const double* __restrict uinva = A.Uinv.data();
        const double* __restrict uinvb = B.Uinv.data();
        const double* __restrict ua = A.U.data();
        const double* __restrict ub = B.U.data();
        float64x2_t* __restrict xva = reinterpret_cast<float64x2_t*>(xa);
        float64x2_t* __restrict xvb = reinterpret_cast<float64x2_t*>(xb);
        const int n3 = n - 3;
        for (int k = 0; k < n3; ++k) {
            int pka = pa[k], pkb = pb[k];
            float64x2_t xka = xva[pka]; xva[pka] = xva[k]; xva[k] = xka;
            float64x2_t xkb = xvb[pkb]; xvb[pkb] = xvb[k]; xvb[k] = xkb;
            const double* lka = la + 3 * k;
            const double* lkb = lb + 3 * k;
            xva[k + 1] = vfmsq_n_f64(xva[k + 1], xka, lka[0]);
            xvb[k + 1] = vfmsq_n_f64(xvb[k + 1], xkb, lkb[0]);
            xva[k + 2] = vfmsq_n_f64(xva[k + 2], xka, lka[1]);
            xvb[k + 2] = vfmsq_n_f64(xvb[k + 2], xkb, lkb[1]);
            xva[k + 3] = vfmsq_n_f64(xva[k + 3], xka, lka[2]);
            xvb[k + 3] = vfmsq_n_f64(xvb[k + 3], xkb, lkb[2]);
        }
        for (int k = std::max(0, n3); k < n; ++k) {
            int pka = pa[k], pkb = pb[k];
            float64x2_t xka = xva[pka]; xva[pka] = xva[k]; xva[k] = xka;
            float64x2_t xkb = xvb[pkb]; xvb[pkb] = xvb[k]; xvb[k] = xkb;
            for (int m = 0; m < n - 1 - k; ++m) {
                xva[k + 1 + m] = vfmsq_n_f64(xva[k + 1 + m], xka, la[3 * k + m]);
                xvb[k + 1 + m] = vfmsq_n_f64(xvb[k + 1 + m], xkb, lb[3 * k + m]);
            }
        }
        for (int k = n - 1; k >= std::max(0, n - 6); --k) {
            float64x2_t sa = xva[k], sb = xvb[k];
            const double* uka = ua + 6 * k;
            const double* ukb = ub + 6 * k;
            for (int m = 0; m < n - 1 - k; ++m) {
                sa = vfmsq_n_f64(sa, xva[k + 1 + m], uka[m]);
                sb = vfmsq_n_f64(sb, xvb[k + 1 + m], ukb[m]);
            }
            xva[k] = vmulq_n_f64(sa, uinva[k]);
            xvb[k] = vmulq_n_f64(sb, uinvb[k]);
        }
        for (int k = n - 7; k >= 0; --k) {
            const double* uka = ua + 6 * k;
            const double* ukb = ub + 6 * k;
            float64x2_t sa1 = vmulq_n_f64(xva[k + 1], uka[0]);
            float64x2_t sb1 = vmulq_n_f64(xvb[k + 1], ukb[0]);
            float64x2_t sa2 = vmulq_n_f64(xva[k + 2], uka[1]);
            float64x2_t sb2 = vmulq_n_f64(xvb[k + 2], ukb[1]);
            sa1 = vfmaq_n_f64(sa1, xva[k + 3], uka[2]);
            sb1 = vfmaq_n_f64(sb1, xvb[k + 3], ukb[2]);
            sa2 = vfmaq_n_f64(sa2, xva[k + 4], uka[3]);
            sb2 = vfmaq_n_f64(sb2, xvb[k + 4], ukb[3]);
            sa1 = vfmaq_n_f64(sa1, xva[k + 5], uka[4]);
            sb1 = vfmaq_n_f64(sb1, xvb[k + 5], ukb[4]);
            sa2 = vfmaq_n_f64(sa2, xva[k + 6], uka[5]);
            sb2 = vfmaq_n_f64(sb2, xvb[k + 6], ukb[5]);
            xva[k] = vmulq_n_f64(vsubq_f64(xva[k], vaddq_f64(sa1, sa2)), uinva[k]);
            xvb[k] = vmulq_n_f64(vsubq_f64(xvb[k], vaddq_f64(sb1, sb2)), uinvb[k]);
        }
    }

    inline void solve_2rhs(double* __restrict xr, double* __restrict xi) const {
        const int* __restrict p = piv.data();
        const double* __restrict l = L.data();
        const double* __restrict uinv = Uinv.data();
        const double* __restrict u = U.data();
        for (int k = 0; k < n; ++k) {
            int pk = p[k];
            if (pk != k) {
                double tr = xr[k]; xr[k] = xr[pk]; xr[pk] = tr;
                double ti = xi[k]; xi[k] = xi[pk]; xi[pk] = ti;
            }
            double xrk = xr[k], xik = xi[k];
            if (k + 3 < n) {
                double l0 = l[3 * k + 0], l1 = l[3 * k + 1], l2 = l[3 * k + 2];
                xr[k + 1] -= l0 * xrk; xi[k + 1] -= l0 * xik;
                xr[k + 2] -= l1 * xrk; xi[k + 2] -= l1 * xik;
                xr[k + 3] -= l2 * xrk; xi[k + 3] -= l2 * xik;
            } else {
                for (int m = 0; m < n - 1 - k; ++m) {
                    double lm = l[3 * k + m];
                    xr[k + 1 + m] -= lm * xrk;
                    xi[k + 1 + m] -= lm * xik;
                }
            }
        }
        for (int k = n - 1; k >= 0; --k) {
            double sr = xr[k], si = xi[k];
            const double* uk = u + 6 * k;
            if (k + 6 < n) {
                double u0 = uk[0], u1 = uk[1], u2 = uk[2], u3 = uk[3], u4 = uk[4], u5 = uk[5];
                sr -= u0 * xr[k + 1] + u1 * xr[k + 2] + u2 * xr[k + 3] +
                      u3 * xr[k + 4] + u4 * xr[k + 5] + u5 * xr[k + 6];
                si -= u0 * xi[k + 1] + u1 * xi[k + 2] + u2 * xi[k + 3] +
                      u3 * xi[k + 4] + u4 * xi[k + 5] + u5 * xi[k + 6];
            } else {
                for (int m = 0; m < n - 1 - k; ++m) {
                    double um = uk[m];
                    sr -= um * xr[k + 1 + m];
                    si -= um * xi[k + 1 + m];
                }
            }
            double invd = uinv[k];
            xr[k] = sr * invd;
            xi[k] = si * invd;
        }
    }
};

// Pre-factored SPD tridiagonal solver (Thomas algorithm)
struct TriSolver {
    int n = 0;
    std::vector<double> inv_d;  // 1 / d'_i
    std::vector<double> c_prime; // u_i / d'_i
    std::vector<double> l_sub;   // l_i (subdiagonal)

    void init(int n_, const std::vector<double>& diag, double off) {
        n = n_;
        inv_d.resize(n);
        c_prime.resize(n);
        l_sub.assign(n, off);
        double d = diag[0];
        inv_d[0] = 1.0 / d;
        c_prime[0] = off * inv_d[0];
        for (int i = 1; i < n; ++i) {
            d = diag[i] - off * c_prime[i - 1];
            inv_d[i] = 1.0 / d;
            c_prime[i] = off * inv_d[i];
        }
    }

    inline void solve_1rhs(double* __restrict x) const {
        const double* __restrict id = inv_d.data();
        const double* __restrict cp = c_prime.data();
        const double off = l_sub[0];
        x[0] *= id[0];
        for (int i = 1; i < n; ++i) {
            x[i] = (x[i] - off * x[i - 1]) * id[i];
        }
        for (int i = n - 2; i >= 0; --i) {
            x[i] -= cp[i] * x[i + 1];
        }
    }

    inline void solve_2rhs(double* __restrict xr, double* __restrict xi) const {
        const double* __restrict id = inv_d.data();
        const double* __restrict cp = c_prime.data();
        const double off = l_sub[0];
        xr[0] *= id[0];
        xi[0] *= id[0];
        for (int i = 1; i < n; ++i) {
            double idi = id[i];
            xr[i] = (xr[i] - off * xr[i - 1]) * idi;
            xi[i] = (xi[i] - off * xi[i - 1]) * idi;
        }
        for (int i = n - 2; i >= 0; --i) {
            double cpi = cp[i];
            xr[i] -= cpi * xr[i + 1];
            xi[i] -= cpi * xi[i + 1];
        }
    }
};

struct ImplicitOp {
    TriSolver u0;
    std::vector<BandedLU33> stokes; // indices 1..nx/2 (size nx/2+1, [0] unused)
    std::vector<TriSolver> b_tri;   // indices 0..nx/2
};

double b_initial_scalar(double y) {
    auto integral = [](double v) {
        double d = DELTA;
        return d * std::sqrt(PI) / 2.0 * (1.0 - d * d / 2.0) * std::erf(v / d)
             + d * d * v / 2.0 * std::exp(-(v / d) * (v / d));
    };
    static const double norm = integral(1.0);
    return (J_PARAM / 2.0) * integral(y) / norm;
}

double laminar_bpe_scalar(double t) {
    double d = DELTA;
    double norm = d * std::sqrt(PI) / 2.0 * (1.0 - d * d / 2.0) * std::erf(1.0 / d)
                + d * d / 2.0 * std::exp(-1.0 / (d * d));
    double sum = 0.0;
    for (int m = 1; m < 2048; m += 2) {
        double a = m * PI / 2.0;
        double gcos = std::sqrt(PI) * d * std::exp(-(a * d) * (a * d) / 4.0)
                    * (1.0 - d * d / 2.0 + a * a * d * d * d * d / 4.0);
        double sign = ((m / 2) % 2 == 0) ? 1.0 : -1.0; // sin(m*pi/2)
        double coeff = -(J_PARAM / 2.0) / norm * sign * gcos / a;
        sum += coeff * std::exp(-a * a * t / (RE * PR)) / (a * a);
    }
    return sum;
}

// 12-point Gauss-Legendre nodes and weights on [-1, 1]
constexpr double GL12_X[12] = {
    -0.98156063424671925069, -0.90411725637047485668, -0.76990267419430468704,
    -0.58731795428661744730, -0.36783149899818019375, -0.12523340851146891547,
     0.12523340851146891547,  0.36783149899818019375,  0.58731795428661744730,
     0.76990267419430468704,  0.90411725637047485668,  0.98156063424671925069
};
constexpr double GL12_W[12] = {
    0.04717533638651182719, 0.10693932599531843096, 0.16007832854334622633,
    0.20316742672306592175, 0.23349253653835480876, 0.24914704581340278500,
    0.24914704581340278500, 0.23349253653835480876, 0.20316742672306592175,
    0.16007832854334622633, 0.10693932599531843096, 0.04717533638651182719
};

struct State {
    std::vector<double> u; // nz * nx
    std::vector<double> w; // (nz + 1) * nx
    std::vector<double> b; // nz * nx

    void resize(int nz, int nx) {
        u.assign(nz * nx, 0.0);
        w.assign((nz + 1) * nx, 0.0);
        b.assign(nz * nx, 0.0);
    }
    void zero() {
        std::fill(u.begin(), u.end(), 0.0);
        std::fill(w.begin(), w.end(), 0.0);
        std::fill(b.begin(), b.end(), 0.0);
    }
};

class FastChannel {
public:
    int nx, nz, half_nx;
    double dx, dz, inv_dx, inv_dz, inv_2dx, inv_dx2, inv_dz2;
    double frame_speed;
    double dt;
    std::vector<double> z, zf, xf, bbar;
    std::vector<double> lx, gx_mag, phase_c, phase_s;
    // Basis precomputation for initial condition & adjoint projection
    std::vector<double> basis_z; // (nz+1) * 13
    std::vector<double> cos_nx;  // 8 * nx
    std::vector<double> sin_nx;  // 8 * nx

    vDSP_DFT_SetupD dft_fwd = nullptr;
    vDSP_DFT_SetupD dft_bwd = nullptr;
    double fft_scale = 1.0;

    ImplicitOp op1; // a = 1.0
    ImplicitOp op2; // a = 1.5

    // Scratch buffers for solve (zero allocations in time loop)
    std::vector<double> tmp_in_r, tmp_in_i, tmp_out_r, tmp_out_i;
    // Transposed Fourier arrays: shape (half_nx+1, nz) so each mode k is contiguous in z!
    std::vector<double> uh_r, uh_i; // (half_nx+1) * nz
    std::vector<double> wh_r, wh_i; // (half_nx+1) * (nz-1)
    std::vector<double> bh_r, bh_i; // (half_nx+1) * nz
    std::vector<double> stokes_r, stokes_i; // 3*nz - 1
    std::vector<double> stokes_a, stokes_b; // 2*(3*nz - 1) interleaved complex buffers

    // Scratch buffers for advection / adjoint
    std::vector<double> uc, wc, cross, bx_flux, bz_flux;
    std::vector<double> b_uc, b_wc, b_cross, b_bx, b_bz;

    FastChannel(int nx_, int nz_, double dt_, double frame_speed_)
        : nx(nx_), nz(nz_), half_nx(nx_ / 2), frame_speed(frame_speed_), dt(dt_) {
        dx = 4.0 * PI / nx;
        dz = 2.0 / nz;
        inv_dx = 1.0 / dx;
        inv_dz = 1.0 / dz;
        inv_2dx = 0.5 / dx;
        inv_dx2 = inv_dx * inv_dx;
        inv_dz2 = inv_dz * inv_dz;

        z.resize(nz);
        for (int j = 0; j < nz; ++j) z[j] = -1.0 + (j + 0.5) * dz;
        zf.resize(nz + 1);
        for (int j = 0; j <= nz; ++j) zf[j] = -1.0 + j * dz;
        xf.resize(nx);
        for (int i = 0; i < nx; ++i) xf[i] = i * dx;

        bbar.resize(nz);
        for (int j = 0; j < nz; ++j) {
            double s = 0.0;
            for (int q = 0; q < 12; ++q) {
                s += GL12_W[q] * b_initial_scalar(z[j] + 0.5 * dz * GL12_X[q]);
            }
            bbar[j] = 0.5 * s;
        }

        // Precompute Legendre basis (1-z^2)^2 P_m(z) at zf
        basis_z.resize((nz + 1) * 13);
        for (int j = 0; j <= nz; ++j) {
            double zv = zf[j];
            double wenv = (1.0 - zv * zv);
            wenv = wenv * wenv;
            double P[13];
            P[0] = 1.0;
            P[1] = zv;
            for (int m = 1; m < 12; ++m) {
                P[m + 1] = ((2 * m + 1) * zv * P[m] - m * P[m - 1]) / (m + 1);
            }
            for (int m = 0; m < 13; ++m) {
                basis_z[j * 13 + m] = wenv * P[m];
            }
        }
        cos_nx.resize(8 * nx);
        sin_nx.resize(8 * nx);
        for (int n = 1; n <= 8; ++n) {
            for (int i = 0; i < nx; ++i) {
                double ang = 0.5 * n * xf[i];
                cos_nx[(n - 1) * nx + i] = std::cos(ang);
                sin_nx[(n - 1) * nx + i] = std::sin(ang);
            }
        }

        lx.resize(half_nx + 1);
        gx_mag.resize(half_nx + 1);
        phase_c.resize(half_nx + 1);
        phase_s.resize(half_nx + 1);
        for (int k = 0; k <= half_nx; ++k) {
            double phi = PI * k / nx;
            double sp = std::sin(phi);
            double cp = std::cos(phi);
            lx[k] = -4.0 * sp * sp * inv_dx2;
            gx_mag[k] = 2.0 * sp * inv_dx;
            // gx = (1 - exp(-2i*phi))/dx = 2*sin(phi)/dx * (sin(phi) + i*cos(phi))
            phase_c[k] = sp;
            phase_s[k] = cp;
        }

        dft_fwd = vDSP_DFT_zrop_CreateSetupD(nullptr, nx, vDSP_DFT_FORWARD);
        dft_bwd = vDSP_DFT_zrop_CreateSetupD(nullptr, nx, vDSP_DFT_INVERSE);
        // Empirically: vDSP_DFT_zrop forward scales by 2, inverse scales by nx -> roundtrip is 2*nx
        fft_scale = 1.0 / (2.0 * nx);

        build_op(1.0, op1);
        build_op(1.5, op2);

        tmp_in_r.resize(half_nx);
        tmp_in_i.resize(half_nx);
        tmp_out_r.resize(half_nx);
        tmp_out_i.resize(half_nx);

        uh_r.resize((half_nx + 1) * nz);
        uh_i.resize((half_nx + 1) * nz);
        wh_r.resize((half_nx + 1) * (nz - 1));
        wh_i.resize((half_nx + 1) * (nz - 1));
        bh_r.resize((half_nx + 1) * nz);
        bh_i.resize((half_nx + 1) * nz);
        stokes_r.resize(3 * nz - 1);
        stokes_i.resize(3 * nz - 1);
        stokes_a.resize(2 * (3 * nz - 1));
        stokes_b.resize(2 * (3 * nz - 1));

        uc.resize(nz * nx);
        wc.resize(nz * nx);
        cross.assign((nz + 1) * nx, 0.0);
        bx_flux.resize(nz * nx);
        bz_flux.assign((nz + 1) * nx, 0.0);

        b_uc.resize(nz * nx);
        b_wc.resize(nz * nx);
        b_cross.assign((nz + 1) * nx, 0.0);
        b_bx.resize(nz * nx);
        b_bz.assign((nz + 1) * nx, 0.0);
    }

    ~FastChannel() {
        if (dft_fwd) vDSP_DFT_DestroySetupD(dft_fwd);
        if (dft_bwd) vDSP_DFT_DestroySetupD(dft_bwd);
    }

    void build_op(double a, ImplicitOp& op) {
        // u mode k=0
        {
            std::vector<double> diag(nz, a + 2.0 * dt * NU * inv_dz2);
            diag[0] = a + 3.0 * dt * NU * inv_dz2;
            diag[nz - 1] = a + 3.0 * dt * NU * inv_dz2;
            op.u0.init(nz, diag, -dt * NU * inv_dz2);
        }
        // b modes k=0..half_nx
        op.b_tri.resize(half_nx + 1);
        for (int k = 0; k <= half_nx; ++k) {
            double shift = a - dt * KAPPA * lx[k];
            std::vector<double> diag(nz, shift + 2.0 * dt * KAPPA * inv_dz2);
            diag[0] = shift + 1.0 * dt * KAPPA * inv_dz2;
            diag[nz - 1] = shift + 1.0 * dt * KAPPA * inv_dz2;
            op.b_tri[k].init(nz, diag, -dt * KAPPA * inv_dz2);
        }
        // Stokes modes k=1..half_nx
        op.stokes.resize(half_nx + 1);
        int N = 3 * nz - 1;
        std::vector<double> W(10 * N, 0.0);
        auto add_entry = [&](int r, int c, double v) {
            W[r * 10 + (c - r + 3)] += v;
        };
        for (int k = 1; k <= half_nx; ++k) {
            std::fill(W.begin(), W.end(), 0.0);
            double shift = a - dt * NU * lx[k];
            double off = -dt * NU * inv_dz2;
            double gm = gx_mag[k];
            // u rows: 3*j for j=0..nz-1
            for (int j = 0; j < nz; ++j) {
                int ru = 3 * j;
                double du = shift + ((j == 0 || j == nz - 1) ? 3.0 : 2.0) * dt * NU * inv_dz2;
                add_entry(ru, ru, du);
                if (j > 0) add_entry(ru, 3 * (j - 1), off);
                if (j + 1 < nz) add_entry(ru, 3 * (j + 1), off);
                add_entry(ru, 3 * j + 1, gm); // +|gx| * p_j
            }
            // w rows: 3*j + 2 for j=0..nz-2 (represents w[j+1])
            for (int j = 0; j < nz - 1; ++j) {
                int rw = 3 * j + 2;
                double dw = shift + 2.0 * dt * NU * inv_dz2;
                add_entry(rw, rw, dw);
                if (j > 0) add_entry(rw, 3 * (j - 1) + 2, off);
                if (j + 1 < nz - 1) add_entry(rw, 3 * (j + 1) + 2, off);
                // Gz * p: (p_{j+1} - p_j) / dz
                add_entry(rw, 3 * j + 1, -inv_dz);
                add_entry(rw, 3 * (j + 1) + 1, inv_dz);
            }
            // continuity (p) rows: 3*j + 1 for j=0..nz-1
            for (int j = 0; j < nz; ++j) {
                int rp = 3 * j + 1;
                // -|gx| * u_tilde_j - Gz^T * w = 0
                // Note: Gz[j, j] = -1/dz -> -Gz^T[j, j] = +1/dz (w[j+1] at col 3*j+2)
                // Gz[j-1, j] = +1/dz -> -Gz^T[j, j-1] = -1/dz (w[j] at col 3*(j-1)+2)
                add_entry(rp, 3 * j, -gm);
                if (j < nz - 1) add_entry(rp, 3 * j + 2, inv_dz);
                if (j > 0) add_entry(rp, 3 * (j - 1) + 2, -inv_dz);
            }
            op.stokes[k].factor(N, W);
        }
    }

    void init_state(const double* A, const double* B, State& q) const {
        q.resize(nz, nx);
        // Compute psi on (nz+1, nx)
        // First coeff_z(n, j) = sum_m A[n,m] * basis_z[j,m]
        std::vector<double> psi((nz + 1) * nx, 0.0);
        double az[8], bz[8];
        for (int j = 0; j <= nz; ++j) {
            const double* bzj = basis_z.data() + j * 13;
            for (int n = 0; n < 8; ++n) {
                double sa = 0.0, sb = 0.0;
                const double* An = A + n * 13;
                const double* Bn = B + n * 13;
                for (int m = 0; m < 13; ++m) {
                    sa += An[m] * bzj[m];
                    sb += Bn[m] * bzj[m];
                }
                az[n] = sa;
                bz[n] = sb;
            }
            double* psij = psi.data() + j * nx;
            for (int n = 0; n < 8; ++n) {
                const double* cn = cos_nx.data() + n * nx;
                const double* sn = sin_nx.data() + n * nx;
                double an = az[n], bn = bz[n];
                for (int i = 0; i < nx; ++i) {
                    psij[i] += an * cn[i] + bn * sn[i];
                }
            }
        }
        // u = 1 - z^2 + diff(psi, z)/dz
        for (int j = 0; j < nz; ++j) {
            double Uj = 1.0 - z[j] * z[j];
            const double* p0 = psi.data() + j * nx;
            const double* p1 = psi.data() + (j + 1) * nx;
            double* uj = q.u.data() + j * nx;
            double* bj = q.b.data() + j * nx;
            double bb = bbar[j];
            for (int i = 0; i < nx; ++i) {
                uj[i] = Uj + (p1[i] - p0[i]) * inv_dz;
                bj[i] = bb;
            }
        }
        // w = -(roll(psi, -1) - psi)/dx
        for (int j = 0; j <= nz; ++j) {
            const double* pj = psi.data() + j * nx;
            double* wj = q.w.data() + j * nx;
            for (int i = 0; i < nx - 1; ++i) {
                wj[i] = -(pj[i + 1] - pj[i]) * inv_dx;
            }
            wj[nx - 1] = -(pj[0] - pj[nx - 1]) * inv_dx;
        }
    }

    // Adjoint of init_state: given bar_u, bar_w, compute bar_A (104), bar_B (104)
    void init_state_adjoint(const State& bar_q, double* bar_A, double* bar_B) const {
        std::vector<double> bar_psi((nz + 1) * nx, 0.0);
        // From u[j, i] = Uj + (psi[j+1, i] - psi[j, i]) * inv_dz
        for (int j = 0; j < nz; ++j) {
            const double* buj = bar_q.u.data() + j * nx;
            double* bp0 = bar_psi.data() + j * nx;
            double* bp1 = bar_psi.data() + (j + 1) * nx;
            for (int i = 0; i < nx; ++i) {
                double v = buj[i] * inv_dz;
                bp0[i] -= v;
                bp1[i] += v;
            }
        }
        // From w[j, i] = -(psi[j, ip] - psi[j, i]) * inv_dx
        for (int j = 0; j <= nz; ++j) {
            const double* bwj = bar_q.w.data() + j * nx;
            double* bpj = bar_psi.data() + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                double v = bwj[i] * inv_dx;
                bpj[i] += v;
                bpj[ip] -= v;
            }
        }
        std::memset(bar_A, 0, 104 * sizeof(double));
        std::memset(bar_B, 0, 104 * sizeof(double));
        for (int j = 0; j <= nz; ++j) {
            const double* bpj = bar_psi.data() + j * nx;
            const double* bzj = basis_z.data() + j * 13;
            for (int n = 0; n < 8; ++n) {
                const double* cn = cos_nx.data() + n * nx;
                const double* sn = sin_nx.data() + n * nx;
                double sa = 0.0, sb = 0.0;
                for (int i = 0; i < nx; ++i) {
                    sa += bpj[i] * cn[i];
                    sb += bpj[i] * sn[i];
                }
                double* bAn = bar_A + n * 13;
                double* bBn = bar_B + n * 13;
                for (int m = 0; m < 13; ++m) {
                    bAn[m] += sa * bzj[m];
                    bBn[m] += sb * bzj[m];
                }
            }
        }
    }

    // Forward RFFT of nrows rows of length nx -> transposed (half_nx+1, nrows)
    inline void rfft_rows(const double* src, int nrows, double* hr, double* hi) {
        double* inr = tmp_in_r.data();
        double* ini = tmp_in_i.data();
        double* outr = tmp_out_r.data();
        double* outi = tmp_out_i.data();
        for (int j = 0; j < nrows; ++j) {
            const double* row = src + j * nx;
            for (int m = 0; m < half_nx; ++m) {
                inr[m] = row[2 * m];
                ini[m] = row[2 * m + 1];
            }
            vDSP_DFT_ExecuteD(dft_fwd, inr, ini, outr, outi);
            hr[0 * nrows + j] = outr[0];
            hi[0 * nrows + j] = 0.0;
            hr[half_nx * nrows + j] = outi[0];
            hi[half_nx * nrows + j] = 0.0;
            for (int k = 1; k < half_nx; ++k) {
                hr[k * nrows + j] = outr[k];
                hi[k * nrows + j] = outi[k];
            }
        }
    }

    // Inverse RFFT of transposed (half_nx+1, nrows) -> nrows rows of length nx
    inline void irfft_rows(const double* hr, const double* hi, int nrows, double* dst) {
        double* inr = tmp_in_r.data();
        double* ini = tmp_in_i.data();
        double* outr = tmp_out_r.data();
        double* outi = tmp_out_i.data();
        double sc = fft_scale;
        for (int j = 0; j < nrows; ++j) {
            inr[0] = hr[0 * nrows + j];
            ini[0] = hr[half_nx * nrows + j];
            for (int k = 1; k < half_nx; ++k) {
                inr[k] = hr[k * nrows + j];
                ini[k] = hi[k * nrows + j];
            }
            vDSP_DFT_ExecuteD(dft_bwd, inr, ini, outr, outi);
            double* row = dst + j * nx;
            for (int m = 0; m < half_nx; ++m) {
                row[2 * m] = outr[m] * sc;
                row[2 * m + 1] = outi[m] * sc;
            }
        }
    }

    void solve_implicit(const State& rhs, State& out, const ImplicitOp& op) {
        rfft_rows(rhs.u.data(), nz, uh_r.data(), uh_i.data());
        rfft_rows(rhs.w.data() + nx, nz - 1, wh_r.data(), wh_i.data());
        rfft_rows(rhs.b.data(), nz, bh_r.data(), bh_i.data());

        // Mode k=0
        op.u0.solve_1rhs(uh_r.data());
        std::memset(wh_r.data(), 0, (nz - 1) * sizeof(double));
        std::memset(wh_i.data(), 0, (nz - 1) * sizeof(double));
        op.b_tri[0].solve_1rhs(bh_r.data());

        // Modes k=1..half_nx-1 (complex -> SIMD interleaved, paired for ILP)
        double* sr = stokes_r.data();
        double* sa = stokes_a.data();
        double* sb = stokes_b.data();
        const int nw = nz - 1;
        auto pack_mode = [&](int k, double* dst) {
            double pc = phase_c[k], ps = phase_s[k];
            const double* ukr = uh_r.data() + k * nz;
            const double* uki = uh_i.data() + k * nz;
            const double* wkr = wh_r.data() + k * nw;
            const double* wki = wh_i.data() + k * nw;
            for (int j = 0; j < nz; ++j) {
                double ur = ukr[j], ui = uki[j];
                dst[6 * j + 0] = pc * ur + ps * ui;
                dst[6 * j + 1] = pc * ui - ps * ur;
                dst[6 * j + 2] = 0.0;
                dst[6 * j + 3] = 0.0;
            }
            for (int j = 0; j < nw; ++j) {
                dst[6 * j + 4] = wkr[j];
                dst[6 * j + 5] = wki[j];
            }
        };
        auto unpack_mode = [&](int k, const double* src) {
            double pc = phase_c[k], ps = phase_s[k];
            double* ukr = uh_r.data() + k * nz;
            double* uki = uh_i.data() + k * nz;
            double* wkr = wh_r.data() + k * nw;
            double* wki = wh_i.data() + k * nw;
            for (int j = 0; j < nz; ++j) {
                double tr = src[6 * j + 0], ti = src[6 * j + 1];
                ukr[j] = pc * tr - ps * ti;
                uki[j] = ps * tr + pc * ti;
            }
            for (int j = 0; j < nw; ++j) {
                wkr[j] = src[6 * j + 4];
                wki[j] = src[6 * j + 5];
            }
        };
        int k = 1;
        for (; k + 1 < half_nx; k += 2) {
            pack_mode(k, sa);
            pack_mode(k + 1, sb);
            BandedLU33::solve_pair_interleaved(op.stokes[k], sa, op.stokes[k + 1], sb);
            unpack_mode(k, sa);
            unpack_mode(k + 1, sb);
            op.b_tri[k].solve_2rhs(bh_r.data() + k * nz, bh_i.data() + k * nz);
            op.b_tri[k + 1].solve_2rhs(bh_r.data() + (k + 1) * nz, bh_i.data() + (k + 1) * nz);
        }
        for (; k < half_nx; ++k) {
            pack_mode(k, sa);
            op.stokes[k].solve_2rhs_interleaved(sa);
            unpack_mode(k, sa);
            op.b_tri[k].solve_2rhs(bh_r.data() + k * nz, bh_i.data() + k * nz);
        }

        // Mode k=half_nx (Nyquist, purely real, phase=1)
        {
            int k = half_nx;
            double* ukr = uh_r.data() + k * nz;
            double* wkr = wh_r.data() + k * nw;
            for (int j = 0; j < nz; ++j) {
                sr[3 * j] = ukr[j];
                sr[3 * j + 1] = 0.0;
            }
            for (int j = 0; j < nw; ++j) {
                sr[3 * j + 2] = wkr[j];
            }
            op.stokes[k].solve_1rhs(sr);
            for (int j = 0; j < nz; ++j) ukr[j] = sr[3 * j];
            for (int j = 0; j < nw; ++j) wkr[j] = sr[3 * j + 2];
            op.b_tri[k].solve_1rhs(bh_r.data() + k * nz);
        }

        irfft_rows(uh_r.data(), uh_i.data(), nz, out.u.data());
        std::memset(out.w.data(), 0, nx * sizeof(double));
        std::memset(out.w.data() + nz * nx, 0, nx * sizeof(double));
        irfft_rows(wh_r.data(), wh_i.data(), nz - 1, out.w.data() + nx);
        irfft_rows(bh_r.data(), bh_i.data(), nz, out.b.data());
    }

    void explicit_rhs(const State& q, State& e) {
        const double* __restrict u = q.u.data();
        const double* __restrict w = q.w.data();
        const double* __restrict b = q.b.data();
        double* __restrict ucp = uc.data();
        double* __restrict wcp = wc.data();
        double* __restrict crp = cross.data();
        double* __restrict bxp = bx_flux.data();
        double* __restrict bzp = bz_flux.data();

        // Cell-center uc, wc, bx_flux
        for (int j = 0; j < nz; ++j) {
            const double* uj = u + j * nx;
            const double* wj0 = w + j * nx;
            const double* wj1 = w + (j + 1) * nx;
            const double* bj = b + j * nx;
            double* ucj = ucp + j * nx;
            double* wcj = wcp + j * nx;
            double* bxj = bxp + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                ucj[i] = 0.5 * (uj[i] + uj[ip]);
                wcj[i] = 0.5 * (wj0[i] + wj1[i]);
                bxj[i] = uj[i] * 0.5 * (bj[i] + bj[im]);
            }
        }
        // Face cross, bz_flux for j=1..nz-1 (j=0 and j=nz stay 0)
        for (int j = 1; j < nz; ++j) {
            const double* u0 = u + (j - 1) * nx;
            const double* u1 = u + j * nx;
            const double* wj = w + j * nx;
            const double* b0 = b + (j - 1) * nx;
            const double* b1 = b + j * nx;
            double* crj = crp + j * nx;
            double* bzj = bzp + j * nx;
            for (int i = 0; i < nx; ++i) {
                int im = (i == 0) ? nx - 1 : i - 1;
                crj[i] = 0.25 * (u0[i] + u1[i]) * (wj[i] + wj[im]);
                bzj[i] = wj[i] * 0.5 * (b0[i] + b1[i]);
            }
        }

        const double c2dx = frame_speed * inv_2dx;
        const double force_u = 2.0 * NU;
        double* __restrict eu = e.u.data();
        double* __restrict ew = e.w.data();
        double* __restrict eb = e.b.data();

        // nu, nb
        for (int j = 0; j < nz; ++j) {
            const double* uj = u + j * nx;
            const double* bj = b + j * nx;
            const double* ucj = ucp + j * nx;
            const double* cr0 = crp + j * nx;
            const double* cr1 = crp + (j + 1) * nx;
            const double* bxj = bxp + j * nx;
            const double* bz0 = bzp + j * nx;
            const double* bz1 = bzp + (j + 1) * nx;
            double* euj = eu + j * nx;
            double* ebj = eb + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                euj[i] = -(ucj[i] * ucj[i] - ucj[im] * ucj[im]) * inv_dx
                         - (cr1[i] - cr0[i]) * inv_dz
                         + force_u + c2dx * (uj[ip] - uj[im]);
                ebj[i] = -(bxj[ip] - bxj[i]) * inv_dx
                         - (bz1[i] - bz0[i]) * inv_dz
                         + c2dx * (bj[ip] - bj[im]);
            }
        }
        // nw (j=0 and j=nz are 0)
        std::memset(ew, 0, nx * sizeof(double));
        std::memset(ew + nz * nx, 0, nx * sizeof(double));
        for (int j = 1; j < nz; ++j) {
            const double* wj = w + j * nx;
            const double* crj = crp + j * nx;
            const double* wc0 = wcp + (j - 1) * nx;
            const double* wc1 = wcp + j * nx;
            const double* b0 = b + (j - 1) * nx;
            const double* b1 = b + j * nx;
            double* ewj = ew + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                ewj[i] = -(crj[ip] - crj[i]) * inv_dx
                         - (wc1[i] * wc1[i] - wc0[i] * wc0[i]) * inv_dz
                         + 0.5 * (b0[i] + b1[i])
                         + c2dx * (wj[ip] - wj[im]);
            }
        }
    }

    // Exact adjoint of explicit_rhs: accumulates (dE/dq|_q)^T bar_e into bar_q
    void explicit_rhs_adjoint(const State& q, const State& bar_e, State& bar_q) {
        const double* __restrict u = q.u.data();
        const double* __restrict w = q.w.data();
        const double* __restrict b = q.b.data();
        const double* __restrict beu = bar_e.u.data();
        const double* __restrict bew = bar_e.w.data();
        const double* __restrict beb = bar_e.b.data();
        double* __restrict bqu = bar_q.u.data();
        double* __restrict bqw = bar_q.w.data();
        double* __restrict bqb = bar_q.b.data();

        double* __restrict b_ucp = b_uc.data();
        double* __restrict b_wcp = b_wc.data();
        double* __restrict b_crp = b_cross.data();
        double* __restrict b_bxp = b_bx.data();
        double* __restrict b_bzp = b_bz.data();

        const double c2dx = frame_speed * inv_2dx;

        // 1. Recompute uc, wc and accumulate intermediate adjoints b_uc, b_wc, b_bx + direct linear terms
        for (int j = 0; j < nz; ++j) {
            const double* uj = u + j * nx;
            const double* wj0 = w + j * nx;
            const double* wj1 = w + (j + 1) * nx;
            const double* beuj = beu + j * nx;
            const double* bew0 = bew + j * nx;
            const double* bew1 = bew + (j + 1) * nx;
            const double* bebj = beb + j * nx;
            double* bquj = bqu + j * nx;
            double* bqbj = bqb + j * nx;
            double* bucj = b_ucp + j * nx;
            double* bwcj = b_wcp + j * nx;
            double* bbxj = b_bxp + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                double uc_val = 0.5 * (uj[i] + uj[ip]);
                double wc_val = 0.5 * (wj0[i] + wj1[i]);
                bucj[i] = 2.0 * uc_val * (beuj[ip] - beuj[i]) * inv_dx;
                bwcj[i] = 2.0 * wc_val * (bew1[i] - bew0[i]) * inv_dz;
                bbxj[i] = (bebj[i] - bebj[im]) * inv_dx;
                // Direct linear frame advection + buoyancy term (bew[0]=bew[nz]=0)
                bquj[i] += c2dx * (beuj[im] - beuj[ip]);
                bqbj[i] += c2dx * (bebj[im] - bebj[ip]) + 0.5 * (bew0[i] + bew1[i]);
            }
        }
        // Face adjoints b_cross, b_bz and direct frame advection on w
        for (int j = 1; j < nz; ++j) {
            const double* beu0 = beu + (j - 1) * nx;
            const double* beu1 = beu + j * nx;
            const double* bewj = bew + j * nx;
            const double* beb0 = beb + (j - 1) * nx;
            const double* beb1 = beb + j * nx;
            double* bqwj = bqw + j * nx;
            double* bcrj = b_crp + j * nx;
            double* bbzj = b_bzp + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                bcrj[i] = (beu1[i] - beu0[i]) * inv_dz + (bewj[i] - bewj[im]) * inv_dx;
                bbzj[i] = (beb1[i] - beb0[i]) * inv_dz;
                bqwj[i] += c2dx * (bewj[im] - bewj[ip]);
            }
        }

        // 2. Pull back from b_uc, b_bx to u and b
        for (int j = 0; j < nz; ++j) {
            const double* uj = u + j * nx;
            const double* bj = b + j * nx;
            const double* bucj = b_ucp + j * nx;
            const double* bbxj = b_bxp + j * nx;
            double* bquj = bqu + j * nx;
            double* bqbj = bqb + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                bquj[i] += 0.5 * (bucj[i] + bucj[im]) + 0.5 * bbxj[i] * (bj[i] + bj[im]);
                bqbj[i] += 0.5 * (bbxj[i] * uj[i] + bbxj[ip] * uj[ip]);
            }
        }
        // 3. Pull back from b_wc, b_cross, b_bz to u, w, b
        for (int j = 1; j < nz; ++j) {
            const double* u0 = u + (j - 1) * nx;
            const double* u1 = u + j * nx;
            const double* wj = w + j * nx;
            const double* b0 = b + (j - 1) * nx;
            const double* b1 = b + j * nx;
            const double* bwc0 = b_wcp + (j - 1) * nx;
            const double* bwc1 = b_wcp + j * nx;
            const double* bcrj = b_crp + j * nx;
            const double* bbzj = b_bzp + j * nx;
            double* bqu0 = bqu + (j - 1) * nx;
            double* bqu1 = bqu + j * nx;
            double* bqwj = bqw + j * nx;
            double* bqb0 = bqb + (j - 1) * nx;
            double* bqb1 = bqb + j * nx;
            for (int i = 0; i < nx; ++i) {
                int im = (i == 0) ? nx - 1 : i - 1;
                double su = u0[i] + u1[i];
                double sw = wj[i] + wj[im];
                double g = 0.25 * bcrj[i];
                bqu0[i] += g * sw;
                bqu1[i] += g * sw;
                bqwj[i] += 0.5 * (bwc0[i] + bwc1[i]) + g * su + 0.5 * bbzj[i] * (b0[i] + b1[i]);
                bqwj[im] += g * su;
                double bw_half = 0.5 * bbzj[i] * wj[i];
                bqb0[i] += bw_half;
                bqb1[i] += bw_half;
            }
        }
    }

    // Compute exact rates = [conversion, diss, work, pdiff, vdiss] matching solver.py
    void compute_rates(const State& q, double rates[5]) const {
        const double* u = q.u.data();
        const double* w = q.w.data();
        const double* b = q.b.data();
        const int ncells = nx * nz;
        double conv = 0.0, u_lu = 0.0, w_lw = 0.0, sum_u = 0.0, sum_btop = 0.0, sum_bbot = 0.0, b_lb = 0.0;
        for (int j = 0; j < nz; ++j) {
            const double* uj = u + j * nx;
            const double* bj = b + j * nx;
            const double* um = (j > 0) ? u + (j - 1) * nx : nullptr;
            const double* up = (j + 1 < nz) ? u + (j + 1) * nx : nullptr;
            const double* bm = (j > 0) ? b + (j - 1) * nx : bj;
            const double* bp = (j + 1 < nz) ? b + (j + 1) * nx : bj;
            double du_diag = (j == 0 || j == nz - 1) ? -3.0 : -2.0;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                sum_u += uj[i];
                double lu = (uj[ip] - 2.0 * uj[i] + uj[im]) * inv_dx2
                          + (du_diag * uj[i] + (um ? um[i] : 0.0) + (up ? up[i] : 0.0)) * inv_dz2;
                u_lu += uj[i] * lu;
                double lb = (bj[ip] - 2.0 * bj[i] + bj[im]) * inv_dx2
                          + (bp[i] - 2.0 * bj[i] + bm[i]) * inv_dz2;
                b_lb += bj[i] * lb;
            }
        }
        for (int i = 0; i < nx; ++i) {
            sum_bbot += b[i];
            sum_btop += b[(nz - 1) * nx + i];
        }
        for (int j = 1; j < nz; ++j) {
            const double* wj = w + j * nx;
            const double* wm = w + (j - 1) * nx;
            const double* wp = w + (j + 1) * nx;
            const double* b0 = b + (j - 1) * nx;
            const double* b1 = b + j * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                int im = (i == 0) ? nx - 1 : i - 1;
                conv += wj[i] * 0.5 * (b0[i] + b1[i]);
                double lw = (wj[ip] - 2.0 * wj[i] + wj[im]) * inv_dx2
                          + (wp[i] - 2.0 * wj[i] + wm[i]) * inv_dz2;
                w_lw += wj[i] * lw;
            }
        }
        rates[0] = conv / ncells;
        rates[1] = -NU * (u_lu + w_lw) / ncells;
        rates[2] = 2.0 * NU * (sum_u / ncells);
        rates[3] = 0.5 * KAPPA * ((sum_btop - sum_bbot) / nx);
        rates[4] = -KAPPA * (b_lb / ncells);
    }

    double compute_K(const State& q) const {
        double s = 0.0;
        for (double v : q.u) s += v * v;
        for (double v : q.w) s += v * v;
        return s / (2.0 * nx * nz);
    }

    double compute_scalar_var_half(const State& q) const {
        double s = 0.0;
        for (double v : q.b) s += v * v;
        return s / (2.0 * nx * nz);
    }

    double compute_cfl(const State& q) const {
        double umax = 0.0, wmax = 0.0;
        for (double v : q.u) umax = std::max(umax, std::abs(v - frame_speed));
        for (double v : q.w) wmax = std::max(wmax, std::abs(v));
        return dt * (umax * inv_dx + wmax * inv_dz);
    }

    double compute_max_abs_b(const State& q) const {
        double m = 0.0;
        for (double v : q.b) m = std::max(m, std::abs(v));
        return m;
    }

    double compute_div_max(const State& q) const {
        double dm = 0.0;
        for (int j = 0; j < nz; ++j) {
            const double* uj = q.u.data() + j * nx;
            const double* w0 = q.w.data() + j * nx;
            const double* w1 = q.w.data() + (j + 1) * nx;
            for (int i = 0; i < nx; ++i) {
                int ip = (i + 1 == nx) ? 0 : i + 1;
                double d = (uj[ip] - uj[i]) * inv_dx + (w1[i] - w0[i]) * inv_dz;
                dm = std::max(dm, std::abs(d));
            }
        }
        return dm;
    }

    double sorted_bpe(const State& q) const {
        std::vector<double> vals = q.b;
        std::sort(vals.begin(), vals.end());
        const size_t N = vals.size();
        double invN = 1.0 / static_cast<double>(N);
        double s = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double zs = -1.0 + (static_cast<double>(i) + 0.5) * 2.0 * invN;
            s += vals[i] * zs;
        }
        return -s * invN;
    }

    // Sorted BPE and exact gradient w.r.t. q.b (in F_mix units)
    double fmix_and_grad(const State& q, double t_end, std::vector<double>& bar_b) const {
        const size_t N = q.b.size();
        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        const double* bp = q.b.data();
        std::sort(idx.begin(), idx.end(), [bp](int a, int c) { return bp[a] < bp[c]; });
        double invN = 1.0 / static_cast<double>(N);
        double B = 0.0;
        double Blam = laminar_bpe_scalar(t_end);
        double denom = -Blam;
        bar_b.assign(N, 0.0);
        for (size_t rank = 0; rank < N; ++rank) {
            double zs = -1.0 + (static_cast<double>(rank) + 0.5) * 2.0 * invN;
            int orig = idx[rank];
            B -= bp[orig] * zs * invN;
            bar_b[orig] = -zs * invN / denom;
        }
        return (B - Blam) / denom;
    }

    struct ForwardResult {
        double F_mix = 0.0;
        double max_abs_b = 0.0;
        double max_cfl = 0.0;
        double kin_budget_err = 0.0;
        double svar_budget_err = 0.0;
        double div_max = 0.0;
        int failed = 0;
    };

    ForwardResult run_forward(const double* A, const double* B, double t_end, int track_ledgers) {
        ForwardResult res;
        int steps = static_cast<int>(std::llround(t_end / dt));
        State q, old_q, new_q, e, old_e, rhs;
        q.resize(nz, nx); old_q.resize(nz, nx); new_q.resize(nz, nx);
        e.resize(nz, nx); old_e.resize(nz, nx); rhs.resize(nz, nx);

        init_state(A, B, q);
        explicit_rhs(q, e);

        double K0 = 0.0, V0 = 0.0;
        double rates[5] = {0}, new_rates[5] = {0}, integral[5] = {0};
        if (track_ledgers) {
            K0 = compute_K(q);
            V0 = compute_scalar_var_half(q);
            compute_rates(q, rates);
        }
        res.max_cfl = compute_cfl(q);
        res.max_abs_b = compute_max_abs_b(q);
        if (!std::isfinite(res.max_cfl) || res.max_cfl > 0.8) {
            res.failed = 1;
            return res;
        }

        const size_t nu_sz = q.u.size(), nw_sz = q.w.size(), nb_sz = q.b.size();
        const int check_every = std::max(1, static_cast<int>(std::llround(1.0 / dt)));

        for (int step = 1; step <= steps; ++step) {
            if (step == 1) {
                for (size_t i = 0; i < nu_sz; ++i) rhs.u[i] = q.u[i] + dt * e.u[i];
                for (size_t i = 0; i < nw_sz; ++i) rhs.w[i] = q.w[i] + dt * e.w[i];
                for (size_t i = 0; i < nb_sz; ++i) rhs.b[i] = q.b[i] + dt * e.b[i];
                solve_implicit(rhs, new_q, op1);
            } else {
                for (size_t i = 0; i < nu_sz; ++i)
                    rhs.u[i] = 2.0 * q.u[i] - 0.5 * old_q.u[i] + dt * (2.0 * e.u[i] - old_e.u[i]);
                for (size_t i = 0; i < nw_sz; ++i)
                    rhs.w[i] = 2.0 * q.w[i] - 0.5 * old_q.w[i] + dt * (2.0 * e.w[i] - old_e.w[i]);
                for (size_t i = 0; i < nb_sz; ++i)
                    rhs.b[i] = 2.0 * q.b[i] - 0.5 * old_q.b[i] + dt * (2.0 * e.b[i] - old_e.b[i]);
                solve_implicit(rhs, new_q, op2);
            }

            if (track_ledgers) {
                compute_rates(new_q, new_rates);
                for (int r = 0; r < 5; ++r) integral[r] += 0.5 * dt * (rates[r] + new_rates[r]);
                std::memcpy(rates, new_rates, sizeof(rates));
            }
            old_q.u.swap(q.u); old_q.w.swap(q.w); old_q.b.swap(q.b);
            q.u.swap(new_q.u); q.w.swap(new_q.w); q.b.swap(new_q.b);
            old_e.u.swap(e.u); old_e.w.swap(e.w); old_e.b.swap(e.b);
            explicit_rhs(q, e);

            if (track_ledgers) {
                double ab = compute_max_abs_b(q);
                if (ab > res.max_abs_b) res.max_abs_b = ab;
            }
            if (step % check_every == 0 || step == steps) {
                double cfl = compute_cfl(q);
                if (cfl > res.max_cfl) res.max_cfl = cfl;
                if (!std::isfinite(cfl) || cfl > 0.8) {
                    res.failed = 1;
                    return res;
                }
            }
        }

        double B_end = sorted_bpe(q);
        double Blam = laminar_bpe_scalar(t_end);
        res.F_mix = (B_end - Blam) / (-Blam);
        if (track_ledgers) {
            double K_end = compute_K(q);
            double V_end = compute_scalar_var_half(q);
            res.kin_budget_err = K_end - K0 - integral[0] + integral[1] - integral[2];
            res.svar_budget_err = V_end - V0 + integral[4];
            res.div_max = compute_div_max(q);
        }
        return res;
    }

    // Forward + exact discrete adjoint with 2-level segment checkpointing.
    // Returns F_mix and writes exact gradients dF_mix/dA (104), dF_mix/dB (104).
    // If failed, returns -1e9.
    double run_forward_and_adjoint(const double* A, const double* B, double t_end, int seg_len,
                                   double* grad_A, double* grad_B, double* out_max_cfl, double* out_max_abs_b) {
        int steps = static_cast<int>(std::llround(t_end / dt));
        if (seg_len < 1) seg_len = 100;
        int n_segs = (steps + seg_len - 1) / seg_len;

        struct Ckpt {
            State q, old_q, e, old_e;
        };
        std::vector<Ckpt> ckpts(n_segs);

        State q, old_q, new_q, e, old_e, rhs;
        q.resize(nz, nx); old_q.resize(nz, nx); new_q.resize(nz, nx);
        e.resize(nz, nx); old_e.resize(nz, nx); rhs.resize(nz, nx);

        init_state(A, B, q);
        explicit_rhs(q, e);

        double max_cfl = compute_cfl(q);
        double max_ab = compute_max_abs_b(q);
        if (!std::isfinite(max_cfl) || max_cfl > 0.8) {
            if (out_max_cfl) *out_max_cfl = max_cfl;
            if (out_max_abs_b) *out_max_abs_b = max_ab;
            return -1e9;
        }

        const size_t nu_sz = q.u.size(), nw_sz = q.w.size(), nb_sz = q.b.size();
        const int check_every = std::max(1, static_cast<int>(std::llround(1.0 / dt)));

        // Forward sweep saving checkpoints at step = s * seg_len
        for (int step = 0; step < steps; ++step) {
            if (step % seg_len == 0) {
                int s = step / seg_len;
                ckpts[s].q = q;
                ckpts[s].e = e;
                if (step > 0) {
                    ckpts[s].old_q = old_q;
                    ckpts[s].old_e = old_e;
                }
            }
            int next_step = step + 1;
            if (next_step == 1) {
                for (size_t i = 0; i < nu_sz; ++i) rhs.u[i] = q.u[i] + dt * e.u[i];
                for (size_t i = 0; i < nw_sz; ++i) rhs.w[i] = q.w[i] + dt * e.w[i];
                for (size_t i = 0; i < nb_sz; ++i) rhs.b[i] = q.b[i] + dt * e.b[i];
                solve_implicit(rhs, new_q, op1);
            } else {
                for (size_t i = 0; i < nu_sz; ++i)
                    rhs.u[i] = 2.0 * q.u[i] - 0.5 * old_q.u[i] + dt * (2.0 * e.u[i] - old_e.u[i]);
                for (size_t i = 0; i < nw_sz; ++i)
                    rhs.w[i] = 2.0 * q.w[i] - 0.5 * old_q.w[i] + dt * (2.0 * e.w[i] - old_e.w[i]);
                for (size_t i = 0; i < nb_sz; ++i)
                    rhs.b[i] = 2.0 * q.b[i] - 0.5 * old_q.b[i] + dt * (2.0 * e.b[i] - old_e.b[i]);
                solve_implicit(rhs, new_q, op2);
            }
            old_q.u.swap(q.u); old_q.w.swap(q.w); old_q.b.swap(q.b);
            q.u.swap(new_q.u); q.w.swap(new_q.w); q.b.swap(new_q.b);
            old_e.u.swap(e.u); old_e.w.swap(e.w); old_e.b.swap(e.b);
            if (next_step < steps) explicit_rhs(q, e);

            if (next_step % check_every == 0 || next_step == steps) {
                double cfl = compute_cfl(q);
                if (cfl > max_cfl) max_cfl = cfl;
                double ab = compute_max_abs_b(q);
                if (ab > max_ab) max_ab = ab;
                if (!std::isfinite(cfl) || cfl > 0.8) {
                    if (out_max_cfl) *out_max_cfl = max_cfl;
                    if (out_max_abs_b) *out_max_abs_b = max_ab;
                    return -1e9;
                }
            }
        }
        if (out_max_cfl) *out_max_cfl = max_cfl;
        if (out_max_abs_b) *out_max_abs_b = max_ab;

        // Terminal F_mix and gradient w.r.t. q_N.b
        State bar_q_cur, bar_q_m1, bar_q_m2, bar_e_m1, bar_e_m2, bar_rhs;
        bar_q_cur.resize(nz, nx);
        bar_q_m1.resize(nz, nx);
        bar_q_m2.resize(nz, nx);
        bar_e_m1.resize(nz, nx);
        bar_e_m2.resize(nz, nx);
        bar_rhs.resize(nz, nx);

        double fmix = fmix_and_grad(q, t_end, bar_q_cur.b);

        // Segment buffer for recomputed forward states q[s_start .. s_end-1]
        std::vector<State> seg_q(seg_len);
        for (int k = 0; k < seg_len; ++k) seg_q[k].resize(nz, nx);

        for (int s = n_segs - 1; s >= 0; --s) {
            int s_start = s * seg_len;
            int s_end = std::min(steps, s_start + seg_len);
            int len = s_end - s_start;

            // Recompute forward states q[s_start .. s_end-1]
            q = ckpts[s].q;
            e = ckpts[s].e;
            if (s_start > 0) {
                old_q = ckpts[s].old_q;
                old_e = ckpts[s].old_e;
            }
            seg_q[0] = q;
            for (int offset = 0; offset < len - 1; ++offset) {
                int step = s_start + offset;
                int next_step = step + 1;
                if (next_step == 1) {
                    for (size_t i = 0; i < nu_sz; ++i) rhs.u[i] = q.u[i] + dt * e.u[i];
                    for (size_t i = 0; i < nw_sz; ++i) rhs.w[i] = q.w[i] + dt * e.w[i];
                    for (size_t i = 0; i < nb_sz; ++i) rhs.b[i] = q.b[i] + dt * e.b[i];
                    solve_implicit(rhs, new_q, op1);
                } else {
                    for (size_t i = 0; i < nu_sz; ++i)
                        rhs.u[i] = 2.0 * q.u[i] - 0.5 * old_q.u[i] + dt * (2.0 * e.u[i] - old_e.u[i]);
                    for (size_t i = 0; i < nw_sz; ++i)
                        rhs.w[i] = 2.0 * q.w[i] - 0.5 * old_q.w[i] + dt * (2.0 * e.w[i] - old_e.w[i]);
                    for (size_t i = 0; i < nb_sz; ++i)
                        rhs.b[i] = 2.0 * q.b[i] - 0.5 * old_q.b[i] + dt * (2.0 * e.b[i] - old_e.b[i]);
                    solve_implicit(rhs, new_q, op2);
                }
                old_q.u.swap(q.u); old_q.w.swap(q.w); old_q.b.swap(q.b);
                q.u.swap(new_q.u); q.w.swap(new_q.w); q.b.swap(new_q.b);
                old_e.u.swap(e.u); old_e.w.swap(e.w); old_e.b.swap(e.b);
                explicit_rhs(q, e);
                seg_q[offset + 1] = q;
            }

            // Reverse sweep through step n = s_end down to s_start + 1
            // Invariant at entry of iteration n:
            //   bar_q_cur = bar_q[n] (complete)
            //   bar_q_m1  = partial bar_q[n-1]
            //   bar_q_m2  = 0 (will accumulate into bar_q[n-2])
            //   bar_e_m1  = partial bar_e[n-1]
            //   bar_e_m2  = 0 (will accumulate into bar_e[n-2])
            for (int n = s_end; n >= s_start + 1; --n) {
                if (n >= 2) {
                    solve_implicit(bar_q_cur, bar_rhs, op2);
                    for (size_t i = 0; i < nu_sz; ++i) {
                        double r = bar_rhs.u[i];
                        bar_q_m1.u[i] += 2.0 * r;
                        bar_q_m2.u[i] -= 0.5 * r;
                        bar_e_m1.u[i] += 2.0 * dt * r;
                        bar_e_m2.u[i] -= dt * r;
                    }
                    for (size_t i = 0; i < nw_sz; ++i) {
                        double r = bar_rhs.w[i];
                        bar_q_m1.w[i] += 2.0 * r;
                        bar_q_m2.w[i] -= 0.5 * r;
                        bar_e_m1.w[i] += 2.0 * dt * r;
                        bar_e_m2.w[i] -= dt * r;
                    }
                    for (size_t i = 0; i < nb_sz; ++i) {
                        double r = bar_rhs.b[i];
                        bar_q_m1.b[i] += 2.0 * r;
                        bar_q_m2.b[i] -= 0.5 * r;
                        bar_e_m1.b[i] += 2.0 * dt * r;
                        bar_e_m2.b[i] -= dt * r;
                    }
                    // bar_e[n-1] is now complete! Pull back through e_{n-1} = E(q_{n-1})
                    explicit_rhs_adjoint(seg_q[n - 1 - s_start], bar_e_m1, bar_q_m1);
                } else {
                    // n == 1: q_1 = S1(q_0 + dt * e_0)
                    solve_implicit(bar_q_cur, bar_rhs, op1);
                    for (size_t i = 0; i < nu_sz; ++i) {
                        bar_q_m1.u[i] += bar_rhs.u[i];
                        bar_e_m1.u[i] += dt * bar_rhs.u[i];
                    }
                    for (size_t i = 0; i < nw_sz; ++i) {
                        bar_q_m1.w[i] += bar_rhs.w[i];
                        bar_e_m1.w[i] += dt * bar_rhs.w[i];
                    }
                    for (size_t i = 0; i < nb_sz; ++i) {
                        bar_q_m1.b[i] += bar_rhs.b[i];
                        bar_e_m1.b[i] += dt * bar_rhs.b[i];
                    }
                    // bar_e[0] is now complete! Pull back through e_0 = E(q_0)
                    explicit_rhs_adjoint(seg_q[0], bar_e_m1, bar_q_m1);
                }

                // Shift window down by 1:
                // new cur <- m1, new m1 <- m2, new m2 <- 0
                bar_q_cur.u.swap(bar_q_m1.u); bar_q_cur.w.swap(bar_q_m1.w); bar_q_cur.b.swap(bar_q_m1.b);
                bar_q_m1.u.swap(bar_q_m2.u);  bar_q_m1.w.swap(bar_q_m2.w);  bar_q_m1.b.swap(bar_q_m2.b);
                bar_q_m2.zero();

                bar_e_m1.u.swap(bar_e_m2.u);  bar_e_m1.w.swap(bar_e_m2.w);  bar_e_m1.b.swap(bar_e_m2.b);
                bar_e_m2.zero();
            }
        }

        // Now bar_q_cur holds bar_q[0]!
        init_state_adjoint(bar_q_cur, grad_A, grad_B);
        return fmix;
    }
};

} // namespace

extern "C" {

void* channel_create(int nx, int nz, double dt, double frame_speed) {
    return new FastChannel(nx, nz, dt, frame_speed);
}

void channel_destroy(void* ptr) {
    delete static_cast<FastChannel*>(ptr);
}

void channel_forward(void* ptr, const double* A, const double* B, double t_end, int track_ledgers,
                     double* out_7) {
    auto* ch = static_cast<FastChannel*>(ptr);
    auto r = ch->run_forward(A, B, t_end, track_ledgers);
    out_7[0] = r.F_mix;
    out_7[1] = r.max_abs_b;
    out_7[2] = r.max_cfl;
    out_7[3] = r.kin_budget_err;
    out_7[4] = r.svar_budget_err;
    out_7[5] = r.div_max;
    out_7[6] = static_cast<double>(r.failed);
}

double channel_forward_adjoint(void* ptr, const double* A, const double* B, double t_end, int seg_len,
                               double* grad_A, double* grad_B, double* out_max_cfl, double* out_max_abs_b) {
    auto* ch = static_cast<FastChannel*>(ptr);
    return ch->run_forward_and_adjoint(A, B, t_end, seg_len, grad_A, grad_B, out_max_cfl, out_max_abs_b);
}

}
