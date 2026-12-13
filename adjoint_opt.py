"""Exact-adjoint Riemannian L-BFGS optimizer on the fixed-energy 207-sphere S^{207}(E0)."""
import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import linalg

import os
OPT_DIR = Path(__file__).resolve().parent
_bench = os.environ.get("PC90030_BENCH_DIR")
if _bench and _bench not in sys.path:
    sys.path.insert(0, _bench)
try:
    import coefficients
    _get_grams = coefficients.grams
except ImportError:
    from verify_all import build_exact_legendre_grams as _get_grams


def get_cholesky():
    mass, stiff = [np.asarray(x, float) for x in _get_grams()]
    return [linalg.cholesky(stiff + (n / 2.0) ** 2 * mass, lower=False) for n in range(1, 9)]


def AB_to_y(A, B, C):
    return np.concatenate([C[n] @ np.asarray(arr[n], float) for arr in (A, B) for n in range(8)])


def y_to_AB(y, C):
    A = np.zeros((8, 13), dtype=np.float64)
    B = np.zeros((8, 13), dtype=np.float64)
    for n in range(8):
        A[n] = linalg.solve_triangular(C[n], y[n * 13 : (n + 1) * 13], lower=False)
        B[n] = linalg.solve_triangular(C[n], y[(8 + n) * 13 : (9 + n) * 13], lower=False)
    return A, B


def grad_AB_to_y(gA, gB, C):
    # y_n = C_n x_n => x_n = C_n^{-1} y_n => dF/dy_n = C_n^{-T} dF/dx_n
    parts = []
    for arr in (gA, gB):
        for n in range(8):
            parts.append(linalg.solve_triangular(C[n].T, arr[n], lower=True))
    return np.concatenate(parts)


class SolverHandle:
    def __init__(self, nx, nz, dt, frame_speed=1.0):
        self.nx, self.nz, self.dt = nx, nz, dt
        self.lib = ctypes.CDLL(str(OPT_DIR / "libfast_solver.dylib"))
        self.lib.channel_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]
        self.lib.channel_create.restype = ctypes.c_void_p
        self.lib.channel_destroy.argtypes = [ctypes.c_void_p]
        self.lib.channel_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.channel_forward_adjoint.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.channel_forward_adjoint.restype = ctypes.c_double
        self.ch = self.lib.channel_create(nx, nz, dt, frame_speed)

    def close(self):
        if self.ch:
            self.lib.channel_destroy(self.ch)
            self.ch = None

    def forward(self, A, B, tend=100.0, track_ledgers=0):
        Ac = np.ascontiguousarray(A, dtype=np.float64)
        Bc = np.ascontiguousarray(B, dtype=np.float64)
        out = np.zeros(7, dtype=np.float64)
        self.lib.channel_forward(
            self.ch,
            Ac.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Bc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tend,
            track_ledgers,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return {
            "F_mix": float(out[0]),
            "max_abs_b": float(out[1]),
            "max_cfl": float(out[2]),
            "kin_err": float(out[3]),
            "svar_err": float(out[4]),
            "div_max": float(out[5]),
            "failed": int(out[6]),
        }

    def forward_adjoint(self, A, B, tend=100.0, seg_len=100):
        Ac = np.ascontiguousarray(A, dtype=np.float64)
        Bc = np.ascontiguousarray(B, dtype=np.float64)
        gA = np.zeros((8, 13), dtype=np.float64)
        gB = np.zeros((8, 13), dtype=np.float64)
        cfl = ctypes.c_double(0.0)
        ab = ctypes.c_double(0.0)
        f = self.lib.channel_forward_adjoint(
            self.ch,
            Ac.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Bc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tend,
            seg_len,
            gA.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            gB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(cfl),
            ctypes.byref(ab),
        )
        return float(f), gA, gB, float(cfl.value), float(ab.value)


def riemannian_lbfgs_sphere(
    yhat_init,
    E0,
    nx,
    nz,
    dt,
    max_iters=35,
    seg_len=100,
    label="opt",
    save_path=None,
    gtol=1e-4,
    theta_init=0.20,
    theta_max=0.55,
    m_hist=12,
    verbose=True,
    mask=None,
    cfl_cap=None,
):
    """Maximize F_mix(sqrt(E0)*yhat) over the unit sphere ||yhat||=1 using Riemannian L-BFGS."""
    C = get_cholesky()
    sh = SolverHandle(nx, nz, dt, 1.0)
    sqrtE = np.sqrt(E0)
    yhat = np.asarray(yhat_init, dtype=np.float64).copy()
    if mask is not None:
        yhat *= mask
    yhat /= np.linalg.norm(yhat)

    def eval_fg(yh):
        A, B = y_to_AB(sqrtE * yh, C)
        f, gA, gB, cfl, ab = sh.forward_adjoint(A, B, 100.0, seg_len)
        if f < -1e8:
            return f, np.zeros_like(yh), cfl, ab
        gy = grad_AB_to_y(gA, gB, C)
        if mask is not None:
            gy *= mask
        # Tangent gradient of F(sqrt(E0)*yh) on unit sphere
        g_tan = sqrtE * (gy - np.dot(gy, yh) * yh)
        return f, g_tan, cfl, ab

    def eval_f(yh):
        A, B = y_to_AB(sqrtE * yh, C)
        r = sh.forward(A, B, 100.0, 0)
        if r["failed"]:
            return -1e9, r["max_cfl"]
        return r["F_mix"], r["max_cfl"]

    def transport(v, yh_old, d_unit, theta):
        # Exact parallel transport along geodesic yh(theta) = cos(theta)*yh_old + sin(theta)*d_unit
        vd = np.dot(v, d_unit)
        d_new = -np.sin(theta) * yh_old + np.cos(theta) * d_unit
        return v - vd * d_unit + vd * d_new

    t_start = time.perf_counter()
    f, g, cfl, ab = eval_fg(yhat)
    best_f = f
    best_yhat = yhat.copy()
    trace = []

    def record(it, fval, gnorm, theta, cfl_v, ab_v):
        rec = {
            "iter": it,
            "E0": E0,
            "F_mix": fval,
            "gnorm": gnorm,
            "theta": theta,
            "cfl": cfl_v,
            "max_abs_b": ab_v,
            "elapsed": time.perf_counter() - t_start,
        }
        trace.append(rec)
        if verbose:
            print(
                f"[{label} E={E0:.5f} {nx}x{nz}] it={it:2d} F={fval:.6f} |g|={gnorm:.4e} "
                f"th={theta:.4f} cfl={cfl_v:.3f} t={rec['elapsed']:.1f}s",
                flush=True,
            )
        if save_path is not None:
            A_b, B_b = y_to_AB(sqrtE * best_yhat, C)
            payload = {
                "A": A_b.tolist(),
                "B": B_b.tolist(),
                "metadata": {
                    "label": label,
                    "E0": E0,
                    "grid": [nx, nz],
                    "dt": dt,
                    "best_F_mix": best_f,
                    "trace": trace,
                },
            }
            Path(save_path).write_text(json.dumps(payload, indent=2) + "\n")

    record(0, f, float(np.linalg.norm(g)), 0.0, cfl, ab)

    # L-BFGS history (for minimizing -F, so grad_min = -g)
    S_hist = []
    Y_hist = []
    rho_hist = []

    for it in range(1, max_iters + 1):
        gnorm = float(np.linalg.norm(g))
        if gnorm < gtol:
            if verbose:
                print(f"[{label}] Converged |g|={gnorm:.3e} < {gtol}", flush=True)
            break

        # Two-loop L-BFGS for minimizing (-F), q = -g
        q_vec = -g.copy()
        alphas = []
        for s_k, y_k, rho_k in zip(reversed(S_hist), reversed(Y_hist), reversed(rho_hist)):
            a_k = rho_k * np.dot(s_k, q_vec)
            alphas.append(a_k)
            q_vec = q_vec - a_k * y_k
        if S_hist:
            gamma = np.dot(S_hist[-1], Y_hist[-1]) / max(1e-30, np.dot(Y_hist[-1], Y_hist[-1]))
            r_vec = gamma * q_vec
        else:
            r_vec = (theta_init / max(1e-12, gnorm)) * q_vec
        for s_k, y_k, rho_k, a_k in zip(S_hist, Y_hist, rho_hist, reversed(alphas)):
            b_k = rho_k * np.dot(y_k, r_vec)
            r_vec = r_vec + s_k * (a_k - b_k)

        # Ascent direction p = -r_vec, projected to tangent space
        p = -r_vec
        p = p - np.dot(p, yhat) * yhat
        if mask is not None:
            p *= mask
            p = p - np.dot(p, yhat) * yhat
        slope = float(np.dot(g, p))
        if slope <= 1e-16:
            # Reset L-BFGS history
            S_hist.clear(); Y_hist.clear(); rho_hist.clear()
            p = (theta_init / max(1e-12, gnorm)) * g
            slope = float(np.dot(g, p))

        pnorm = float(np.linalg.norm(p))
        d = p / pnorm
        gd = float(np.dot(g, d))
        theta = min(pnorm, theta_max)

        # Backtracking line search using fast forward-only evaluations
        accepted = False
        f_trial = -1e9
        yh_new = None
        for ls in range(8):
            yh_cand = np.cos(theta) * yhat + np.sin(theta) * d
            yh_cand /= np.linalg.norm(yh_cand)
            ft, cfl_t = eval_f(yh_cand)
            cfl_ok = (cfl_cap is None) or (cfl_t <= cfl_cap)
            if cfl_ok and ft > f + 1e-4 * theta * gd:
                accepted = True
                f_trial = ft
                yh_new = yh_cand
                break
            theta *= 0.45

        if not accepted:
            # Try one tiny steepest-ascent step if L-BFGS direction stalled
            if S_hist:
                S_hist.clear(); Y_hist.clear(); rho_hist.clear()
                d = g / gnorm
                gd = gnorm
                theta = min(0.08, theta_init)
                for ls in range(6):
                    yh_cand = np.cos(theta) * yhat + np.sin(theta) * d
                    yh_cand /= np.linalg.norm(yh_cand)
                    ft, cfl_t = eval_f(yh_cand)
                    cfl_ok = (cfl_cap is None) or (cfl_t <= cfl_cap)
                    if cfl_ok and ft > f + 1e-5 * theta * gd:
                        accepted = True
                        f_trial = ft
                        yh_new = yh_cand
                        break
                    theta *= 0.4
            if not accepted:
                if verbose:
                    print(f"[{label}] Line search stalled at F={f:.6f}", flush=True)
                break

        # Evaluate exact adjoint at accepted point
        f_new, g_new, cfl_new, ab_new = eval_fg(yh_new)

        # Parallel transport history and update L-BFGS
        d_new = -np.sin(theta) * yhat + np.cos(theta) * d
        s_k = theta * d_new
        g_old_trans = transport(g, yhat, d, theta)
        y_k = -(g_new - g_old_trans)  # gradient difference for (-F)

        # Transport old history
        new_S, new_Y, new_rho = [], [], []
        for so, yo, ro in zip(S_hist, Y_hist, rho_hist):
            st = transport(so, yhat, d, theta)
            yt = transport(yo, yhat, d, theta)
            st -= np.dot(st, yh_new) * yh_new
            yt -= np.dot(yt, yh_new) * yh_new
            sy = float(np.dot(st, yt))
            if sy > 1e-14:
                new_S.append(st); new_Y.append(yt); new_rho.append(1.0 / sy)
        sy_k = float(np.dot(s_k, y_k))
        if sy_k > 1e-12 * np.linalg.norm(s_k) * np.linalg.norm(y_k):
            new_S.append(s_k); new_Y.append(y_k); new_rho.append(1.0 / sy_k)
        if len(new_S) > m_hist:
            new_S = new_S[-m_hist:]
            new_Y = new_Y[-m_hist:]
            new_rho = new_rho[-m_hist:]
        S_hist, Y_hist, rho_hist = new_S, new_Y, new_rho

        yhat, f, g, cfl, ab = yh_new, f_new, g_new, cfl_new, ab_new
        if f > best_f:
            best_f = f
            best_yhat = yhat.copy()
        record(it, f, float(np.linalg.norm(g)), theta, cfl, ab)

    sh.close()
    return best_yhat, best_f, trace
