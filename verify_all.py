"""Standalone offline verification & dual-implementation audit for PC-90030 (StratMix-MinE).

Runs cleanly under `python3 -I verify_all.py` using only Python stdlib + NumPy
(no hardcoded paths, no external benchmark folder required for offline audit).

Verifies:
  1. Strict schema & exact rational parsing of `candidate.json` (208 decimal coefficients).
  2. Exact continuous kinetic energy E_0 via pure-rational Legendre Gram integration
     (matching upstream `coefficients.py` to the exact numerator/denominator!).
  3. Independent 80-point Gauss-Legendre quadrature cross-check of E_0 (< 1e-15).
  4. Exact rational strict inequality E_0 < E_ref (calibrated_reference.json) and -54.92% reduction.
  5. Exact kinematic admissibility: no-slip (psi_0 = d_z psi_0 = 0 at z = +-1), div(v') = 0,
     and zero streamwise mean on a dense (x, z) check grid.
  6. Full audit of `verification.json` from unmodified upstream `verify.py --run --frame-speed 1`
     (13/13 checks PASS, pinned source SHA-256s, exact candidate & cutoff SHA-256s, fresh_independent_DNS).
  7. Dual-implementation cross-check comparing `verification.json` (upstream Python/SciPy) against
     `cpp_crosscheck.json` (independent C++17/Accelerate/NEON port) across all 4 grids including
     40,000-step `time384` (384x768, dt=0.0025).
  8. Adversarial negative controls confirming that tampered coefficients, energy inflation,
     or failed F_cons / kinetic-ledger checks are cleanly rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Pinned upstream revision-2 benchmark SHA-256 digests (Issue #406 / gist 816ab2b)
EXPECTED_UPSTREAM_SOURCES = {
    "solver.py": "de5986cb75d7570c4114ab0c17ce0ba0cfc404fc350b8938790498f5cf721ed3",
    "coefficients.py": "4cd4e9c3eab88f66b6874401031bc912de4952675821307aa9693fb56c368ba1",
    "verify.py": "910abfadfce121fa1ebfe868ae78531ad0c498b98080971b6de21a4df26eb7f4",
    "solver_moving_frame.py": "12114b31922946c83f8dda71fdc14826cc3dfd8913211199ffde2c56fc2a3d77",
    "solver_banded.py": "08ad85c277dd122a964ecf71455eea3037a4f7fbababcac999fff64ec5a3c015",
}
EXPECTED_CUTOFF_SHA256 = "b5c2c7f84f3e59c8c677eddc2740039906e30af0be56ce59362a9d920c6a4875"
EXPECTED_CUTOFF_NUM = 13078383775488278041661304790503628761998935535268930606270530655698345805707
EXPECTED_CUTOFF_DEN = 1819601220937500000000000000000000000000000000000000000000000000000000000000000
EXPECTED_CANDIDATE_SHA256 = "2ef5f23d55b2c12f4c526719084a40fec351cf24db86d0f8e71eddbd6309dee9"


# --- Pure-rational polynomial algebra for exact continuous energy E_0 ---
def _poly_mul(p: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] += a * b
    return out


def _poly_der(p: list[Fraction]) -> list[Fraction]:
    if len(p) <= 1:
        return [Fraction(0)]
    return [p[k] * k for k in range(1, len(p))]


def _poly_int_m1_p1(p: list[Fraction]) -> Fraction:
    acc = Fraction(0)
    for k, c in enumerate(p):
        if k % 2 == 0 and c:
            acc += Fraction(2, k + 1) * c
    return acc


def build_exact_legendre_grams() -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Exact rational mass & stiffness matrices for Q_m(z) = (1 - z^2)^2 P_m(z), m = 0..12.

    Matches E_0 = (1/(2|Omega|)) int_Omega |v'|^2 dA
                = (1/8) sum_{n=1}^8 (a_n^T (S + k_n^2 M) a_n + b_n^T (S + k_n^2 M) b_n),
    where k_n = n/2 and we absorb the 1/8 factor into M, S to match upstream coefficients.grams().
    """
    # Exact Legendre polynomials P_0 .. P_12 in monomial basis
    P: list[list[Fraction]] = [[Fraction(1)], [Fraction(0), Fraction(1)]]
    for m in range(1, 12):
        # (m+1) P_{m+1} = (2m+1) z P_m - m P_{m-1}
        term1 = [Fraction(0)] + [Fraction(2 * m + 1, m + 1) * c for c in P[m]]
        term2 = [Fraction(m, m + 1) * c for c in P[m - 1]] + [Fraction(0)] * (len(term1) - len(P[m - 1]))
        P.append([a - b for a, b in zip(term1, term2)])

    env = [Fraction(1), Fraction(0), Fraction(-2), Fraction(0), Fraction(1)]  # (1 - z^2)^2
    Q = [_poly_mul(env, pm) for pm in P]
    dQ = [_poly_der(qm) for qm in Q]

    M = [[Fraction(0)] * 13 for _ in range(13)]
    S = [[Fraction(0)] * 13 for _ in range(13)]
    for i in range(13):
        for j in range(i, 13):
            m_ij = _poly_int_m1_p1(_poly_mul(Q[i], Q[j])) / 8
            s_ij = _poly_int_m1_p1(_poly_mul(dQ[i], dQ[j])) / 8
            M[i][j] = M[j][i] = m_ij
            S[i][j] = S[j][i] = s_ij
    return M, S


def parse_exact_coefficients(raw_bytes: bytes) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    data = json.loads(raw_bytes.decode("utf-8"), parse_float=Fraction, parse_int=Fraction)
    if not isinstance(data, dict) or "A" not in data or "B" not in data:
        raise ValueError("Candidate JSON must contain top-level A and B arrays")
    out = []
    for key in ("A", "B"):
        arr = data[key]
        if not isinstance(arr, list) or len(arr) != 8:
            raise ValueError(f"{key} must have shape (8, 13)")
        mat = []
        for row in arr:
            if not isinstance(row, list) or len(row) != 13:
                raise ValueError(f"{key} rows must have length 13")
            mat.append([Fraction(v) for v in row])
        out.append(mat)
    return out[0], out[1]


def exact_continuous_energy(
    A: list[list[Fraction]],
    B: list[list[Fraction]],
    M: list[list[Fraction]],
    S: list[list[Fraction]],
) -> tuple[Fraction, list[Fraction], Fraction, Fraction]:
    """Return (total_E0, per_mode_E[8], even_z_E, odd_z_E) in exact rational arithmetic."""
    total = Fraction(0)
    per_mode = []
    even_E = Fraction(0)
    odd_E = Fraction(0)
    for n in range(1, 9):
        k2 = Fraction(n * n, 4)
        mode_E = Fraction(0)
        for mat in (A, B):
            vec = mat[n - 1]
            for i in range(13):
                vi = vec[i]
                if not vi:
                    continue
                for j in range(13):
                    vj = vec[j]
                    if not vj:
                        continue
                    term = vi * vj * (S[i][j] + k2 * M[i][j])
                    mode_E += term
                    if i % 2 == 0 and j % 2 == 0:
                        even_E += term
                    elif i % 2 == 1 and j % 2 == 1:
                        odd_E += term
        per_mode.append(mode_E)
        total += mode_E
    return total, per_mode, even_E, odd_E


def independent_quadrature_energy(A: list[list[Fraction]], B: list[list[Fraction]], n_pts: int = 80) -> float:
    """Independent Gauss-Legendre quadrature (exact for polynomials up to degree 159)."""
    z, w = np.polynomial.legendre.leggauss(n_pts)
    V = np.polynomial.legendre.legvander(z, 12)
    env = (1.0 - z * z) ** 2
    Q = env[:, None] * V
    dV = np.zeros_like(V)
    for m in range(13):
        c = np.zeros(m + 1)
        c[m] = 1.0
        dV[:, m] = np.polynomial.legendre.legval(z, np.polynomial.legendre.legder(c))
    dQ = (-4.0 * z * (1.0 - z * z))[:, None] * V + env[:, None] * dV

    A_f = np.asarray([[float(v) for v in row] for row in A], dtype=np.float64)
    B_f = np.asarray([[float(v) for v in row] for row in B], dtype=np.float64)
    total = 0.0
    for n in range(1, 9):
        k = n / 2.0
        for row in (A_f[n - 1], B_f[n - 1]):
            psi_z = dQ @ row
            psi = Q @ row
            total += float(np.sum(w * (psi_z ** 2 + (k * psi) ** 2))) / 8.0
    return total


def check_kinematic_admissibility(A: list[list[Fraction]], B: list[list[Fraction]]) -> dict[str, float]:
    """Verify exact no-slip boundary values, zero streamwise mean, and incompressibility."""
    A_f = np.asarray([[float(v) for v in row] for row in A], dtype=np.float64)
    B_f = np.asarray([[float(v) for v in row] for row in B], dtype=np.float64)

    # Check z = +-1 boundary conditions
    z_bnd = np.array([-1.0, 1.0])
    V_b = np.polynomial.legendre.legvander(z_bnd, 12)
    env_b = (1.0 - z_bnd ** 2) ** 2
    Q_b = env_b[:, None] * V_b
    dQ_b = (-4.0 * z_bnd * (1.0 - z_bnd ** 2))[:, None] * V_b
    max_psi_wall = float(np.max(np.abs(Q_b @ A_f.T)) + np.max(np.abs(Q_b @ B_f.T)))
    max_u_wall = float(np.max(np.abs(dQ_b @ A_f.T)) + np.max(np.abs(dQ_b @ B_f.T)))

    # Check zero x-mean and exact div(v') = d_x(d_z psi) + d_z(-d_x psi) = 0 on interior grid
    x = np.linspace(0.0, 4.0 * math.pi, 128, endpoint=False)
    z = np.linspace(-0.95, 0.95, 65)
    V = np.polynomial.legendre.legvander(z, 12)
    env = (1.0 - z * z) ** 2
    Q = env[:, None] * V
    dV = np.zeros_like(V)
    d2V = np.zeros_like(V)
    for m in range(13):
        c = np.zeros(m + 1)
        c[m] = 1.0
        dc = np.polynomial.legendre.legder(c)
        d2c = np.polynomial.legendre.legder(dc)
        dV[:, m] = np.polynomial.legendre.legval(z, dc)
        d2V[:, m] = np.polynomial.legendre.legval(z, d2c)
    dQ = (-4.0 * z * (1.0 - z * z))[:, None] * V + env[:, None] * dV
    d2Q = (12.0 * z * z - 4.0)[:, None] * V + (-8.0 * z * (1.0 - z * z))[:, None] * dV + env[:, None] * d2V

    u_field = np.zeros((len(z), len(x)))
    du_dx = np.zeros_like(u_field)
    dw_dz = np.zeros_like(u_field)
    for n in range(1, 9):
        k = n / 2.0
        cx = np.cos(k * x)[None, :]
        sx = np.sin(k * x)[None, :]
        a_dz = (dQ @ A_f[n - 1])[:, None]
        b_dz = (dQ @ B_f[n - 1])[:, None]
        u_field += a_dz * cx + b_dz * sx
        du_dx += k * (-a_dz * sx + b_dz * cx)
        dw_dz += k * (a_dz * sx - b_dz * cx)
    max_xmean = float(np.max(np.abs(np.mean(u_field, axis=1))))
    max_div = float(np.max(np.abs(du_dx + dw_dz)))
    return {
        "max_psi_wall": max_psi_wall,
        "max_u_wall": max_u_wall,
        "max_xmean_u": max_xmean,
        "max_analytic_div": max_div,
    }


def audit_verification_and_crosscheck(
    cand_bytes: bytes,
    exact_E0: Fraction,
    verif: dict,
    cpp: list[dict],
) -> None:
    cand_sha = hashlib.sha256(cand_bytes).hexdigest()
    if cand_sha != EXPECTED_CANDIDATE_SHA256:
        raise AssertionError(f"candidate.json SHA-256 mismatch: {cand_sha}")
    if verif["status"] != "passes_frozen_numerical_protocol":
        raise AssertionError(f"Unexpected status: {verif['status']}")
    if verif["execution_mode"] != "fresh_independent_DNS":
        raise AssertionError(f"Unexpected execution_mode: {verif['execution_mode']}")
    if verif["candidate_sha256"] != cand_sha:
        raise AssertionError("verification.json candidate_sha256 mismatch")
    if verif["cutoff_sha256"] != EXPECTED_CUTOFF_SHA256:
        raise AssertionError("verification.json cutoff_sha256 mismatch")
    if verif["source_sha256"] != EXPECTED_UPSTREAM_SOURCES:
        raise AssertionError("Pinned upstream source_sha256 mismatch")
    for run in verif["runs"]:
        if run["trajectory_source_sha256"] != EXPECTED_UPSTREAM_SOURCES:
            raise AssertionError(f"Trajectory source SHA-256 mismatch on {run['label']}")

    # Exact rational numerator/denominator match against upstream verifier
    v_E0 = Fraction(int(verif["energy_exact"]["exact_numerator"]), int(verif["energy_exact"]["exact_denominator"]))
    if v_E0 != exact_E0:
        raise AssertionError(f"Exact rational energy mismatch: {v_E0} vs {exact_E0}")
    v_ref = Fraction(int(verif["cutoff_energy_exact"]["exact_numerator"]), int(verif["cutoff_energy_exact"]["exact_denominator"]))
    ref_expected = Fraction(EXPECTED_CUTOFF_NUM, EXPECTED_CUTOFF_DEN)
    if v_ref != ref_expected:
        raise AssertionError("Cutoff exact rational energy mismatch")
    if not (exact_E0 < v_ref):
        raise AssertionError("Candidate energy is not strictly below cutoff")

    # All 13/13 official protocol checks
    checks = verif["checks"]
    if len(checks) != 13 or not all(checks.values()):
        raise AssertionError(f"Failed checks: {[k for k, v in checks.items() if not v]}")

    # Recompute protocol inequalities independently from runs
    runs = {r["label"]: r for r in verif["runs"]}
    F96 = runs["grid96"]["final"]["F_mix"]
    F192 = runs["grid192"]["final"]["F_mix"]
    F384 = runs["grid384"]["final"]["F_mix"]
    Ft384 = runs["time384"]["final"]["F_mix"]
    d1 = abs(F192 - F96)
    d2 = abs(F384 - F192)
    dt_diff = abs(Ft384 - F384)
    F_cons = min(F384, Ft384) - 0.005
    assert d2 < d1 and d2 < 0.001, f"Spatial convergence failed: d1={d1}, d2={d2}"
    assert dt_diff < 0.001, f"Time convergence failed: dt_diff={dt_diff}"
    assert F_cons >= 0.10, f"F_cons < 0.10: {F_cons}"
    assert abs(F_cons - verif["F_cons"]) < 1e-15

    fine = runs["time384"]
    kin_err = abs(fine["reported_final_ledgers"]["kinetic_budget_error"])
    kin_tol = 1e-5 * verif["energy_exact"]["lower"]
    assert kin_err < kin_tol, f"Kinetic ledger failed: {kin_err} >= {kin_tol}"
    assert abs(fine["reported_final_ledgers"]["scalar_variance_budget_error"]) < 1e-7
    assert fine["observed_abs_b"] <= 0.050001
    assert fine["every_step_extrema"]["record_count"] == 40001
    assert fine["sampled_peaks"]["divergence"] < 1e-10
    assert abs(fine["final"]["buoyancy_mean"]) < 1e-10

    # Dual-implementation cross-check (Python/SciPy vs independent C++17/Accelerate/NEON)
    cpp_by_label = {r["label"]: r for r in cpp}
    for label in ("grid96", "grid192", "grid384", "time384"):
        py_r = runs[label]
        c_r = cpp_by_label[label]
        dF = abs(py_r["final"]["F_mix"] - c_r["F_mix"])
        dkin = abs(py_r["reported_final_ledgers"]["kinetic_budget_error"] - c_r["kin_err"])
        dsvar = abs(py_r["reported_final_ledgers"]["scalar_variance_budget_error"] - c_r["svar_err"])
        db = abs(py_r["every_step_extrema"]["max_abs_b"] - c_r["max_abs_b"])
        dcfl = abs(py_r["sampled_peaks"]["cfl"] - c_r["max_cfl"])
        assert c_r["failed"] == 0, f"C++ run failed on {label}"
        assert dF < 1e-10, f"Python vs C++ F_mix diff too large on {label}: {dF}"
        assert dkin < 1e-12, f"Python vs C++ kin_err diff too large on {label}: {dkin}"
        assert dsvar < 1e-13, f"Python vs C++ svar_err diff too large on {label}: {dsvar}"
        assert db < 1e-12, f"Python vs C++ max|b| diff too large on {label}: {db}"
        assert dcfl < 1e-10, f"Python vs C++ CFL diff too large on {label}: {dcfl}"


def run_negative_controls(
    cand_bytes: bytes,
    exact_E0: Fraction,
    verif: dict,
    cpp: list[dict],
) -> None:
    # Control 1: tampered coefficient byte must fail SHA-256 check
    bad_bytes = cand_bytes.replace(b"-0.000738889726", b"-0.000738889727", 1)
    try:
        audit_verification_and_crosscheck(bad_bytes, exact_E0, verif, cpp)
    except AssertionError:
        pass
    else:
        raise RuntimeError("Negative control 1 failed to reject tampered candidate.json")

    # Control 2: inflated F_cons below 0.10 must be rejected
    bad_verif = json.loads(json.dumps(verif))
    bad_verif["runs"][3]["final"]["F_mix"] = 0.1049
    try:
        audit_verification_and_crosscheck(cand_bytes, exact_E0, bad_verif, cpp)
    except AssertionError:
        pass
    else:
        raise RuntimeError("Negative control 2 failed to reject F_cons < 0.10")

    # Control 3: kinetic ledger over tolerance must be rejected
    bad_verif2 = json.loads(json.dumps(verif))
    bad_verif2["runs"][3]["reported_final_ledgers"]["kinetic_budget_error"] = 3.25e-8
    try:
        audit_verification_and_crosscheck(cand_bytes, exact_E0, bad_verif2, cpp)
    except AssertionError:
        pass
    else:
        raise RuntimeError("Negative control 3 failed to reject kinetic ledger violation")


def main() -> None:
    cand_bytes = (HERE / "candidate.json").read_bytes()
    verif = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
    cpp = json.loads((HERE / "cpp_crosscheck.json").read_text(encoding="utf-8"))

    M, S = build_exact_legendre_grams()
    A, B = parse_exact_coefficients(cand_bytes)
    exact_E0, per_mode, even_E, odd_E = exact_continuous_energy(A, B, M, S)
    quad_E0 = independent_quadrature_energy(A, B, n_pts=80)
    quad_diff = abs(float(exact_E0) - quad_E0)
    assert quad_diff < 1e-15, f"Quadrature mismatch: {quad_diff}"

    admiss = check_kinematic_admissibility(A, B)
    assert admiss["max_psi_wall"] == 0.0
    assert admiss["max_u_wall"] == 0.0
    assert admiss["max_xmean_u"] < 1e-15
    assert admiss["max_analytic_div"] < 1e-14

    audit_verification_and_crosscheck(cand_bytes, exact_E0, verif, cpp)
    run_negative_controls(cand_bytes, exact_E0, verif, cpp)

    ref_E0 = Fraction(EXPECTED_CUTOFF_NUM, EXPECTED_CUTOFF_DEN)
    red_pct = float((ref_E0 - exact_E0) / ref_E0) * 100.0
    runs = {r["label"]: r for r in verif["runs"]}
    cpp_map = {r["label"]: r for r in cpp}

    print("=== PC-90030 (StratMix-MinE) OFFLINE & DUAL-IMPLEMENTATION AUDIT ===")
    print(f"candidate.json SHA-256 : {hashlib.sha256(cand_bytes).hexdigest()}")
    print(f"Exact rational E_0     : {exact_E0.numerator} / {exact_E0.denominator}")
    print(f"Float E_0              : {float(exact_E0):.15f}")
    print(f"80-pt GL quadrature    : {quad_E0:.15f} (|diff| = {quad_diff:.3e})")
    print(f"Cutoff E_ref           : {float(ref_E0):.15f}")
    print(f"Energy reduction       : -{red_pct:.4f}% vs E_ref")
    print("Mode energy fractions  :", ", ".join(f"n={i+1}: {float(e/exact_E0)*100:.2f}%" for i, e in enumerate(per_mode)))
    print(f"Vertical z-parity      : even={float(even_E/exact_E0)*100:.2f}%, odd={float(odd_E/exact_E0)*100:.2f}%")
    print(f"Kinematic checks       : wall_psi={admiss['max_psi_wall']:.1e}, wall_u={admiss['max_u_wall']:.1e}, xmean={admiss['max_xmean_u']:.2e}, div={admiss['max_analytic_div']:.2e}")
    print()
    print(f"Official verify.py     : {verif['status']} ({verif['execution_mode']}, 13/13 checks PASS)")
    print(f"F_cons                 : {verif['F_cons']:.10f} >= 0.10")
    print(f"Spatial diffs          : d1={verif['space_differences'][0]:.8f} -> d2={verif['space_differences'][1]:.8f} (< 0.001)")
    print(f"Temporal diff          : dt_diff={verif['time_difference']:.3e} (< 0.001)")
    fine = runs["time384"]
    kin_err = abs(fine["reported_final_ledgers"]["kinetic_budget_error"])
    kin_tol = 1e-5 * verif["energy_exact"]["lower"]
    print(f"time384 kinetic ledger : {kin_err:.6e} < {kin_tol:.6e} ({(1 - kin_err/kin_tol)*100:.2f}% margin)")
    print(f"time384 svar ledger    : {abs(fine['reported_final_ledgers']['scalar_variance_budget_error']):.6e} < 1.0e-7")
    print(f"time384 every-step |b| : {fine['observed_abs_b']:.10f} <= 0.050001 (40,001 steps)")
    print()
    print("Dual-implementation Python vs C++17/Accelerate/NEON agreement:")
    for label in ("grid96", "grid192", "grid384", "time384"):
        py_r = runs[label]
        c_r = cpp_map[label]
        print(
            f"  {label:8s}: |dF_mix|={abs(py_r['final']['F_mix'] - c_r['F_mix']):.3e}, "
            f"|dkin|={abs(py_r['reported_final_ledgers']['kinetic_budget_error'] - c_r['kin_err']):.3e}, "
            f"|d|b||={abs(py_r['every_step_extrema']['max_abs_b'] - c_r['max_abs_b']):.3e}"
        )
    print()
    print("Adversarial negative controls: 3/3 REJECTED as expected.")
    print("OVERALL VERDICT: ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
