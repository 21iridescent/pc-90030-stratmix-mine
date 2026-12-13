# PC-90030 (`StratMix-MinE`) — Optimal Localized Orr Wavepacket (`E_0 = 0.00324`, -54.92%)

This repository contains a verified numerical upper-bound construction for **OpenRSI Physics Commons Problem PC-90030** (Issue [#406](https://github.com/OpenRSI-Foundation/physics-commons/issues/406): *Minimum initial disturbance energy for a prescribed irreversible-mixing target*).

Using an exact discrete reverse-mode adjoint of the moving-frame MAC finite-volume Boussinesq solver paired with Riemannian L-BFGS on the exact continuous-energy sphere $S^{207}(E_0)$, we construct a multi-wavenumber, pycnocline-localized, vertically asymmetric Orr wavepacket (`candidate.json`) with exact rational continuous initial kinetic energy

$$E_0 = \frac{1827607466311671086863873670338297}{564076378490625000000000000000000000} \approx 0.003240000000004,$$

reducing the required initial energy by **54.9217%** below the revision-2 calibrated cutoff ($E_{\text{ref}} = 0.0071875$, `calibrated_reference.json`).

> **Scope note:** This result establishes a strongly improved, independently reproducible numerical upper bound on $E_*$ under the frozen PC-90030 numerical verification protocol (`passes_frozen_numerical_protocol`, 13/13 checks). It does not claim a global minimum or a rigorous PDE error certificate.

---

## Verified 4-Grid Protocol Results & Dual-Implementation Cross-Check

Run with the unmodified pinned upstream verifier (`verify.py`, SHA-256 `910abfadfce121fa1ebfe868ae78531ad0c498b98080971b6de21a4df26eb7f4`) via `--run --frame-speed 1 --cutoff calibrated_reference.json` (`fresh_independent_DNS`) and cross-checked across all 4 grids with our independent C++17 / Accelerate / NEON implementation (`fast_solver.cpp`):

| Grid | $\Delta t$ | $F_{\text{mix}}(100)$ (Official Python) | $F_{\text{mix}}(100)$ (Independent C++) | $|\Delta F_{\text{mix}}|$ | Every-step $\max|b|$ | Peak CFL | Kinetic Ledger Error | Scalar-Var Ledger Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `grid96` (96×192) | `0.005` | `0.1016731150` | `0.1016731150` | `6.02e-12` | `0.069326003` | `0.1806` | `1.3151e-07` | `1.6464e-08` |
| `grid192` (192×384) | `0.005` | `0.1049551553` | `0.1049551553` | `8.76e-12` | `0.055715189` | `0.3840` | `1.2862e-07` | `1.7392e-08` |
| `grid384` (384×768) | `0.005` | `0.1052975932` | `0.1052975932` | `1.84e-11` | `0.050000193` | `0.7806` | `1.2835e-07` | `1.7811e-08` |
| **`time384` (384×768)** | **`0.0025`** | **`0.1052969480`** | **`0.1052969480`** | **`2.00e-11`** | **`0.050000200`** | **`0.3903`** | **`3.0634e-08`** | **`4.4565e-09`** |

- **Conservative mixing fraction:** $F_{\text{cons}} = \min(F_{\text{grid384}}, F_{\text{time384}}) - 0.005 = \mathbf{0.1002969480} \ge 0.10$.
- **Spatial & temporal convergence:** $d_1 = 0.00328204 \to d_2 = 0.00034244 < 0.001$; $|\Delta F_{\Delta t}| = 6.45 \times 10^{-7} < 0.001$.
- **Finest-run tolerances (`time384`, 40,001 steps):**
  - Kinetic budget error `3.0634e-08 < 3.2400e-08` (`5.45%` safety margin);
  - Scalar-variance budget error `4.4565e-09 < 1.0e-7`;
  - Every-step $\max|b| = 0.0500001997 \le 0.050001$; peak divergence `6.70e-14 < 1e-10`; final buoyancy mean `4.46e-16 < 1e-10`;
  - Independent histogram enclosure PASS (`half_width = 3.36e-5 < 1e-4`), subcell sorting diff `4.96e-7 < 1e-4`, heat control diff `7.38e-7 < 1e-5`.
- **Exact energy cross-check:** Pure-rational Legendre Gram energy matches 80-point Gauss–Legendre quadrature to `4.77e-18`.

---

## Repository Contents

- [`candidate.json`](candidate.json) — 208-coefficient rational streamfunction input (SHA-256 `2ef5f23d55b2c12f4c526719084a40fec351cf24db86d0f8e71eddbd6309dee9`).
- [`verification.json`](verification.json) — Fresh official `verify.py --run` receipt (path-only redacted `"candidate.json"`; original unredacted SHA-256 `1211c1c30ed924b48bbd17212a6744a829f6838f2f373fd4c7d67826e367618b`, public redacted SHA-256 `8447ee3413d944c597213b798288ec0bbc16d98dbfdcd43bc0600d89712935f0`, zero numerical changes).
- [`cpp_crosscheck.json`](cpp_crosscheck.json) — Independent C++17 / Accelerate / NEON full-4-grid trajectory verification output.
- [`verify_all.py`](verify_all.py) — Standalone offline audit script (pure-rational energy, 80-pt Gauss–Legendre quadrature, kinematic boundary/divergence checks, full protocol audit, dual-implementation diff check, and 3 adversarial negative controls).
- [`fast_solver.cpp`](fast_solver.cpp) & [`adjoint_opt.py`](adjoint_opt.py) — Independent C++17 forward + exact discrete reverse-mode adjoint solver and Riemannian L-BFGS optimizer on $S^{207}(E_0)$.
- [`paper.pdf`](paper.pdf) — Complete technical report with physical analysis, adjoint derivation, and verification tables.
- [`report.html`](report.html) — Self-contained interactive Chinese H5 visual report.
- [`figures/`](figures/) — Publication figures (`fig1_structure_spectrum.png`, `fig2_mixing_fields.png`, `fig3_convergence_ledgers.png`).
- [`trace/redacted_trace.md`](trace/redacted_trace.md) — Redacted AI-assisted search & verification trace.
- [`verification.txt`](verification.txt) & [`SHA256SUMS`](SHA256SUMS) — Captured offline audit output and file checksums.

---

## Quick Verification & Full Fresh Reproduction

1. **Instant offline & dual-implementation audit (< 1 s):**
   ```bash
   python3 -I verify_all.py
   shasum -a 256 -c SHA256SUMS
   ```

2. **Full fresh DNS reproduction using the pinned upstream benchmark (`ShuaiMeng0601/f7391d4b...`, rev `816ab2b6ca0274acecb1bfd5ae4bf63ea0eaa734`):**
   ```bash
   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
   python3 /path/to/pc90030_bench/verify.py \
     ./candidate.json /tmp/pc90030_repro_run \
     --run --frame-speed 1 \
     --cutoff /path/to/pc90030_bench/calibrated_reference.json
   ```

---

## Attribution & License

- **Contributor:** 李文韬 | Independent researcher | | 21iridescent | solver
- **License:** Code under Apache-2.0; writeup and figures under CC BY 4.0.
