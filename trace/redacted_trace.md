# Redacted Research & Optimization Trace — PC-90030 (StratMix-MinE)

This document summarizes the AI-assisted computational research trajectory that discovered and verified `candidate.json` (`E_0 = 0.003240000000004`, **-54.92%** below the calibrated reference cutoff `E_ref = 0.0071875`) for Physics Commons problem **PC-90030** (Issue #406). Local filesystem paths, host identifiers, and personal metadata have been redacted; all numerical quantities, algorithm choices, failure modes, and verification checkpoints are reported faithfully.

---

## Stage 0 — Pinned Benchmark Intake & Protocol Analysis
- Fetched the pinned revision-2 upstream bundle (`ShuaiMeng0601/f7391d4b...`, revision `816ab2b6ca0274acecb1bfd5ae4bf63ea0eaa734`, 105 files) and verified SHA-256 checksums of `solver.py`, `coefficients.py`, `verify.py`, `solver_moving_frame.py`, `solver_banded.py`, and `calibrated_reference.json`.
- Analyzed the 208-dimensional divergence-free, no-slip streamfunction control space
  $$\psi_0(x,z) = (1-z^2)^2 \sum_{n=1}^8 \sum_{m=0}^{12} [A_{nm}\cos(nx/2) + B_{nm}\sin(nx/2)] P_m(z)$$
  and identified why the calibrated reference (`E_ref = 0.0071875`, single streamwise mode $n=3$ with unlocalized quadratic phase $\cos(-6z^2)$) achieved only $F_{\text{mix}}/E_0 \approx 15.9$: substantial initial kinetic energy sits near the no-slip walls $|z| > 0.6$ where viscous dissipation is high and the initial pycnocline ($\delta = 0.025$) has negligible buoyancy gradient.

## Stage 1 — Independent C++17 Solver & Exact Discrete Reverse-Mode Adjoint
- Built an independent C++17 / Apple Accelerate (`vDSP_DFT_zrop`) / NEON implementation (`fast_solver.cpp`) of the identical staggered MAC finite-volume moving-frame ($c=1$) SBDF2 coupled-Stokes Boussinesq discretization.
- Exploited complex phase rotation $\tilde{u}_k = e^{-i\theta_k} u_k$ to convert each complex banded Stokes system ($kl=3, ku=3$) into a real banded system paired across wavenumbers via 2-wide SIMD.
- Validated forward trajectory against upstream Python `MovingChannel` on `calibrated_reference.json` (`96x192`, `dt=0.005`, 20,000 steps): `|dF_mix| = 6.02e-12`, `|dkin_err| = 3.49e-13`, `|dmax|b|| = 3.45e-14`.
- Proved that the discrete coupled Stokes + Neumann buoyancy diffusion step is self-adjoint on $(u, w, b)$ under the sign-flipped inner product $\text{diag}(I, I, -I)$, and derived the exact terminal gradient of sorted background potential energy $\partial B / \partial b_{j,i} = -z_{\text{sorted}}(\text{rank}(b_{j,i})) / N$.
- Implemented 2-level checkpointed exact reverse-mode discrete adjoint (`adjoint_opt.py` + `fast_solver.cpp`) and verified the full 208-D gradient against central finite differences over 10,000 nonlinear steps (`48x96`, `dt=0.01`, $T=100$): relative error `5.39e-8` at $\epsilon = 10^{-7}$.

## Stage 2 — Physics Screening & 6-Basin Global Search
- Screened 226 structured initial seeds (single-mode Orr $n=1\dots 8$, $z$-localized Orr $e^{-\alpha z^2}$, odd-$z$ asymmetric modes, coherent $(x,z)$ wavepackets, and linear Galerkin buoyancy-$L^2$/$H^1$ optimal modes) at $E_0 = 0.005$: $z$-localized higher-wavenumber Orr modes ($n = 5\dots 8$) immediately jumped from $F_{\text{mix}}(96) = 0.0664$ (reference) to $0.1116$ before any optimization.
- Parameterized the exact continuous-energy sphere $S^{207}(E_0)$ via Cholesky factors of the exact Legendre energy Gram matrices (`S + k_n^2 M`), and ran Riemannian L-BFGS with geodesic retraction and exact parallel transport from 6 completely distinct basins at $E_0 = 0.0030$ (random noise, `bH1` packet, low-$n$ packet, high-$n$ packet, subharmonic `4+6+8`, and localized Orr).
- Five distinct starts converged to the identical optimum ($F_{\text{mix}}(64) = 0.092127$, projected gradient norm $8.3 \times 10^{-5}$): a spatially localized, vertically asymmetric Orr wavepacket.

## Stage 3 — Protocol Failure Mode Discovery (CFL & Kinetic Ledger) & Remedy
- **Critical discovery / failed candidate class:** Evaluating the unconstrained 1-packet optimum on `384x768, dt=0.005` revealed a protocol barrier: because $\Delta t / \Delta z = 1.92$ on `grid384`, an overly narrow single-lobe packet violated the hard runtime guard `cfl <= 0.80` (`cfl = 0.903`) during the transient Orr amplification peak near $t \approx 2.0\text{--}2.5$.
- Comparing multi-packet symmetry subspaces (`2pkt_2468`, `3pkt_36`, `4pkt_48`, `pure_n5..n8`) and annealing from higher energies ($E_0 = 0.0050, 0.0075, 0.0100$) showed both that no lower-energy chaotic 2D subcritical bypass exists at $Re = 500$ ($F_{\max}/E_0 \approx 32.5\text{--}33.0$) and that a **narrow-band modulated wavepacket** (~89% energy in $n \in \{5,6,7,8\}$, peaked at $n=6$, with ~6% $n \in \{1,2\}$ envelope modulation and ~7% odd-$z$ parity) preserves $F_{\text{mix}}/E_0 \approx 32.5$ while staying strictly inside `cfl(384) < 0.78 < 0.80` and `max|b|(384) <= 0.0500002 <= 0.050001`.

## Stage 4 — Direct `192x384` Adjoint Polishing & Pareto Selection
- Polished directly on `192x384, dt=0.005` with an active CFL guard (`cfl192 <= 0.376`), producing two neighboring optima (`f5_192` and `f31_192`, cosine similarity `0.9617`).
- Forming a 70/30 spherical Pareto blend at exact continuous energy $E_0 = 0.003240000000004$ (and a wider-margin backup at $E_0 = 0.003249999999987$), rounding to clean 12-decimal rational JSON coefficients, and auditing the `dt = 0.005 -> 0.0025` kinetic-ledger scaling factor (`4.185x`) confirmed >5% margin below the strict `time384` tolerance `1e-5 * E_0`.

## Stage 5 — Fresh Official Verification & Independent Full-Trajectory Cross-Check
- Executed the unmodified upstream verifier (`verify.py --run --frame-speed 1 --cutoff calibrated_reference.json`) from a clean output directory with single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1`):
  - Status: **`passes_frozen_numerical_protocol`** (`fresh_independent_DNS`, **13/13 checks PASS**).
  - `F_cons = 0.1002969480 >= 0.10`, `d1 = 0.00328204 -> d2 = 0.00034244 < 0.001`, `dt_diff = 6.45e-7 < 0.001`, `max|b| = 0.0500001997 <= 0.050001` across all 40,001 steps, `kinetic_budget_error = 3.063e-8 < 3.240e-8` (5.45% margin), `scalar_variance_budget_error = 4.456e-9 < 1e-7`.
- Independently executed all 4 protocol grids (`grid96`, `grid192`, `grid384`, and 40,000-step `time384`) using our separate C++17 / Accelerate / NEON implementation (`fast_solver.cpp`):
  - Full-trajectory agreement at $T=100$: `|dF_mix| <= 2.00e-11`, `|dkin_err| <= 6.33e-13`, `|dmax|b|| <= 5.19e-14`.
- As a robustness check, the slightly wider-margin backup candidate at $E_0 = 0.00325$ (-54.78%) also passed all 13/13 checks under fresh `verify.py --run` (`F_cons = 0.1003145760`, `kin_err = 3.044e-8 < 3.250e-8`).
- Applied path-only redaction to the 4 `config.coefficients` entries in `verification.json` (`"candidate.json"`), recording both original and redacted SHA-256 digests with zero numerical edits.
