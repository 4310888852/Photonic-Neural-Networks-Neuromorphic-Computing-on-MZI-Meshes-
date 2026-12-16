photonic-nn

**Photonic neural networks and neuromorphic computing on Reck / Clements MZI meshes** — NumPy only, closed-form, runs on a laptop or free Google Colab.

[![tests](https://github.com/<your-user>/photonic-nn/actions/workflows/tests.yml/badge.svg)](https://github.com/<your-user>/photonic-nn/actions)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-user>/photonic-nn/blob/main/notebooks/Photonic_Neural_Network_Neuromorphic.ipynb)
[![Open optimization notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-user>/photonic-nn/blob/main/notebooks/Optimization_Toolbox.ipynb)
[![Open all-optical notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-user>/photonic-nn/blob/main/notebooks/AllOptical_and_InSitu.ipynb)
[![Open adjoint notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-user>/photonic-nn/blob/main/notebooks/Adjoint_and_Activations.ipynb)

This project extends a closed-form Reck/Clements unitary decomposition (replacing BFGS with analytical 2×2 solvers) into a full pipeline for **in-hardware inference on a photonic integrated circuit (PIC)**:

```
trained weights W ──SVD──► U · Σ · V†  ──► MZI mesh(V†) → attenuators(Σ/σmax) → MZI mesh(U) ──► coherent ReLU ──► next layer
                                                │
                       impairments: phase noise · insertion loss · DAC quantisation · output-phase error
```

## Features
- `mesh.py` – closed-form Reck & Clements decomposition, batched forward model with loss (exact reconstruction ~1e-14).
- `layers.PhotonicLinear` – real weight matrix → two meshes + attenuators; vectorised Monte-Carlo of hardware impairments.
- `network.MLP / PhotonicNet` – NumPy training (optional **hardware-aware weight-noise injection**) and its photonic twin.
- `snn.lif_run` – **neuromorphic** mode: photonic synapses + leaky integrate-and-fire neurons driven by signed Poisson spike trains.
- `optim.py` – **exact analytic phase gradients** through a mesh (checked against finite differences), **chip calibration** (gradient and black-box SPSA), **low-rank compression** helpers.
- `phasenet.PhaseNet` – a photonic classifier **trained directly on the MZI phases** (θ, φ, output phases, attenuators), with optional **noise-aware training**.
- `activations.py` + `alloptical.AllOpticalNet` – **all-optical activations** (saturable absorber, threshold gate, Kerr phase) acting on complex fields; photodetection only at the output; exact Wirtinger backprop.
- `insitu.py` – **gradient estimation from measurements only** on a simulated chip with static errors and detector noise: parameter-shift rule (exact for MZI meshes), subset shift, SPSA; `calibrate_insitu`.
- `insitu.grad_adjoint` – **in-situ adjoint backpropagation**: all phase gradients from 2N light injections (forward + backward light, on-chip taps), independent of the number of phase shifters.
- `activations.MicroringNotch / SOAGainSaturation` and `toydata` (circles, moons, spiral) – more activation models and nonlinear tasks where the activation actually matters.
- `AllOpticalNet.fit(tap_noise=..., tap_gain_sigma=...)` – **whole-network in-situ training** from noisy on-chip taps, plus `fit_spsa` as measurement-only baseline.
- Chip model with **thermal crosstalk** and **drift**; `track_drift` keeps a drifting chip tuned online from tap measurements.
- 52 unit tests, GitHub Actions CI, reproducible experiment scripts, `CHANGELOG.md`.

## Quick start
```bash
git clone https://github.com/<your-user>/photonic-nn && cd photonic-nn
pip install -e ".[dev]"
pytest -q
python experiments/run_all.py            # impairment study  (~15 s)
python experiments/run_optimization.py   # optimisation study (~1.5 min)
python experiments/run_alloptical_insitu.py  # all-optical + in-situ study (~5 min)
python experiments/run_crosstalk_drift.py     # crosstalk + drift study (~2 min)
python experiments/run_adjoint_toy.py --part insitu   # adjoint study (~1.5 min); other parts (toy, tapnet, plots): see script docstring
```
```python
from photonic_nn import MLP, PhotonicNet, load_digits_pca
Ftr, Fte, ytr, yte = load_digits_pca(16)
net  = MLP().fit(Ftr, ytr, epochs=100)
chip = PhotonicNet(net, "clements")
print(chip.accuracy(Fte, yte, B=100, sigma=0.03))   # 100 noisy chips, 0.03 rad phase error
```

## Results (digits, 16 modes, 3-layer net, 5 seeds; mean over seeds)
Ideal photonic network reproduces the software network exactly (96% accuracy, same predictions).

| impairment | Reck | Clements |
|---|---|---|
| phase error σ = 0.1 rad | **0.884** | 0.811 |
| 0.1 dB loss / coupler | 0.925 | **0.958** |
| 0.2 dB loss / coupler | 0.788 | **0.951** |
| 0.5 dB loss / coupler | 0.372 | **0.902** |

Takeaways (consistent across seeds and splits):
- **Insertion loss:** Clements is far more tolerant. Its paths have nearly equal length, so loss is almost uniform (a pure scale factor for bias-free ReLU); Reck's unequal paths distort the matrix.
- **Phase noise:** in this setup Reck was *more* tolerant than Clements. This is a result for this task/network size/noise model (independent Gaussian errors on every θ, φ), not a general claim.
- **Hardware-aware training** (weight-noise σ_w = 0.2) raises accuracy at σ = 0.1 rad from 0.81 to 0.85 for Clements.
- **Spiking classifier** (16→10 photonic synapses + LIF): 93.8% vs 94.7% for the same weights as a plain softmax readout.

| | |
|---|---|
| ![](docs/figures/phase_noise.png) | ![](docs/figures/insertion_loss.png) |
| ![](docs/figures/noise_aware_training.png) | ![](docs/figures/snn_raster.png) |

## Optimization results (3 seeds, mean)

**1. Calibration of static fabrication errors** (16 modes, Clements, errors σ = 0.05 rad on all phases). The programmed phases are re-optimised to minimise ‖M_chip − U‖_F.

| method | error before → after | cost |
|---|---|---|
| analytic gradient (Adam) | 0.676 → 0.0089 (76× lower) | 200 gradient calls |
| black-box SPSA | 0.676 → 0.154 (4.4× lower) | 8000 loss evaluations |

The gradient method needs access to gradient information (e.g. in-situ measurement); SPSA needs only a measured loss but is far slower.

**2. Direct phase-domain training vs SVD mapping** (test accuracy):

| phase error σ (rad) | 0 | 0.05 | 0.1 |
|---|---|---|---|
| SVD-mapped Clements | 0.959 | 0.938 | 0.811 |
| SVD-mapped Reck | 0.959 | 0.948 | **0.880** |
| PhaseNet (clean training) | 0.944 | 0.924 | 0.850 |
| PhaseNet (noise-aware, σ_train = 0.1) | 0.939 | 0.925 | 0.875 |

Direct phase training (817 controls) reaches ~94–95% on its own. Noise-aware training lifts accuracy at high noise (0.811 → 0.875 vs SVD-Clements) but costs about 2 points of clean accuracy, and in this setup it only matches, not beats, SVD-mapped Reck at σ = 0.1.

**3. Low-rank compression** (projected training, theoretical MZI count for 3 layers):

| rank | 6 | 8 | 10 | 16 (full) |
|---|---|---|---|---|
| MZIs | 450 | 552 | 630 | 690 |
| accuracy | 0.918 | 0.937 | 0.950 | 0.953 |

Rank 10 saves ~9% of MZIs at nearly no accuracy loss; rank 6 saves 35% for ~3.5 points.

| | |
|---|---|
| ![](docs/figures/opt_calibration.png) | ![](docs/figures/opt_phase_training.png) |
| ![](docs/figures/opt_lowrank.png) | |

## All-optical activations (3 seeds, 3 layers, 16 modes)

Photodetection happens only at the output (logits = |z|²); no electronic nonlinearity between layers.

| network | clean acc. | σ = 0.1 rad |
|---|---|---|
| coherent ReLU (opto-electronic reference) | **0.944** | **0.840** |
| linear + square-law detection (control) | 0.882 | 0.675 |
| saturable absorber | 0.877 | 0.704 |
| threshold gate | 0.894 | 0.693 |
| Kerr phase | 0.893 | 0.672 |

Honest reading of these numbers:
- All-optical nets are ~5 points below the opto-electronic ReLU network, and **their gains over the linear control (square-law detection alone is already nonlinear) are within seed noise (±1–3 points)**. On this small task the activation type is not a decisive factor; larger tasks/depths would be needed to separate them.
- Insertion loss matters for intensity-dependent activations. Uncompensated 0.3 dB/coupler: Kerr drops 0.893 → 0.839 (compensated: 0.873); the saturable absorber is more tolerant (0.877 → 0.859).

## Gradient estimation on a chip (measurements only)

Setting: 16-mode Clements chip, static phase errors σ = 0.05 rad, the experimenter can only program phases and read a noisy transfer matrix.

- **Parameter shift is exact** for MZI meshes: the matrix is linear in e^{iθ}, e^{iφ}, e^{iα}, so the loss is sinusoidal in every phase and dL/dp = [L(p+π/2) − L(p−π/2)]/2. Verified against the analytic gradient to 2e-15. Cost: 2 measurements per parameter (512 for 16 modes).
- Calibration with a budget of 20,480 matrix measurements (error 0.676 before):

| detector noise / entry | 0.001 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|
| parameter shift | **0.07** | **0.09** | **0.17** | 0.42 |
| subset shift (k = 32) | 0.28 | 0.36 | 0.48 | 0.82 |
| SPSA (32 avg) | 0.51 | 0.44 | 0.48 | 0.83 |

- Full parameter shift is the clear winner at equal measurement budget; subset shift and SPSA are cheaper per step but too noisy, and with a constant learning rate they drift upward after ~8,000 measurements. At detector noise ≥ 0.3 every estimator makes things worse than not calibrating.

| | |
|---|---|
| ![](docs/figures/aoc_activations.png) | ![](docs/figures/aoc_noise_loss.png) |
| ![](docs/figures/insitu_estimation.png) | ![](docs/figures/aoc_activation_curves.png) |

## In-situ adjoint backpropagation

Reciprocity means light sent backwards through the chip applies the *transpose* of the mesh. With the forward field f and backward (adjoint) field b read by an on-chip tap at a phase shifter, the gradient is simply dL/dp = Re(i·f·b). One forward + one backward pass over the N basis inputs therefore yields **every** gradient at once.

Cost unit: light injections (reading one matrix = N injections). 16-mode chip, static errors σ = 0.05 rad, 3 seeds:

| method | injections per gradient | max error vs analytic gradient (no noise) |
|---|---|---|
| **adjoint** | **48** (1 matrix read + 16 fwd + 16 bwd) | 5e-16 |
| parameter shift | 8,192 | 2e-15 |

Calibration at detector noise 0.01 per field: adjoint reaches error **0.094 with 7,200 injections**; parameter shift reaches 0.088 with 327,680 (≈45× more); SPSA only 0.44. With no detector noise adjoint reaches 0.014. Under heavy noise (0.3) all estimators are poor (adjoint gradient cosine 0.28, final error 0.88 > the uncalibrated 0.676).

Caveats: detector noise is modelled as additive Gaussian per field read-out; the adjoint source is formed from one noisy matrix read; tap calibration errors, finite extinction and non-reciprocity are not modelled.

![](docs/figures/adjoint_insitu.png)

## Whole-network in-situ training from noisy taps

The adjoint idea extends to deep networks: forward light gives the fields at every phase shifter, backward light (carrying the loss gradient through the activations) gives the adjoint fields, and each shifter's tap reads Re(i·f·b), summed over the minibatch. We simulate additive tap noise (relative to the rms field, so 1.0 = noise as large as the signal) and static tap-responsivity errors, and train the spiral task (N = 8, 3 layers, 218 controls, batch 32, 3 seeds). Cost per step in light injections: **adjoint 64**, SPSA 64, finite-difference gradients 13,952.

| training signal | Kerr phase | SOA saturation |
|---|---|---|
| exact gradients (reference) | 0.891 ± 0.016 | 0.871 ± 0.042 |
| taps, noise 0.1 | 0.890 | 0.861 |
| taps, noise 0.3 | 0.876 | 0.848 |
| taps, noise 1 | 0.884 | 0.737 |
| taps, noise 3 | 0.621 | 0.424 |
| taps, noise 0.3 + gain error 0.2 | 0.888 | 0.823 |
| taps, noise 0.3 + gain error 0.5 | 0.858 | 0.786 |
| SPSA, equal cost per step | 0.639 | 0.463 |

- Stochastic gradient descent averages zero-mean tap noise over many samples and steps, so training tolerates noise up to about the signal level for Kerr (SOA is more sensitive) and moderate static gain errors.
- At equal injection cost per step, tap-based adjoint training is far better than measurement-only SPSA (0.88 vs 0.64 for Kerr).
- Assumptions that favour the method: the backward pass through the nonlinear activation is assumed to be implemented exactly (physically non-trivial: it needs the activation's local derivative in the backward direction), taps are perfectly reciprocal, noise is zero-mean Gaussian, and the chip has no drift or thermal crosstalk. Treat the table as an upper bound for real hardware.

![](docs/figures/tapnet_training.png)

## Thermal crosstalk and drift

Real thermo-optic meshes are limited by two effects missing from the ideal model: **crosstalk** (each heater also warms its neighbours: actual = (I + C)·programmed + offsets, C_ij = c₀·exp(−d_ij/λ) on the mesh layout) and **drift** (offsets random-walk over time). 16-mode Clements chip, detector noise 0.01 per field, 3 chips.

**Calibrating with unknown crosstalk** (Frobenius error ‖M_chip − U‖; 0.71 is the error from the static offsets alone):

| crosstalk c₀ | 0 | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|---|
| uncalibrated | 0.71 | 4.99 | 7.34 | 5.19 | 5.89 |
| adjoint, 28,800 injections | 0.17 | 0.13 | 0.14 | 0.27 | 1.04 |
| parameter shift, 327,680 injections | 0.25 | 0.39 | 0.85 | 1.59 | 2.94 |

- Crosstalk of only 1–2% per neighbour is a far bigger error source than the static offsets (error 5–7 vs 0.7), because phases are O(π).
- The adjoint taps read gradients with respect to the *actual* phases. The gradient with respect to the programmed phases is (I + C)ᵀ times that, and C is unknown, but for small C the tap gradient is still a descent direction (measured cosine ≥ 0.99 at c₀ ≤ 0.1), so plain adjoint calibration works without knowing C, with ~11× fewer injections than parameter shift.
- Parameter shift is exact only without crosstalk (a programmed phase then moves several optical phases and the loss is no longer sinusoidal in it), so it degrades as c₀ grows.
- At c₀ = 0.1 (row-sum of C ≈ 0.56) calibration is only partly successful (error 1.04); very strong crosstalk needs a model of C or a different procedure.

**Online tracking of drift** (offsets random-walk 0.01 rad/step; 240 injections per step available; error averaged over 100 steps):

| drift per step | 0.003 | 0.01 | 0.03 |
|---|---|---|---|
| never re-tune | 0.35 | 1.11 | 2.99 |
| parameter shift (affordable roughly once per 34 steps) | 0.28 | 0.87 | 2.66 |
| **adjoint tracking (5 gradient steps/step)** | **0.12** | **0.22** | **0.65** |

With the same light budget, adjoint tracking holds a drifting chip near its calibrated state while parameter shift can barely keep up.

Caveats: crosstalk is modelled as a static linear, symmetric kernel; drift as an unbiased random walk; no hysteresis, nonlinearity of heaters or temperature-dependent coupling.

![](docs/figures/crosstalk_drift.png)

## Activation functions on nonlinear tasks (N = 8, 3 layers, 3 seeds, 100 epochs)

On the digits task the activation barely mattered, so I added 2-D problems that cannot be solved linearly (input = [x, y, 1], the constant being a coherent reference channel). Test accuracy:

| activation | circles | moons | spiral (3 classes) |
|---|---|---|---|
| linear + square-law detection | 0.999 | 0.872 | 0.346 |
| saturable absorber | 1.000 | 0.906 ± 0.127 | 0.790 |
| threshold gate | 0.999 | 0.600 ± 0.285 | 0.752 ± 0.176 |
| Kerr phase | 0.999 | **0.998** | **0.891** |
| microring notch | 0.999 | 0.996 | 0.879 |
| SOA gain saturation | 0.999 | **0.998** | 0.871 |
| coherent ReLU (opto-electronic) | 0.999 | 0.998 | 0.839 ± 0.047 |

- A nonlinear all-optical element **does** matter once the task needs it (spiral: 0.35 → 0.79–0.89).
- The threshold gate and (once) the saturable absorber failed to train on some seeds: weak fields are suppressed, so gradients vanish. This is a trainability issue, not a hardware limit.
- Do not read the ReLU row as "all-optical beats ReLU": with 120 epochs a single-seed run gave the ReLU network 0.94 on the spiral. Results on this tiny benchmark depend on epochs and initialisation.

| | |
|---|---|
| ![](docs/figures/toy_activations.png) | ![](docs/figures/toy_spiral_boundaries.png) |

## Repository layout
```
src/photonic_nn/   mesh.py layers.py network.py snn.py optim.py phasenet.py activations.py alloptical.py insitu.py toydata.py data.py
tests/             decomposition, layer, network, SNN tests
experiments/       run_all.py, run_optimization.py, run_alloptical_insitu.py, run_adjoint_toy.py, run_crosstalk_drift.py
notebooks/         Colab tutorials (impairments/SNN, optimization, all-optical + in-situ, adjoint + activations)
docs/figures/      generated plots
```

## Modelling assumptions and limitations
- Circuit-level simulation of ideal components; no electromagnetic, thermal-crosstalk or wavelength modelling; no hardware measurements.
- The reference network uses *homodyne detection + modulator ReLU* (opto-electronic); the all-optical variants use simple analytic nonlinearity models (no dynamics, no wavelength dependence).
- In-situ study estimates gradients of a *calibration* loss; parameter-shift is exact there but not for deep networks with nonlinear activations between meshes.
- Training and calibration are simulated; gradient calibration assumes gradient access, and low-rank MZI counts are formulas, not built meshes.
- Static errors in calibration are modelled as fixed i.i.d. Gaussian offsets.
- Phase errors are independent Gaussian; real chips have correlated errors.
- Small dataset (8×8 digits, PCA-16); conclusions may change for larger tasks.

## Roadmap
- PyTorch backend and larger models
- In-situ gradient measurement protocol (instead of assuming gradient access)
- Physical model of the backward pass through nonlinear activations; finite-extinction and heater-nonlinearity models
- Learning the crosstalk matrix C from tap data; joint network training with drift
- Larger real datasets (e.g. MNIST) once network access is available
- MNIST/Fashion-MNIST, convolution via Toeplitz mapping
- STDP-style on-chip learning, thermal crosstalk model

## License
MIT. Author: <Rasoul Kalhor>.
