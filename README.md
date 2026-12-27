# 1D antireflection coating with physics-informed neural networks

Bachelor thesis code. It models a plane wave passing from air through a
single coating layer into a substrate (relative permittivity 11.7), with the
coating designed as a quarter-wave layer at 150 GHz. Physics-informed neural
networks (PINNs) solve for the electric field and are compared with the
analytic solution.

## Setup

Python 3.10 or newer is required.

```
pip install -r requirements.txt
```

This may install the CPU version of PyTorch. For GPU training, install PyTorch
first with the command from <https://pytorch.org/get-started/locally/>.

## Code

| File | Purpose |
| --- | --- |
| `physics.py` | Analytic solution, quarter-wave design and error measure |
| `physics_plot.py` | Plots of the analytic solution |
| `full_domain.py` | PINN covering air, coating and substrate |
| `hybrid_baseline.py` | PINN inside the coating only, with analytic waves outside |
| `hybrid_optimization.py` | Hybrid PINN with dynamic loss weights, adaptive sampling, learning-rate schedule and L-BFGS |
| `inverse.py` | Recovers the coating's refractive index, thickness and position from noisy synthetic field data |
| `run_hybrid_ablation.py` | Ablation study of the hybrid PINN: 5 configurations, 3 seeds |
| `run_frequency_sweep.py` | Both forward PINNs at 0.90 to 1.10 times the design frequency |
| `checkpoint_metadata.py` | Records and checks the settings of saved models |

## Reproducing the results

Fill in the last column with the figure and table numbers used in the thesis.

| Command | Output | Thesis figure/table |
| --- | --- | --- |
| `python physics_plot.py` | On screen | |
| `python full_domain.py` | On screen | |
| `python hybrid_baseline.py` | On screen | |
| `python hybrid_optimization.py` | On screen | |
| `python inverse.py` | On screen | |
| `python run_hybrid_ablation.py` | `ablation_results/` | |
| `python run_frequency_sweep.py` | `frequency_sweep_results/` | |

These commands load the trained models in `checkpoints/` and do not retrain.
Add `--force-retrain` to the two `run_` scripts to train from scratch, which
overwrites the saved models. For a single solver, call
`main({"force_retrain": True})`.

## Checkpoints

Each `checkpoints/**/name.pt` has a `name.json` next to it with its training
settings, seed, training time and git commit. Loading stops with an error if
the requested training settings differ. To train a variant, set a new
`checkpoint_path` or retrain; do not edit the JSON file by hand.

Records containing a `note` were reconstructed from the git history, because
those models were trained before settings were saved. A training time of `null`
was never recorded. `checkpoints/inverse_model.pt` belongs to an earlier
version of `inverse.py` and cannot be loaded by the current code.
