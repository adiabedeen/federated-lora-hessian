# federated-lora-hessian

Curvature-preconditioned Federated LoRA aggregation using diagonal empirical Fisher Information matrices and Rényi Differential Privacy (RDP) budget accounting.

## Problem & Formulation
Uniform federated averaging (`FedAvg`) treats all adapter coordinates identically across heterogeneous clients, causing destructive subspace interference when clients specialize on distinct task distributions. Weighting each client update by its diagonal empirical Fisher information $F_i$ preserves high-curvature parameters while damping noisy updates along flat directions.

## Running Experiments
```bash
pip install -e ".[dev]"
pytest -v
python experiments/non_iid_dirichlet_split.py
```
