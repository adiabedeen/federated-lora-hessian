from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClientLoRAUpdate:
    client_id: str
    num_samples: int
    lora_a: np.ndarray      # Shape: (r, d_in)
    lora_b: np.ndarray      # Shape: (d_out, r)
    fisher_a: np.ndarray    # Diagonal empirical Fisher for A, shape: (r, d_in)
    fisher_b: np.ndarray    # Diagonal empirical Fisher for B, shape: (d_out, r)


def fedavg_aggregate(updates: list[ClientLoRAUpdate]) -> tuple[np.ndarray, np.ndarray]:
    """Standard sample-count weighted FedAvg baseline over LoRA factors."""
    total_samples = sum(u.num_samples for u in updates)
    agg_a = sum((u.num_samples / total_samples) * u.lora_a for u in updates)
    agg_b = sum((u.num_samples / total_samples) * u.lora_b for u in updates)
    return np.asarray(agg_a), np.asarray(agg_b)


def fisher_weighted_aggregate(
    updates: list[ClientLoRAUpdate],
    damping: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Curvature-preconditioned federated LoRA aggregation:
    W_global = (sum_i n_i * F_i * W_i) / (sum_i n_i * F_i + damping)
    Preserves high-curvature client subspaces under non-IID data heterogeneity.
    """
    num_a = np.zeros_like(updates[0].lora_a, dtype=np.float64)
    den_a = np.full_like(updates[0].lora_a, damping, dtype=np.float64)

    num_b = np.zeros_like(updates[0].lora_b, dtype=np.float64)
    den_b = np.full_like(updates[0].lora_b, damping, dtype=np.float64)

    for u in updates:
        w = float(u.num_samples)
        num_a += w * u.fisher_a * u.lora_a
        den_a += w * u.fisher_a

        num_b += w * u.fisher_b * u.lora_b
        den_b += w * u.fisher_b

    return num_a / den_a, num_b / den_b
