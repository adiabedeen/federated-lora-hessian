from __future__ import annotations
import math


class RenyiDPAccountant:
    """Tracks Rényi Differential Privacy (RDP) loss across subsampled Gaussian rounds."""

    def __init__(self, noise_multiplier: float, sample_rate: float, delta: float = 1e-5) -> None:
        if noise_multiplier <= 0.0:
            raise ValueError("noise_multiplier must be positive")
        if not (0.0 < sample_rate <= 1.0):
            raise ValueError("sample_rate must be in (0, 1]")
        self.sigma = noise_multiplier
        self.q = sample_rate
        self.delta = delta
        self.orders = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0, 32.0, 64.0]
        self.rdp_totals = [0.0 for _ in self.orders]

    def step(self, steps: int = 1) -> None:
        for idx, alpha in enumerate(self.orders):
            # Upper bound on subsampled Gaussian mechanism RDP
            per_step = (self.q ** 2) * alpha / (2.0 * (self.sigma ** 2))
            self.rdp_totals[idx] += steps * per_step

    def get_epsilon(self) -> tuple[float, float]:
        best_eps = float("inf")
        best_order = self.orders[0]
        for alpha, rdp in zip(self.orders, self.rdp_totals):
            eps = rdp + math.log(1.0 / self.delta) / (alpha - 1.0)
            if eps < best_eps:
                best_eps = eps
                best_order = alpha
        return best_eps, best_order
