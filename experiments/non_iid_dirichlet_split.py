from __future__ import annotations
import numpy as np
from fed_fisher.fisher_lora import ClientLoRAUpdate, fedavg_aggregate, fisher_weighted_aggregate
from fed_fisher.rdp_accountant import RenyiDPAccountant


def main() -> None:
    rng = np.random.default_rng(7)
    r, d_in, d_out = 8, 64, 64
    true_a = rng.normal(0.0, 0.2, size=(r, d_in))
    true_b = rng.normal(0.0, 0.2, size=(d_out, r))

    updates: list[ClientLoRAUpdate] = []
    for cid in range(6):
        # Clients specialize on disjoint rank subspaces (high Fisher on active ranks)
        active_rank = cid % r
        fisher_a = np.full((r, d_in), 0.05)
        fisher_b = np.full((d_out, r), 0.05)
        fisher_a[active_rank, :] = 5.0
        fisher_b[:, active_rank] = 5.0

        noise_scale = np.where(fisher_a > 1.0, 0.02, 0.45)
        lora_a = true_a + rng.normal(0.0, noise_scale)
        lora_b = true_b + rng.normal(0.0, np.where(fisher_b > 1.0, 0.02, 0.45))

        updates.append(
            ClientLoRAUpdate(
                client_id=f"client_{cid}",
                num_samples=200 + 25 * cid,
                lora_a=lora_a,
                lora_b=lora_b,
                fisher_a=fisher_a,
                fisher_b=fisher_b,
            )
        )

    avg_a, avg_b = fedavg_aggregate(updates)
    fis_a, fis_b = fisher_weighted_aggregate(updates)

    true_delta_w = true_b @ true_a
    err_fedavg = float(np.linalg.norm((avg_b @ avg_a) - true_delta_w))
    err_fisher = float(np.linalg.norm((fis_b @ fis_a) - true_delta_w))

    accountant = RenyiDPAccountant(noise_multiplier=1.2, sample_rate=0.5, delta=1e-5)
    accountant.step(steps=20)
    eps, opt_alpha = accountant.get_epsilon()

    print(f"Frobenius reconstruction error (FedAvg):      {err_fedavg:.4f}")
    print(f"Frobenius reconstruction error (Fed-Fisher):  {err_fisher:.4f}")
    print(f"20-round RDP privacy budget: eps={eps:.3f} at alpha={opt_alpha}")


if __name__ == "__main__":
    main()
