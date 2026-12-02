import numpy as np
from fed_fisher import ClientLoRAUpdate, RenyiDPAccountant, fedavg_aggregate, fisher_weighted_aggregate


def test_fisher_aggregation_suppresses_high_noise_uninformative_client() -> None:
    u1 = ClientLoRAUpdate(
        client_id="c1",
        num_samples=100,
        lora_a=np.ones((2, 4)),
        lora_b=np.ones((4, 2)),
        fisher_a=np.full((2, 4), 10.0),
        fisher_b=np.full((4, 2), 10.0),
    )
    u2 = ClientLoRAUpdate(
        client_id="c2",
        num_samples=100,
        lora_a=np.full((2, 4), 9.0),
        lora_b=np.full((4, 2), 9.0),
        fisher_a=np.full((2, 4), 0.01),
        fisher_b=np.full((4, 2), 0.01),
    )
    avg_a, _ = fedavg_aggregate([u1, u2])
    fis_a, _ = fisher_weighted_aggregate([u1, u2])
    assert np.mean(np.abs(fis_a - 1.0)) < np.mean(np.abs(avg_a - 1.0))


def test_rdp_accountant_monotonicity() -> None:
    acc = RenyiDPAccountant(noise_multiplier=1.0, sample_rate=0.2)
    acc.step(5)
    eps_5, _ = acc.get_epsilon()
    acc.step(10)
    eps_15, _ = acc.get_epsilon()
    assert eps_15 > eps_5
