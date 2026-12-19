"""DPM-Solver++ (2M) schedule used by the Ref-LDM denoiser."""

import numpy as np
import pytest

from app.processors.models_processor import ModelsProcessor

ALPHAS_CUMPROD = np.cumprod(1.0 - np.linspace(0.0015**0.5, 0.0195**0.5, 1000) ** 2)


@pytest.mark.parametrize("steps", [1, 2, 6, 20, 100])
def test_timesteps_are_ascending_and_in_range(steps):
    timesteps = ModelsProcessor.make_dpm_timesteps(steps, ALPHAS_CUMPROD)
    assert 1 <= len(timesteps) <= steps
    assert timesteps.max() == 900 and timesteps.min() >= 1
    assert (np.diff(timesteps) > 0).all()


@pytest.mark.parametrize("steps", [2, 6, 20, 100])
def test_exact_x0_prediction_follows_the_forward_process(steps):
    """With a perfect model every update must land on alpha * x0 + sigma * noise."""
    timesteps = ModelsProcessor.make_dpm_timesteps(steps, ALPHAS_CUMPROD)
    coefficients = ModelsProcessor.make_dpm2m_coefficients(timesteps, ALPHAS_CUMPROD)
    x0, noise = 0.7, -1.3
    x = coefficients[0][0] * x0 + coefficients[0][1] * noise
    for k, (_, _, sigma_ratio, coeff_x0, _) in enumerate(coefficients[:-1]):
        x = sigma_ratio * x + coeff_x0 * x0
        alpha, sigma = coefficients[k + 1][:2]
        assert x == pytest.approx(alpha * x0 + sigma * noise, abs=1e-9)


def test_first_and_short_final_steps_are_first_order():
    timesteps = ModelsProcessor.make_dpm_timesteps(6, ALPHAS_CUMPROD)
    inv_2r = [
        c[4] for c in ModelsProcessor.make_dpm2m_coefficients(timesteps, ALPHAS_CUMPROD)
    ]
    assert inv_2r[0] == inv_2r[-2] == inv_2r[-1] == 0.0
    assert all(0.0 < value <= 0.55 for value in inv_2r[1:-2])
