"""
Pole estimation on a band that does not start at 0 Hz (issue #32).

LSCE transforms only the FRFs in [freq_lower, freq_upper] to the time
domain; the poles must not depend on where the band starts.
"""

import numpy as np
import pytest

from sdypy import EMA

FREQ_NAT = np.array([280.0, 520.0, 810.0])
DAMPING = np.array([0.010, 0.008, 0.012])


def _analytic_frf():
    freq = np.arange(0, 1500.5, 0.5)
    omega = 2 * np.pi * freq
    omega_nat = 2 * np.pi * FREQ_NAT
    modal_constants = np.array([[1.0, 0.5, -0.7],
                                [0.8, -1.0, 0.3],
                                [0.2, 0.9, 1.0]])
    frf = np.zeros((3, len(freq)), dtype=complex)
    for k in range(len(FREQ_NAT)):
        denominator = (omega_nat[k]**2 - omega**2
                       + 2j * DAMPING[k] * omega_nat[k] * omega)
        frf += modal_constants[:, k:k + 1] / denominator
    return freq, frf


@pytest.mark.parametrize("method, freq_lower", [
    ("lsce", 0),
    ("lsce", 200),
    ("lsce", 201.3),  # not on the frequency grid
    ("lscf", 200),
    ("lscf", 201.3),
])
def test_poles_with_lower_band_limit(method, freq_lower):
    freq, frf = _analytic_frf()
    model = EMA.Model(frf=frf, freq=freq, freq_lower=freq_lower,
                      freq_upper=1000, pol_order_high=30,
                      frf_form='receptance')
    model.get_poles(method=method, show_progress=False)
    model.select_closest_poles(FREQ_NAT)

    np.testing.assert_allclose(model.natural_freq, FREQ_NAT, rtol=1e-4)
    np.testing.assert_allclose(model.damping_ratio, DAMPING, rtol=1e-2)
