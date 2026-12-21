from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fer_rf_sim.real_data import RealSpectrum
from fer_rf_sim.analysis import build_current_array
from fer_rf_sim.repository import SimulationData
from fer_rf_sim.science_plots import _held_out_residual, aligned_figure, rf_map_figure


def spectra():
    bias = np.linspace(1., 5., 81)
    return [RealSpectrum(Path(f'{rf}.csv'), pd.DataFrame({'bias (V)': bias, 'current (A)': bias*1e-9,
                                                         'lockin-x (mV)': bias + rf}), rf) for rf in (0., .5)]


def test_rf_prediction_axes_and_coverage():
    measured = spectra()
    figure = rf_map_figure(measured)
    residual = np.asarray(figure.data[2].z)[1]
    np.testing.assert_allclose(residual[10:-10], 0., atol=1e-14)
    assert np.isnan(residual[:10]).all() and np.isnan(residual[-10:]).all()
    assert figure.data[0].coloraxis == figure.data[1].coloraxis
    predicted = spectra()
    predicted[1].data['lockin-x (mV)'] -= 2.
    np.testing.assert_allclose(rf_map_figure(measured, predicted).data[2].z[1], 2.)
    with pytest.raises(ValueError, match='Missing'):
        rf_map_figure(measured, predicted[:1])


def test_first_peak_not_used_in_fit():
    positions = 4. + 1.6 * (np.arange(1, 6) - .25)**(2/3)
    positions[0] -= .7
    assert _held_out_residual(positions) == pytest.approx(-.7)
    assert np.isnan(_held_out_residual(positions[:2]))


def test_aligned_height_and_derivative_keep_native_grids():
    voltage = np.linspace(1., 2., 31)
    heights = np.array([.2, 1., 2.])
    expected = .5 + .25 * voltage
    current = np.exp(expected[None, :] - heights[:, None])[:, :, None]
    data = SimulationData(Path('example.h5'), current, heights, voltage, np.array([0.]), {})
    measured = spectra()[1]
    figure = aligned_figure(data, build_current_array(current, voltage), 0, 1., measured)
    np.testing.assert_allclose(figure.data[0].y, expected)
    np.testing.assert_allclose(figure.data[1].y, .25)
    np.testing.assert_array_equal(figure.data[2].x, measured.data['bias (V)'])
    np.testing.assert_array_equal(figure.data[2].y, measured.data['lockin-x (mV)'])
    assert figure.layout.xaxis.matches == figure.layout.xaxis2.matches == 'x3'


def test_map_rejects_duplicate_rf_instead_of_pooling_sweeps():
    measured = spectra()
    with pytest.raises(ValueError, match='one sweep per RF'):
        rf_map_figure([*measured, measured[1]])