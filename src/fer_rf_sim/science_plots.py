"""Scientific comparison figures for the desktop analysis workspace."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .analysis import constant_current_slice
from .peaks import PeakSpectrum, _finite_gradient, extract_spectra


def _held_out_residual(positions):
    if len(positions) < 3:
        return np.nan
    orders = (np.arange(1, len(positions) + 1) - .25) ** (2 / 3)
    fit = np.polyfit(orders[1:], positions[1:], 1)
    return positions[0] - np.polyval(fit, orders[0])


def setpoint_figure(data, current_array, rf_index, targets, minimum_bias):
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.13,
                           subplot_titles=("Detected peaks", "Lowest peak minus higher-order prediction"))
    ranks = []
    residuals = []
    selected = data.voltage >= minimum_bias
    for target in targets:
        height = constant_current_slice(target, data.z, current_array[:, :, rf_index:rf_index+1])[:, 0, 0]
        signal = _finite_gradient(data.voltage, height)
        spectrum = PeakSpectrum("dZ/dV", data.voltage[selected], signal[selected])
        result, = extract_spectra([spectrum], prominence="auto")
        positions = result.peaks.position
        for rank, position in enumerate(positions):
            if rank == len(ranks):
                ranks.append(([], []))
            ranks[rank][0].append(target)
            ranks[rank][1].append(position)
        residuals.append(_held_out_residual(positions))
    if not ranks:
        raise ValueError("No peaks in this setpoint and bias range. Check the contour and minimum bias.")
    for rank, (currents, voltages) in enumerate(ranks, 1):
        figure.add_scatter(x=currents, y=voltages, mode="markers", name=f"Bias rank {rank}", row=1, col=1)
    figure.add_scatter(x=targets, y=residuals, mode="markers", name="Held-out residual", row=2, col=1)
    figure.update_xaxes(type="log")
    figure.update_xaxes(title_text="Current setpoint (model units)", row=2, col=1)
    figure.update_yaxes(title_text="Peak bias (V)", row=1, col=1)
    figure.update_yaxes(title_text="Residual (V)", row=2, col=1)
    return figure


def aligned_figure(data, current_array, rf_index, target, measured):
    height = constant_current_slice(target, data.z, current_array[:, :, rf_index:rf_index+1])[:, 0, 0]
    if not np.isfinite(height).any():
        raise ValueError("No valid feedback contour at this setpoint and RF amplitude.")
    rf = "unknown" if measured.rf_amplitude is None else f"{measured.rf_amplitude:g} V peak"
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.06)
    for row, signal, label in [(1, height, "Z (nm)"), (2, _finite_gradient(data.voltage, height), "dZ/dV (nm/V)")]:
        figure.add_scatter(x=data.voltage, y=signal, mode="lines", name=f"Simulated {label}", row=row, col=1)
        figure.update_yaxes(title_text=label, row=row, col=1)
    figure.add_scatter(x=measured.data['bias (V)'], y=measured.data['lockin-x (mV)'], mode="lines",
                       name=f"Measured: {measured.path.name} (RF {rf})", row=3, col=1)
    figure.update_yaxes(title_text="Lock-in X (mV)", row=3, col=1)
    figure.update_xaxes(title_text="Bias (V)", row=3, col=1)
    return figure


def _rf_curves(spectra, column):
    curves = {}
    for spectrum in spectra:
        amplitude = spectrum.require_rf()
        if amplitude in curves:
            raise ValueError("Select one sweep per RF amplitude at the same junction conditions.")
        if column not in spectrum.data:
            raise ValueError(f"{spectrum.path.name} has no {column} column.")
        voltage = spectrum.data['bias (V)'].to_numpy()
        steps = np.diff(voltage)
        if not np.isfinite(voltage).all() or not (np.all(steps >= 0) or np.all(steps <= 0)):
            raise ValueError(f"{spectrum.path.name}: provide a single monotonic bias sweep.")
        grouped = spectrum.data.groupby('bias (V)')[column].median()
        if len(grouped) < 2:
            raise ValueError("Each sweep needs at least two distinct voltages.")
        curves[amplitude] = grouped.index.to_numpy(), grouped.to_numpy(dtype=float)
    return curves


def rf_map_figure(measured, predictions=None):
    column = 'current (A)' if predictions is None else 'lockin-x (mV)'
    unit = 'nA' if predictions is None else 'mV'
    scale = 1e9 if predictions is None else 1.
    curves = _rf_curves(measured, column)
    amplitudes = sorted(curves)
    if len(amplitudes) < 2:
        raise ValueError("Load measured sweeps with at least two known RF amplitudes.")
    if predictions is None and 0. not in curves:
        raise ValueError("A fixed-height RF-off (0 V peak) current sweep is required.")
    models = _rf_curves(predictions, column) if predictions is not None else {}
    bias = curves[amplitudes[0]][0]
    observed, predicted = [], []
    nodes = np.cos(np.pi * (np.arange(64) + .5) / 64)
    for amplitude in amplitudes:
        observed.append(scale * np.interp(bias, *curves[amplitude], left=np.nan, right=np.nan))
        if predictions is None:
            queries = bias[:, None] + amplitude * nodes
            values = np.interp(queries, *curves[0.], left=np.nan, right=np.nan).mean(axis=1)
            values[(bias-amplitude < bias[0]) | (bias+amplitude > bias[-1])] = np.nan
        else:
            if amplitude not in models:
                raise ValueError(f"Missing lock-in prediction for RF {amplitude:g} V peak.")
            values = np.interp(bias, *models[amplitude], left=np.nan, right=np.nan)
        predicted.append(scale * values)
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    residual = observed - predicted
    if not any(np.isfinite(row).any() for amplitude, row in zip(amplitudes, residual) if amplitude > 0):
        raise ValueError("No overlapping finite prediction at nonzero RF. Check bias coverage.")
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.10,
                           subplot_titles=("Measured", "Predicted", "Measured minus predicted"))
    for row, values in enumerate((observed, predicted, residual), 1):
        figure.add_heatmap(x=bias, y=amplitudes, z=values, coloraxis="coloraxis2" if row == 3 else "coloraxis",
                           hoverongaps=False, row=row, col=1)
        figure.update_yaxes(title_text="RF (V peak)", row=row, col=1)
    limit = float(np.nanmax(np.abs(residual))) or np.finfo(float).eps
    figure.update_layout(coloraxis=dict(colorscale='Viridis', colorbar=dict(title=unit, len=.58, y=.69)),
                         coloraxis2=dict(colorscale='RdBu_r', cmin=-limit, cmax=limit,
                                         colorbar=dict(title=unit, len=.26, y=.13)))
    figure.update_xaxes(title_text="Bias (V)", row=3, col=1)
    return figure