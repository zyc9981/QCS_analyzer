"""Fit a repeating NRZ waveform to a photon-count histogram."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

edge_fraction_10_90 = 1 - 2 * np.arccos(0.8) / np.pi


def _candidate_waveform(time_ps, bit_levels, symbol_time_ps, rise_fall_10_90_ps, phase_ps):
    pattern = bit_levels
    period_ps = len(pattern) * symbol_time_ps
    shifted_time = (time_ps - phase_ps) % period_ps
    symbol_index = (shifted_time / symbol_time_ps).astype(int)
    elapsed = shifted_time - symbol_index * symbol_time_ps
    waveform = bit_levels[symbol_index].astype(float)

    if rise_fall_10_90_ps == 0:
        return waveform

    edge_width = rise_fall_10_90_ps / edge_fraction_10_90
    if edge_width > symbol_time_ps:
        raise ValueError("The full transition width must not exceed one symbol.")
    half_width = edge_width / 2
    near_start = elapsed < half_width
    near_end = elapsed > symbol_time_ps - half_width

    # Each transition is centered on its symbol boundary, including wraparound.
    for mask, boundary, before_index, after_index in (
        (near_start, np.zeros_like(elapsed), symbol_index - 1, symbol_index),
        (near_end, np.full_like(elapsed, symbol_time_ps), symbol_index, symbol_index + 1),
    ):
        progress = (elapsed[mask] - boundary[mask]) / edge_width + 0.5
        blend = 0.5 - 0.5 * np.cos(np.pi * progress)
        before = bit_levels[before_index[mask] % len(pattern)]
        after = bit_levels[after_index[mask] % len(pattern)]
        waveform[mask] = before + (after - before) * blend
    return waveform


def fit_tcspc_waveform(
    hist, edges_ps, pattern, symbol_time_ps, jitter_sigma_ps,
    *, level_0=0.0, level_1=1.0, maxiter=5000, ftol=1e-15, gtol=1e-9,
):
    """Fit a periodic half-cosine NRZ waveform convolved with Gaussian jitter.

    hist and edges_ps describe one complete pattern period, with uniformly
    spaced picosecond bins. pattern contains binary symbol values. Optical
    levels, bit pattern, period, and jitter sigma are assumed known. A common
    10–90% rise/fall time and a phase are fitted by Poisson likelihood.
    Returns a dictionary of fitted waveforms, counts, parameters and optimizer
    result. The output waveform is a relative rate sampled at bin centers.
    """
    hist = np.asarray(hist, dtype=float)
    edges_ps = np.asarray(edges_ps, dtype=float)
    pattern = np.asarray(pattern)
    symbol_time_ps = float(symbol_time_ps)
    jitter_sigma_ps = float(jitter_sigma_ps)
    if hist.ndim != 1 or not len(hist) or np.any(~np.isfinite(hist)) or np.any(hist < 0) or hist.sum() <= 0:
        raise ValueError("hist must contain finite nonnegative counts with a positive sum.")
    if edges_ps.ndim != 1 or len(edges_ps) != len(hist) + 1 or not np.all(np.isfinite(edges_ps)):
        raise ValueError("edges_ps must contain one more finite edge than hist.")
    widths = np.diff(edges_ps)
    if np.any(widths <= 0) or not np.allclose(widths, widths[0], rtol=1e-9, atol=1e-9):
        raise ValueError("Histogram bins must have uniform positive widths.")
    if pattern.ndim != 1 or len(pattern) < 2 or not np.all(np.isin(pattern, [0, 1])) or len(np.unique(pattern)) != 2:
        raise ValueError("pattern must contain both 0 and 1 symbols.")
    if not np.isfinite(symbol_time_ps) or symbol_time_ps <= 0 or not np.isfinite(jitter_sigma_ps) or jitter_sigma_ps < 0:
        raise ValueError("symbol_time_ps must be positive and jitter_sigma_ps nonnegative.")
    if not np.isfinite(level_0) or not np.isfinite(level_1) or level_0 < 0 or level_1 <= level_0:
        raise ValueError("Optical levels must be finite with level_1 > level_0 >= 0.")
    period_ps = len(pattern) * symbol_time_ps
    if not np.isclose(edges_ps[-1] - edges_ps[0], period_ps, rtol=1e-9, atol=1e-8):
        raise ValueError("Histogram must span exactly one pattern period.")
    bit_levels = np.where(pattern == 0, level_0, level_1)
    time_ps = (edges_ps[:-1] + edges_ps[1:]) / 2

    def prediction(parameters):
        rise_fall_ps, phase_ps = parameters
        waveform = _candidate_waveform(time_ps, bit_levels, symbol_time_ps, rise_fall_ps, phase_ps)
        if jitter_sigma_ps:
            blurred = gaussian_filter1d(waveform, jitter_sigma_ps / widths[0], mode="wrap")
        else:
            blurred = waveform
        probability = np.maximum(blurred, 1e-300)
        return hist.sum() * probability / probability.sum()

    def objective(parameters):
        predicted = prediction(parameters)
        return np.sum(predicted - hist * np.log(predicted))

    max_rise = edge_fraction_10_90 * symbol_time_ps
    candidates = [
        minimize(
            objective, x0=[min(5.0, max_rise / 2), phase], method="L-BFGS-B",
            bounds=[(0.0, max_rise), (edges_ps[0] - period_ps / 2, edges_ps[0] + period_ps / 2)],
            options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter},
        )
        for phase in edges_ps[0] + np.linspace(-symbol_time_ps, symbol_time_ps, 5)
    ]
    successful = [fit for fit in candidates if fit.success and np.isfinite(fit.fun)]
    if not successful:
        raise RuntimeError("Waveform fit failed: " + "; ".join(str(fit.message) for fit in candidates))
    fit_result = min(successful, key=lambda fit: fit.fun)
    rise_fall_ps, phase_ps = fit_result.x
    return {
        "time_ps": time_ps,
        "rise_fall_10_90_ps": rise_fall_ps,
        "phase_ps": phase_ps,
        "reconstructed_waveform": _candidate_waveform(
            time_ps, bit_levels, symbol_time_ps, rise_fall_ps, phase_ps
        ),
        "fitted_counts": prediction(fit_result.x),
        "optimizer_result": fit_result,
    }
