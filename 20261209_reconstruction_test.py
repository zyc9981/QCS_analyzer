"""Simulate TCSPC measurement of a repeating optical bit pattern."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from qcs_analyzer.tcspc_waveform import (
    _candidate_waveform, edge_fraction_10_90, fit_tcspc_waveform,
)

# Number of consecutive zero and one symbols in the repeating pattern.
N_0 = 1
N_1 = 1
pattern = [0] * N_0 + [1] * N_1

# Relative photon-detection rates for the two symbol values.
level_0 = 0.0
level_1 = 1.0

symbol_time_ps = 40.0
optical_rise_fall_10_90_ps = 10.0  # Shared raised-cosine 10–90% transition time.
bin_width_ps = 1.0
snspd_jitter_fwhm_ps = 47.0
tagger_jitter_rms_ps = 8.0
photon_count = 10_000_000
random_seed = 42

# Use an integer number of bins per symbol to keep all boundaries exact.
bins_per_symbol = max(1, round(symbol_time_ps / bin_width_ps))
bin_width_ps = symbol_time_ps / bins_per_symbol
period_ps = len(pattern) * symbol_time_ps
time_ps = (np.arange(len(pattern) * bins_per_symbol) + 0.5) * bin_width_ps
bit_levels = np.where(np.asarray(pattern) == 0, level_0, level_1)


if not 0 <= optical_rise_fall_10_90_ps <= edge_fraction_10_90 * symbol_time_ps:
    raise ValueError("The simulated transition must fit within one symbol.")
optical_waveform = _candidate_waveform(
    time_ps, bit_levels, symbol_time_ps, optical_rise_fall_10_90_ps, phase_ps=0.0
)

sigma_snspd_ps = snspd_jitter_fwhm_ps / (2 * np.sqrt(2 * np.log(2)))
sigma_total_ps = np.hypot(sigma_snspd_ps, tagger_jitter_rms_ps)

# Circular convolution models jitter across the repeating-pattern boundary.
expected_waveform = gaussian_filter1d(
    optical_waveform, sigma_total_ps / bin_width_ps, mode="wrap"
)
probability_per_bin = expected_waveform / expected_waveform.sum()
expected_counts = photon_count * probability_per_bin

# Draw photon arrivals from the expected distribution, conditional on the
# requested total number of detections.
rng = np.random.default_rng(random_seed)
histogram_counts = rng.multinomial(photon_count, probability_per_bin)



edges_ps = np.linspace(0, period_ps, len(histogram_counts) + 1)
fit = fit_tcspc_waveform(
    histogram_counts, edges_ps, pattern, symbol_time_ps, sigma_total_ps,
    level_0=level_0, level_1=level_1,
)
fitted_rise_fall_ps = fit["rise_fall_10_90_ps"]
fitted_phase_ps = fit["phase_ps"]
reconstructed_waveform = fit["reconstructed_waveform"]
fitted_counts = fit["fitted_counts"]
print(f"Simulated optical 10–90% rise/fall time: {optical_rise_fall_10_90_ps:.3f} ps")
print(f"Fitted optical 10–90% rise/fall time: {fitted_rise_fall_ps:.3f} ps")
print(f"Fitted phase: {fitted_phase_ps:.3f} ps")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
axes[0].plot(time_ps, optical_waveform, label="Optical input")
axes[0].plot(time_ps, expected_waveform, label="Expected after jitter")
axes[0].set_ylabel("Relative detection rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].step(time_ps, histogram_counts, where="mid", label="Simulated photon counts")
axes[1].plot(time_ps, expected_counts, label="Expected counts")
axes[1].plot(time_ps, fitted_counts, "--", label="Fitted TCSPC model")
axes[1].set_ylabel("Counts per bin")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(time_ps, optical_waveform, label="True optical waveform")
axes[2].plot(time_ps, reconstructed_waveform, label="Reconstructed optical waveform")
axes[2].set_xlabel("Time within pattern (ps)")
axes[2].set_ylabel("Relative detection rate")
axes[2].legend()
axes[2].grid(alpha=0.3)

fig.suptitle(
    f"Pattern {''.join(map(str, pattern))} · {symbol_time_ps:g} ps per symbol · "
    f"jitter σ = {sigma_total_ps:.1f} ps"
)
fig.tight_layout()
plt.show()
