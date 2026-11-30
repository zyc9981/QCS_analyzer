"""Build the short report from numerical outputs."""
from pathlib import Path
import json
OUT=Path(__file__).resolve().parent
summary=json.loads((OUT/'matched_trace_summary.json').read_text())
text="""# Recording 021 timing investigation

The nonlinear reference motion is present in the recorded integer timestamp differences. Independent electrical reconstruction agrees with the current kernel to 9.1 × 10⁻¹³ ps on identical windows. The forward photon measurement shares the waveform, which largely cancels when the reference is subtracted.

## Data and settings

The input is /home/zyc/QCS/20261125_QCS_2Node_LinkVerification/021_100MHz_Qfree_sep.h5, opened read-only. It contains separate integer-picosecond streams. Metadata identify original TTX ttbin and HH Internet T2 sources, HH base resolution 1 ps, channel offset 5, and no conversion-time alignment. The original binary files, sidecar metadata, and a historical saved trace were unavailable. Comparison therefore uses a rerun of the current kernel.

As specified by the user, feedback to Si5341 was off while Si5341 continued supplying the HH external timebase. This operating state is contextual information, absent from the HDF5 metadata.

Reference channels are TTX3 and HH7. Forward tau is HH6 minus TTX1, roundtrip is TTX2 minus TTX1, and epsilon equals tau minus half the roundtrip. Selection follows the current entry point, with a 1 s TTX cutoff and final-trigger pairing. Each stream is cropped at matched reference endpoints and shifted by a constant. There is no frequency correction.

The kernel uses 2 s acquisition/reference windows, 10 ps histogram bins, g2calib_2, and a 1,000,000 ps search span. Its Freq argument is 50 MHz despite the 100 MHz filename, giving a 24 ns fit window. Independent optical checks below test a narrower fit. The kernel omits its first completed point. Main results use its 148 actual windows, centered approximately 3–297 s after the selected common trigger.

Integer origins were subtracted before float conversion. TTX timestamps near 8.77 × 10¹⁶ ps have float64 spacing of 16 ps. One line per quantity across the complete uninterrupted trace defines the main residuals. Standard deviations use ddof=0.

## Integrity and reconstruction

TTX3 contains 29,902,043 reference pulses and HH7 contains 29,894,482. Final-trigger pairing after the cutoff retains 29,802,043 pairs. The final-pulse correspondence is the alignment assumption, and a whole-trigger-period absolute ambiguity cannot be resolved by a regular pulse train alone.

Both full event streams and reference sequences are chronological. No reference timestamps are duplicated, and no reference intervals indicate missing/extra 100 kHz pulses. TTX intervals range from 9,999,692 to 10,000,320 ps. HH intervals range from 9,999,464 to 10,000,466 ps. No acquisition discontinuity or large rollover jump is visible. Every reference pair passes the kernel's 3 microsecond cutoff.

Independent centered least squares on native paired differences reproduces the kernel reference to numerical rounding. A median estimator gives residual correlation 0.999977 with the line-estimator trace. Thus the nonlinear waveform exists without per-window polynomial fitting.

Unavailable raw words prevent independent validation of record format, overflow counts, and absolute scale. TTX edge signs were combined with abs(channel) during conversion, so original polarity is also unavailable.

## Quantification

| Quantity | Drift (ps/s) | Raw std (ps) | Detrended std (ps) | Raw peak-to-peak (ps) | Detrended peak-to-peak (ps) |
|---|---:|---:|---:|---:|---:|
"""
for k,label in [('tau_ref','Reference'),('tau','Forward tau'),('tau_rt','Roundtrip'),('epsilon','Epsilon'),('tau_minus_ref','Tau minus reference'),('epsilon_minus_ref','Epsilon minus reference')]:
    a=summary[k]
    text+=f'| {label} | {a["slope_ps_per_s"]:.6f} | {a["raw_std_ps"]:.3f} | {a["detrended_std_ps"]:.3f} | {a["raw_ptp_ps"]:.3f} | {a["detrended_ptp_ps"]:.3f} |\n'
text+="""
Using all 149 reconstructed 2 s points before the kernel's omission gives drift 4.925491 ps/s and detrended std 41.488 ps. This explains the small difference from the table.

The Hann spectral maximum lies near 124–126 s. A joint line-plus-sine model instead selects approximately 147–149 s with 37 ps semiamplitude, approximately 74 ps sinusoidal peak-to-peak. Its residual std remains about 33 ps. Only about two cycles are available, and the sine explains roughly 35% of the line-removed variance. These values describe a broad slow component and do not establish a stable periodic oscillator.

Weaker spectral features occur around 27, 46, and 19 s. The strongest features restricted to 5–50 s periods in consecutive 100 s segments are 26.9, 19.3, and 28.2 s. The long period cannot be established within those short segments.

Reference detrended std changes only modestly with window width, from 42.04 ps at 50 ms to 41.99, 41.91, 41.82, 41.49, and 40.70 ps at 0.1, 0.5, 1, 2, and 5 s. Two-second windows placed at offsets 0, 0.5, and 1 s give 41.49, 41.51, and 41.36 ps. One-second spacing of overlapping 2 s windows gives 41.42 ps. The waveform survives these choices. Overlapping estimates are correlated.

The reference cadence is approximately 100 kHz, and kernel points are exactly 2 s apart. This cadence does not generate the slow waveform. Original SDK chunk boundaries and host scheduling logs are unavailable for direct association.

## Optical comparison and attribution

Forward/reference residual correlation is 0.999515, with gain 1.005624 and maximum correlation at zero lag on the 2 s grid. At the same 146.77 s descriptive frequency, their semiamplitudes are 37.14 and 36.78 ps and their phase difference is 1.81 degrees. Epsilon gives 37.05 ps and a 1.68 degree difference. Roundtrip has only a 0.25 ps component at that frequency.

Subtracting the reference reduces the forward detrended std from 41.18 to 1.30 ps. Epsilon minus reference gives 1.40 ps, and roundtrip alone gives 0.93 ps. Twelve representative windows were independently reread as integer timestamps and fitted with Gaussian peaks over ±600 ps. Forward minus reference gives 1.09 ps detrended std on that subset, supporting cancellation beyond the original peak model.

Relative to each tagger's own affine pulse-index grid, 50 ms mean residual std is 4.29 ps for TTX3 and 40.93 ps for HH7. This diagnostic samples every tenth reference pulse. Most nonlinear motion is in the node-side timing coordinate relative to the server-synchronized reference.

The records establish a shared server–node timing contribution. They do not isolate Si5341 output phase, HH external-clock transfer/PLL/TDC behavior, or electrical input timing. Cancellation alone cannot identify a physical component.

The most discriminating single bench measurement is an independent simultaneous phase record of the actual Si5341 signal at the HH external-clock input against the server master reference, retaining an acquisition-start marker. The instrument noise should be well below tens of picoseconds. Matching wander would support the delivered reference chain. A flat phase record alongside wandering HH timestamps would focus investigation on HH timing transfer, inputs, and decoding. Account for clock multiplication and time-coordinate sign when comparing amplitudes.

## Plots and reproduction

- reference_reconstruction.png shows the raw reference trace, full-record line, residual, and individual pairs.
- window_and_spectrum.png and segment_comparison.png show cadence and spectral checks.
- optical_cancellation.png shows shared optical/reference motion and cancellation.
- individual_tagger_phases.png shows each electrical sequence against its affine grid.
- matched_traces.csv, pipeline_trace.npz, input_audit.json, and summary JSON files preserve the data and settings used here.

Run the following scripts in order from the repository root. They write results in analysis_021 and use a temporary integer-reference cache. The full rerun needs approximately 20–30 GiB of free RAM.

```bash
MPLCONFIGDIR=/tmp/qcs_tau_rt_mpl OPENBLAS_NUM_THREADS=1 /home/zyc/QCS/Qchip_venv/bin/python analysis_021/analyze_021.py
MPLCONFIGDIR=/tmp/qcs_tau_rt_mpl OPENBLAS_NUM_THREADS=1 /home/zyc/QCS/Qchip_venv/bin/python analysis_021/reference_analysis.py
MPLCONFIGDIR=/tmp/qcs_tau_rt_mpl OPENBLAS_NUM_THREADS=1 /home/zyc/QCS/Qchip_venv/bin/python analysis_021/individual_tagger_check.py
MPLCONFIGDIR=/tmp/qcs_tau_rt_mpl OPENBLAS_NUM_THREADS=1 /home/zyc/QCS/Qchip_venv/bin/python analysis_021/optical_spot_check.py
MPLCONFIGDIR=/tmp/qcs_tau_rt_mpl OPENBLAS_NUM_THREADS=1 /home/zyc/QCS/Qchip_venv/bin/python analysis_021/compare_traces.py
```
"""
(OUT/'report.md').write_text(text)
