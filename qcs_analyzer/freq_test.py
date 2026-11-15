def plot_photon_virtual_clock(
    t_ps, rep_hz=50e6, bins=256, channel_name="HH ch1", show_plot=True
):
    """
    Fold integer picosecond timestamps at a fixed nominal optical repetition rate
    and plot the phase histogram.

    Parameters
    ----------
    t_ps : array-like of int
        One channel's timestamps in picoseconds. Values must be monotonic.
    rep_hz : float
        Nominal optical pulse repetition rate, e.g. 50e6 for 50 MHz.
    bins : int
        Number of bins across one optical period.
    channel_name : str
        Plot label.
    show_plot : bool
        If False, calculate and return the folded phases and histogram without
        opening a figure. This is useful when evaluating many repetition rates.

    Returns
    -------
    period_ps : float
        Nominal optical period in picoseconds.
    phase_ps : numpy.ndarray
        Folded timestamp phases, in [0, period_ps).
    counts : numpy.ndarray
        Counts per folded-phase bin.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from fractions import Fraction

    timestamps = np.asarray(t_ps)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("t_ps must be a non-empty one-dimensional array")
    if not np.issubdtype(timestamps.dtype, np.integer):
        raise TypeError("t_ps must contain integer picosecond timestamps")
    if not np.all(timestamps[1:] >= timestamps[:-1]):
        raise ValueError("t_ps must be monotonic")
    if not np.isfinite(rep_hz) or rep_hz <= 0:
        raise ValueError("rep_hz must be positive and finite")
    if bins < 1:
        raise ValueError("bins must be a positive integer")

    # Keep the fractional period exactly: e.g. 50 MHz -> exactly 20,000 ps.
    period = Fraction(10**12, 1) / Fraction(str(rep_hz))
    numerator = period.numerator
    denominator = period.denominator
    period_ps = float(period)

    # Subtract a nearby integer timestamp before any floating-point conversion.
    origin_ps = int(timestamps[0])
    relative_ps = timestamps.astype(object) - origin_ps
    phase_numerator = (relative_ps * denominator) % numerator
    phase_ps = np.fromiter(
        (int(value) / denominator for value in phase_numerator),
        dtype=np.float64,
        count=timestamps.size,
    )

    counts, edges = np.histogram(phase_ps, bins=bins, range=(0.0, period_ps))
    centers_ps = (edges[:-1] + edges[1:]) / 2
    peak_index = int(np.argmax(counts))
    peak_phase_ps = float(centers_ps[peak_index])

    if show_plot:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.step(centers_ps * 1e-3, counts, where="mid", label="Folded photons")
        ax.axvline(
            peak_phase_ps * 1e-3,
            color="red",
            linestyle="--",
            label=f"Tallest bin: {peak_phase_ps:.1f} ps",
        )
        ax.set(
            xlim=(0, period_ps * 1e-3),
            xlabel="Phase within nominal optical period (ns)",
            ylabel="Photons per bin",
            title=f"{channel_name}, folded at {rep_hz / 1e6:g} MHz",
        )
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        plt.show()

    return period_ps, phase_ps, counts


def scan_photon_virtual_clock_ppm(
    t_ps,
    nominal_rep_hz=50e6,
    ppm_min=-1.0,
    ppm_max=1.0,
    ppm_step=0.01,
    bins=256,
    channel_name="HH ch1",
    show_live_plot=True,
):
    """Scan a repetition-rate range and return the most concentrated fold.

    The scan uses ``rep_hz = nominal_rep_hz * (1 - ppm / 1e6)``. Candidate
    quality is the sum of squared histogram counts; larger values indicate a
    more concentrated folded photon phase distribution.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    timestamps = np.asarray(t_ps)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("t_ps must be a non-empty one-dimensional array")
    if not np.issubdtype(timestamps.dtype, np.integer):
        raise TypeError("t_ps must contain integer picosecond timestamps")
    if np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError("t_ps must be monotonic")
    if not np.isfinite(nominal_rep_hz) or nominal_rep_hz <= 0:
        raise ValueError("nominal_rep_hz must be positive and finite")
    if not all(np.isfinite(value) for value in (ppm_min, ppm_max, ppm_step)):
        raise ValueError("ppm scan limits and step must be finite")
    if ppm_step <= 0 or ppm_max < ppm_min:
        raise ValueError("Require ppm_step > 0 and ppm_max >= ppm_min")

    n_steps = int(np.floor((ppm_max - ppm_min) / ppm_step + 1e-10)) + 1
    ppm_values = ppm_min + np.arange(n_steps, dtype=np.float64) * ppm_step
    scores = np.empty(ppm_values.size, dtype=np.float64)
    best_index = 0
    # Use relative timestamps and vectorized floating-point modulo during the
    # scan. This avoids constructing a Python big-integer array for every ppm
    # candidate. The final displayed histogram still uses the exact Fraction
    # implementation in plot_photon_virtual_clock.
    relative_ps = (timestamps - timestamps[0]).astype(np.longdouble)

    if show_live_plot:
        plt.ion()
        fig, (score_ax, phase_ax) = plt.subplots(2, 1, figsize=(10, 7))
        score_line, = score_ax.plot([], [], color="tab:blue")
        current_score_point, = score_ax.plot([], [], "ro")
        phase_line, = phase_ax.step([], [], where="mid", color="tab:orange")
        score_ax.set(
            xlim=(ppm_min, ppm_max),
            xlabel="PPM scan value",
            ylabel="Fold concentration (sum of counts²)",
            title="Virtual-clock scan progress",
        )
        score_ax.grid(alpha=0.25)
        phase_ax.set(
            xlabel="Phase within trial period (ns)",
            ylabel="Photons per bin",
            title=f"Current folded histogram: {channel_name}",
        )
        phase_ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.show()

    for index, ppm in enumerate(ppm_values):
        rep_hz = nominal_rep_hz * (1.0 - ppm / 1_000_000.0)
        period_ps = 1e12 / rep_hz
        phase_ps = np.remainder(relative_ps, np.longdouble(period_ps))
        counts, _ = np.histogram(
            phase_ps, bins=bins, range=(0.0, period_ps)
        )
        scores[index] = np.dot(counts, counts)
        if index == 0 or scores[index] > scores[best_index]:
            best_index = index

        if show_live_plot:
            ppm_done = ppm_values[:index + 1]
            score_line.set_data(ppm_done, scores[:index + 1])
            current_score_point.set_data([ppm], [scores[index]])
            phase_centers_ns = (np.arange(bins) + 0.5) * period_ps / bins * 1e-3
            phase_line.set_data(phase_centers_ns, counts)
            phase_ax.set_xlim(0, period_ps * 1e-3)
            phase_ax.set_ylim(0, max(1, int(counts.max()) * 1.1))
            phase_ax.set_title(
                f"Current fold: {ppm:+.6f} ppm, {rep_hz / 1e6:.9f} MHz"
            )
            score_ax.relim()
            score_ax.autoscale_view(scalex=False, scaley=True)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.001)
        print(
            f"\rSweep {index + 1}/{ppm_values.size}: "
            f"{ppm:+.6f} ppm, score={scores[index]:.6g}",
            end="\n" if index + 1 == ppm_values.size else "",
            flush=True,
        )

    best_ppm = float(ppm_values[best_index])
    best_rep_hz = nominal_rep_hz * (1.0 - best_ppm / 1_000_000.0)

    if not show_live_plot:
        fig, score_ax = plt.subplots(figsize=(9, 4))
        score_ax.plot(ppm_values, scores, marker=".", markersize=3)
        score_ax.axvline(best_ppm, color="red", linestyle="--",
                         label=f"Best: {best_ppm:+.6g} ppm")
        score_ax.set(
            xlabel="PPM scan value",
            ylabel="Fold concentration (sum of counts²)",
            title=f"Virtual-clock frequency scan ({channel_name})",
        )
        score_ax.grid(alpha=0.25)
        score_ax.legend()
        fig.tight_layout()
        plt.show(block=False)
    else:
        score_ax.axvline(best_ppm, color="green", linestyle="--",
                         label=f"Best: {best_ppm:+.6g} ppm")
        score_ax.legend()

    # Keep the live-updating figure at the best scan point when finished.
    period_ps, phase_ps, counts = plot_photon_virtual_clock(
        t_ps,
        rep_hz=best_rep_hz,
        bins=bins,
        channel_name=f"{channel_name}, best {best_ppm:+.6g} ppm",
        show_plot=True,
    )
    plt.ioff()
    # Keep the final plots open after the calling script finishes its scan.
    plt.show(block=True)
    return {
        "best_ppm": best_ppm,
        "best_rep_hz": best_rep_hz,
        "period_ps": period_ps,
        "phase_ps": phase_ps,
        "counts": counts,
        "scan_ppm": ppm_values,
        "scores": scores,
    }
