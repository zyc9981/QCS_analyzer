from qcs_analyzer._implementation import *
import numpy as np
from numba import njit
import matplotlib.pyplot as plt
import time


def u0_estimator(t_ref_0, t_ref_1):
    """Return the fractional global drift of reference stream 1 relative to 0."""
    n = min(len(t_ref_0), len(t_ref_1))
    return (t_ref_1[n - 1] - t_ref_0[n - 1]) / (t_ref_0[n - 1] - t_ref_0[0])


def qcs_ref_estimator(
    tau,
    t,
    # order=5,
    order=1,
    N_sample=None,
    t_eval_ps=None,
):
    """Return residual standard deviation and fitted tau at the requested time.

    The polynomial is fit using seconds centered on the selected samples rather
    than absolute picosecond timestamps.  This keeps the polynomial basis well
    conditioned without changing the physical time represented by the fit.
    """
    if N_sample != None:
        N_sample = int(np.min([np.size(tau), N_sample]))
    else:
        N_sample = np.size(tau)
    if N_sample < 2:
        raise ValueError("tau and t must contain at least two samples for a linear fit.")

    tau = np.asarray(tau).ravel()[:N_sample]
    t = np.asarray(t).ravel()[:N_sample]

    if t_eval_ps == None:
        t_eval_ps = (t[0] + t[-1]) / 2

    t_origin_ps = np.mean(t)
    t_fit_s = (t - t_origin_ps) * 1e-12
    t_eval_fit_s = (t_eval_ps - t_origin_ps) * 1e-12
    fit = np.polyfit(t_fit_s, tau, order)
    tau_at_point = np.polyval(fit, t_eval_fit_s)

    return tau_at_point, np.std(tau - np.polyval(fit, t_fit_s)), N_sample


def qcs_ref_estimator2(
    tau,
    t,
    N_sample=None,
    t_eval_ps=None,
):
    """Return residual standard deviation and fitted tau at the time-span center."""
    if N_sample != None:
        N_sample = int(np.min([np.size(tau), N_sample]))
    else:
        N_sample = np.size(tau)
    if N_sample < 2:
        raise ValueError("tau and t must contain at least two samples for a linear fit.")

    tau = np.asarray(tau).ravel()[:N_sample]
    t = np.asarray(t).ravel()[:N_sample]

    tau_at_point = np.mean(tau)

    return tau_at_point, np.std(tau - tau_at_point), N_sample


def g2_histogram_numba(
    acquisition_a,
    acquisition_b,
    edges,
    *,
    Ta_s,
    # chA,
    # chB,
    time_bin_ps_init,
):
    """
    Build a coincidence histogram and return a fit_g2-compatible dictionary.

    Requirements:
        - Acquisitions are sorted, finite, 1-D NumPy timestamp arrays.
        - Timestamps and edges use picoseconds.
        - Edges are uniformly spaced.
        - Bins include their lower edge and exclude their upper edge.
    """
    acquisition_a = np.asarray(acquisition_a)
    acquisition_b = np.asarray(acquisition_b)
    edges = np.asarray(edges, dtype=np.float64)

    if acquisition_a.ndim != 1 or acquisition_b.ndim != 1:
        raise ValueError("Acquisitions must be one-dimensional.")

    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("edges must contain at least two boundaries.")

    widths = np.diff(edges)
    time_bin_ps = widths[0]

    if (
        not np.all(np.isfinite(edges))
        or np.any(widths <= 0)
        or not np.allclose(widths, time_bin_ps, rtol=1e-8, atol=0)
    ):
        raise ValueError("edges must be finite, increasing, and uniform.")

    if not np.isfinite(Ta_s) or Ta_s <= 0:
        raise ValueError("Ta_s must be finite and positive.")

    if not np.isfinite(time_bin_ps_init) or time_bin_ps_init <= 0:
        raise ValueError("time_bin_ps_init must be finite and positive.")

    # Create the compiled helper once, then reuse it on subsequent calls.
    if not hasattr(g2_histogram_numba, "_count_pairs"):

        @njit(fastmath=False)
        def count_pairs(t_a, t_b, bin_edges):
            n_bins = len(bin_edges) - 1
            bin_width = bin_edges[1] - bin_edges[0]
            lower = bin_edges[0]
            upper = bin_edges[-1]

            counts = np.zeros(n_bins, dtype=np.int64)
            n_b = len(t_b)
            j_start = 0

            for i in range(len(t_a)):
                timestamp_a = t_a[i]

                while j_start < n_b:
                    if t_b[j_start] - timestamp_a >= lower:
                        break
                    j_start += 1

                if j_start == n_b:
                    break

                j = j_start
                while j < n_b:
                    delay = t_b[j] - timestamp_a

                    if delay >= upper:
                        break

                    k = int(np.floor((delay - lower) / bin_width))

                    # Resolve floating-point rounding at bin boundaries.
                    k = min(max(k, 0), n_bins - 1)

                    while k > 0 and delay < bin_edges[k]:
                        k -= 1
                    while k < n_bins - 1 and delay >= bin_edges[k + 1]:
                        k += 1

                    counts[k] += 1
                    j += 1

            return counts

        g2_histogram_numba._count_pairs = count_pairs

    counts = g2_histogram_numba._count_pairs(
        acquisition_a, acquisition_b, edges
    )
    centers = edges[:-1] + widths / 2.0

    return {
        "centers": centers.copy(),
        "histogram": counts / time_bin_ps * time_bin_ps_init,
        "histogram_raw": counts.copy(),
        "T_acq_s": float(Ta_s),
        # "chA": chA,
        # "chB": chB,
    }


def qcs_kernal_sep_readonly(
    t1_ps,
    ch1,
    t2_ps,
    ch2,
    t3_ps,
    ch3,

    ch_0=1,
    ch_1=6,
    ch_1rt=2,
    ch_2=11,
    ch_2rt=4,
    ch_ref_0=3,
    ch_ref_1=7,
    ch_ref_2=12,

    tau1_ps_init=0,
    tau1_rt_ps_init=0,
    tau2_ps_init=0,
    tau2_rt_ps_init=0,

    Ta_s_init=0.1,
    tau_span_ps_init=40e3,
    time_bin_ps_init=20,
    Ta_ref_s=0.1,

    Ta_s_max=1,
    Ta_rt_s_max=10,
    time_bin_ps_min=10,
    fit_curve="g2calib_1",
    fit_parameters={
        "height": 40,
        # "gamma": 0.7,
        # "sigma": 0.1,
        "sigma": 100,
        "offset": 0.01,
    },
    # sour_freq=100e6,
    fwhm_calib_ps=1000,
    second_order_fit=False,
    show_fit=False,
    Freq=50e6,

    T_calib = 0.0,
    T_calib_rt = 0.0,
):
    """
    Scan three-node photon channels in common acquisition windows.

    Both roundtrip fits use the same acquisition interval as the forward fits.

    Leave correction, fitting, and Ta-update logic in the marked sections.
    """
    t1_ps = np.asarray(t1_ps).ravel()
    t2_ps = np.asarray(t2_ps).ravel()
    t3_ps = np.asarray(t3_ps).ravel()
    ch1 = np.asarray(ch1).ravel()
    ch2 = np.asarray(ch2).ravel()
    ch3 = np.asarray(ch3).ravel()

    fit_curve = FIT_CURVE_ALIASES.get(str(fit_curve).strip().lower(), str(fit_curve).strip().lower())
    if fit_curve not in FIT_CURVES:
        available = ", ".join(sorted(FIT_CURVES))
        raise ValueError(f"Unknown fit_curve '{fit_curve}'. Choose one of: {available}.")
    try:
        fit_parameter_guess = {} if fit_parameters is None else dict(fit_parameters)
    except (TypeError, ValueError) as exc:
        raise TypeError("fit_parameters must be a dictionary of initial fit values.") from exc

    # Keep each channel chronological.
    t_0 = np.sort(t1_ps[ch1 == ch_0])
    t_1 = np.sort(t2_ps[ch2 == ch_1])
    t_2 = np.sort(t3_ps[ch3 == ch_2])

    t_1rt = np.sort(t1_ps[ch1 == ch_1rt])
    t_2rt = np.sort(t1_ps[ch1 == ch_2rt])

    t_ref_0 = np.sort(t1_ps[ch1 == ch_ref_0])
    t_ref_1 = np.sort(t2_ps[ch2 == ch_ref_1])
    t_ref_2 = np.sort(t3_ps[ch3 == ch_ref_2])

    # State carried from one adaptive interval to the next.
    state = {
        "Ta_s": float(Ta_s_init),
        "Ta_rt_s": float(Ta_s_init),
        "time_bin_ps": float(time_bin_ps_init),
        "time_bin_rt_ps": float(time_bin_ps_init),
        "tau_span_ps": float(tau_span_ps_init),
        # "tau_span_ps": np.rint(float(1e12)/Freq) * 1.6,

        "tau1_ps": float(tau1_ps_init),
        "tau1_rt_ps": float(tau1_rt_ps_init),
        "tau2_ps": float(tau2_ps_init),
        "tau2_rt_ps": float(tau2_rt_ps_init),
        "epsilon1_ps": float(0.0),
        "epsilon2_ps": float(0.0),
    }

    T_file_s = (np.max(t1_ps) - np.min(t1_ps)) * 1e-12
    buffer_size = int(np.floor(T_file_s / Ta_s_init))
    point_records = np.full(buffer_size, np.nan, dtype=float)

    tau1_ps_records = np.full(buffer_size, np.nan, dtype=float)
    tau1_rt_ps_records = np.full(buffer_size, np.nan, dtype=float)
    tau2_ps_records = np.full(buffer_size, np.nan, dtype=float)
    tau2_rt_ps_records = np.full(buffer_size, np.nan, dtype=float)
    epsilon1_ps_records = np.full(buffer_size, np.nan, dtype=float)
    epsilon2_ps_records = np.full(buffer_size, np.nan, dtype=float)
    tau1_ref_ps_records = np.full(buffer_size, np.nan, dtype=float)
    tau2_ref_ps_records = np.full(buffer_size, np.nan, dtype=float)
       
    Ta_s_records = np.full(buffer_size, np.nan, dtype=float)
    Ta_rt_s_records = np.full(buffer_size, np.nan, dtype=float)


    acquisition_index = 0
    acquisition_results = []

    window_start_ps = min(t_0[0], t_1[0], t_1rt[0], t_2[0], t_2rt[0])
    recording_end_ps = max(t_0[-1], t_1[-1], t_1rt[-1], t_2[-1], t_2rt[-1])


    index_0 = 0
    index_1 = 0
    index_1rt = 0
    index_2 = 0
    index_2rt = 0
    index_1ref = 0
    index_2ref = 0

    while window_start_ps < recording_end_ps:
        # cpu_time_start = time.time()

        Ta_s = state["Ta_s"]
        Ta_rt_s = state["Ta_rt_s"]

        remaining_s = (recording_end_ps - window_start_ps) * 1e-12
        if remaining_s < Ta_s:
            # Do not fit, correct, save, or update the state for this partial tail.
            break

        if not np.isfinite(Ta_s) or Ta_s <= 0:
            raise ValueError("State Ta_s must be positive.")

        if not np.isfinite(Ta_rt_s) or Ta_rt_s <= 0:
                    raise ValueError("State Ta_rt_s must be positive.")

        # ------------------------------------------------------------
        # STEP 1:
        # Data acquisition and correction
        # ------------------------------------------------------------
        window_end_ps = window_start_ps + Ta_s * 1e12
        # Collect only events inside this chronological interval.
        end_index_0 = np.searchsorted(t_0, window_end_ps, side="left")
        end_index_1 = np.searchsorted(t_1, window_end_ps, side="left")
        end_index_1rt = np.searchsorted(t_1rt, window_end_ps, side="left")
        end_index_2 = np.searchsorted(t_2, window_end_ps, side="left")
        end_index_2rt = np.searchsorted(t_2rt, window_end_ps, side="left")

        acquisition_t_0 = t_0[index_0:end_index_0]
        acquisition_t_1 = t_1[index_1:end_index_1]
        acquisition_t_1rt = t_1rt[index_1rt:end_index_1rt]
        acquisition_t_2 = t_2[index_2:end_index_2]
        acquisition_t_2rt = t_2rt[index_2rt:end_index_2rt]

        acquisition = {
            "start_ps": window_start_ps,
            "end_ps": window_end_ps,
            "start_rt_ps": window_start_ps,
            # "end_rt_ps": window_end_ps,
            "point_ps": (window_start_ps + window_end_ps) / 2,
            "Ta_s": Ta_s,
            "t_0": acquisition_t_0,
            "t_1": acquisition_t_1,
            "t_1rt": acquisition_t_1rt,
            "t_2": acquisition_t_2,
            "t_2rt": acquisition_t_2rt,
            # "state_before": state.copy(),
        }

        # Collect ref events inside this chronological interval.
        ref_width_ps = Ta_ref_s * 1e12
        available_start_ps = t_ref_0[0]
        available_end_ps = t_ref_0[-1]

        if ref_width_ps >= available_end_ps - available_start_ps:
            # Reference duration is shorter than the requested window.
            ref_start_ps = available_start_ps
            ref_end_ps = available_end_ps
        else:
            # Center when possible; shift inward near either boundary.
            ref_center_ps = np.clip(
                acquisition["point_ps"],
                available_start_ps + ref_width_ps / 2,
                available_end_ps - ref_width_ps / 2,
            )
            ref_start_ps = ref_center_ps - ref_width_ps / 2
            ref_end_ps = ref_center_ps + ref_width_ps / 2

        ref_start_index = np.searchsorted(t_ref_0, ref_start_ps, side="left")
        ref_end_index = np.searchsorted(t_ref_0, ref_end_ps, side="right")

        acquisition_ref_0 = t_ref_0[ref_start_index:ref_end_index]
        acquisition_ref_1 = t_ref_1[ref_start_index:ref_end_index]
        acquisition_ref_2 = t_ref_2[ref_start_index:ref_end_index]

        # ------------------------------------------------------------
        # STEP 2:
        # Create start-stop g2 processing results.
        # ------------------------------------------------------------
        # tau_predicted_ps = state["tau_ps"] + (acquisition["point_ps"] - state["T_lastmid_ps"]) * state["u0"]
        tau_predicted_ps = state["tau1_ps"]
        t_lo = tau_predicted_ps - state["tau_span_ps"] * 0.5
        t_hi = tau_predicted_ps + state["tau_span_ps"] * 0.5
        time_bin_ps = state["time_bin_ps"]
        edges = np.arange(t_lo, t_hi + time_bin_ps, time_bin_ps)
        centers = edges[:-1] + time_bin_ps / 2
        # start_stop_results = np.zeros(len(centers), dtype=np.int64)
        results_1 = g2_histogram_numba(
            acquisition_t_0,
            acquisition_t_1,
            edges,
            Ta_s=Ta_s,
            # chA=ch_0,
            # chB=ch_1,
            time_bin_ps_init=time_bin_ps_init,
        )

        tau_predicted_ps = state["tau2_ps"]
        t_lo = tau_predicted_ps - state["tau_span_ps"] * 0.5
        t_hi = tau_predicted_ps + state["tau_span_ps"] * 0.5
        time_bin_ps = state["time_bin_ps"]
        edges = np.arange(t_lo, t_hi + time_bin_ps, time_bin_ps)
        centers = edges[:-1] + time_bin_ps / 2
        # start_stop_results = np.zeros(len(centers), dtype=np.int64)
        results_2 = g2_histogram_numba(
            acquisition_t_0,
            acquisition_t_2,
            edges,
            Ta_s=Ta_s,
            # chA=ch_0,
            # chB=ch_1,
            time_bin_ps_init=time_bin_ps_init,
        )

        t_lo_rt = tau1_rt_ps_init - state["tau_span_ps"] * 0.5
        t_hi_rt = tau1_rt_ps_init + state["tau_span_ps"] * 0.5
        time_bin_rt_ps = state["time_bin_rt_ps"]
        edges_rt = np.arange(t_lo_rt, t_hi_rt + time_bin_rt_ps, time_bin_rt_ps)
        centers_rt = edges_rt[:-1] + time_bin_rt_ps / 2
        results_1rt = g2_histogram_numba(
            acquisition_t_0,
            acquisition_t_1rt,
            edges_rt,
            Ta_s=Ta_rt_s,
            # chA=ch_0,
            # chB=ch_1rt,
            time_bin_ps_init=time_bin_ps_init,
        )

        t_lo_rt = tau2_rt_ps_init - state["tau_span_ps"] * 0.5
        t_hi_rt = tau2_rt_ps_init + state["tau_span_ps"] * 0.5
        time_bin_rt_ps = state["time_bin_rt_ps"]
        edges_rt = np.arange(t_lo_rt, t_hi_rt + time_bin_rt_ps, time_bin_rt_ps)
        centers_rt = edges_rt[:-1] + time_bin_rt_ps / 2
        results_2rt = g2_histogram_numba(
            acquisition_t_0,
            acquisition_t_2rt,
            edges_rt,
            Ta_s=Ta_rt_s,
            # chA=ch_0,
            # chB=ch_1rt,
            time_bin_ps_init=time_bin_ps_init,
        )

        # ------------------------------------------------------------
        # STEP 3:
        # Estimate time offset and frequency skew from g2 fit
        # ------------------------------------------------------------
        try:
            fit_parameters = fit_parameter_guess.copy()
            fit_parameters["center"] = float(
                results_1["centers"][np.argmax(results_1["histogram"])]
            )
            fit_1 = fit_g2(
                results_1,
                curve=fit_curve,
                parameters=fit_parameters,
                fit_window=np.rint(float(1e12)/Freq) * 1.2,
                show=show_fit,
            )

            fit_parameters = fit_parameter_guess.copy()
            fit_parameters["center"] = float(
                results_2["centers"][np.argmax(results_2["histogram"])]
            )
            fit_2 = fit_g2(
                results_2,
                curve=fit_curve,
                parameters=fit_parameters,
                fit_window=np.rint(float(1e12)/Freq) * 1.2,
                show=show_fit,
            )

        except Exception as exc:
            raise

            print(f"Time-dependent g2 fit failed at t_stop={(acquisition["point_ps"]*1e-12):.6g} s: {exc}")
            fit = None
            exc_value = exc
        else:
            exc_value = None

        try:
            fit_parameters = fit_parameter_guess.copy()
            fit_parameters["center"] = float(
                results_1rt["centers"][np.argmax(results_1rt["histogram"])]
            )
            fit_1rt = fit_g2(
                results_1rt,
                curve=fit_curve,
                parameters=fit_parameters,
                fit_window=np.rint(float(1e12)/Freq) * 1.2,
                show=show_fit,
            )

            fit_parameters = fit_parameter_guess.copy()
            fit_parameters["center"] = float(
                results_2rt["centers"][np.argmax(results_2rt["histogram"])]
            )
            fit_2rt = fit_g2(
                results_2rt,
                curve=fit_curve,
                parameters=fit_parameters,
                fit_window=np.rint(float(1e12)/Freq) * 1.2,
                show=show_fit,
            )
    
        except Exception as exc:
            raise
    
            print(f"Time-dependent g2 fit failed at t_stop={(acquisition["point_ps"]*1e-12):.6g} s: {exc}")
            fit = None
            exc_value = exc
        else:
            exc_value = None

        # ------------------------------------------------------------
        # STEP 4:
        # Update tau, u0, and records
        # ------------------------------------------------------------

        point_records[acquisition_index] = acquisition["point_ps"]
        tau1_ps_records[acquisition_index] = fit_1["center"]
        tau1_rt_ps_records[acquisition_index] = fit_1rt["center"]
        tau2_ps_records[acquisition_index] = fit_2["center"]
        tau2_rt_ps_records[acquisition_index] = fit_2rt["center"]
        epsilon1_ps_records[acquisition_index] = fit_1["center"] - fit_1rt["center"] / 2
        epsilon2_ps_records[acquisition_index] = fit_2["center"] - fit_2rt["center"] / 2

        Ta_s_records[acquisition_index] = state["Ta_s"]
        Ta_rt_s_records[acquisition_index] = state["Ta_rt_s"]


        # print(acquisition["point_ps"])
        # tau_ref_ps, tau_ref_uncertainty_ps, N_ref_samples = qcs_ref_estimator(
        #     acquisition_ref_1 - acquisition_ref_0,
        #     acquisition_ref_0,
        #     t_eval_ps=acquisition["point_ps"],
        # )

        ref_delay_ps = acquisition_ref_1 - acquisition_ref_0
        keep = ref_delay_ps <= 3_000_000
        tau1_ref_ps, tau_ref_uncertainty_ps, N_ref_samples = qcs_ref_estimator(
            ref_delay_ps[keep],
            acquisition_ref_0[keep],
            t_eval_ps=acquisition["point_ps"],
        )
        ref_delay_ps = acquisition_ref_2 - acquisition_ref_0
        keep = ref_delay_ps <= 3_000_000
        tau2_ref_ps, tau_ref_uncertainty_ps, N_ref_samples = qcs_ref_estimator(
            ref_delay_ps[keep],
            acquisition_ref_0[keep],
            t_eval_ps=acquisition["point_ps"],
        )

        tau1_ref_ps_records[acquisition_index] = tau1_ref_ps
        tau2_ref_ps_records[acquisition_index] = tau2_ref_ps
        T_u0 = 0.0

        state["tau1_ps"] = fit_1["center"]
        state["tau2_ps"] = fit_2["center"]
        state["T_lastmid_ps"] = acquisition["point_ps"]
        state["T_lastu0_ps"] = T_u0

        index_1rt = end_index_1rt
        index_2rt = end_index_2rt

        state["tau1_rt_ps"] = fit_1rt["center"]
        state["tau2_rt_ps"] = fit_2rt["center"]

        # Advance both channel indices and move chronologically onward.
        acquisition_index += 1
        index_0 = end_index_0
        index_1 = end_index_1
        index_2 = end_index_2
        window_start_ps = window_end_ps

    # ------------------------------------------------------------
    # After scan: plot results
    # ------------------------------------------------------------

    # Step 1: remove the first six completed acquisitions from all records.
    # start_index = 6
    start_index = 1
    record_slice = slice(min(start_index, acquisition_index), acquisition_index)
    point_records = point_records[record_slice]
    tau1_ps_records = tau1_ps_records[record_slice]
    tau2_ps_records = tau2_ps_records[record_slice]
    tau1_rt_ps_records = tau1_rt_ps_records[record_slice]
    tau2_rt_ps_records = tau2_rt_ps_records[record_slice]
    epsilon1_ps_records = epsilon1_ps_records[record_slice]
    epsilon2_ps_records = epsilon2_ps_records[record_slice]
    tau1_ref_ps_records = tau1_ref_ps_records[record_slice]
    tau2_ref_ps_records = tau2_ref_ps_records[record_slice]
    Ta_s_records = Ta_s_records[record_slice]
    Ta_rt_s_records = Ta_rt_s_records[record_slice]
    acquisition_index = len(point_records)

    results = {
        "center": point_records,

        "tau1": tau1_ps_records,
        "tau1_rt": tau1_rt_ps_records,
        "tau1_ref": tau1_ref_ps_records,
        "epsilon1": epsilon1_ps_records,
        "tau2": tau2_ps_records,
        "tau2_rt": tau2_rt_ps_records,
        "tau2_ref": tau2_ref_ps_records,
        "epsilon2": epsilon2_ps_records,
        
        "Ta": Ta_s_records,
        "Ta_rt": Ta_rt_s_records,

    }
    results.update(qcs_plot(results))
    return results


def qcs_plot(results):
    """Plot saved traces using the same figures as the read-only kernel."""
    if "tau1" not in results:
        return _qcs_plot_two_nodes(results)

    point_records = results["center"]
    tau1_ps_records = results["tau1"]
    tau2_ps_records = results["tau2"]
    tau1_rt_ps_records = results["tau1_rt"]
    tau2_rt_ps_records = results["tau2_rt"]
    tau1_ref_ps_records = results["tau1_ref"]
    tau2_ref_ps_records = results["tau2_ref"]
    epsilon1_ps_records = results["epsilon1"]
    epsilon2_ps_records = results["epsilon2"]

    # Fig1: one way details
    fig1, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    time_s = point_records * 1e-12

    for ax, tau, tau_ref, node in (
        (axes[0], tau1_ps_records, tau1_ref_ps_records, 1),
        (axes[1], tau2_ps_records, tau2_ref_ps_records, 2),
    ):
        tau_diff = tau - tau_ref
        ax.plot(time_s, tau - tau[0], "o-", color="#7FA6C4",
                label=rf"$\tau_{node}$", ms=2)
        ax.plot(time_s, tau_ref - tau_ref[0], "o-", color="#D9A080",
                label=rf"$\tau_{{{node},\mathrm{{ref}}}}$", ms=2)
        ax.plot(time_s, tau_diff - tau_diff[0], "o-", color="#8FB39A",
                label=rf"$\tau_{{{node},\mathrm{{diff}}}}$", ms=2)
        ax.set_ylabel("Time Offset (ps)")
        ax.grid(True)
        ax.legend()

    axes[1].set_xlabel("Time (s)")
    fig1.tight_layout()


    # Fig2: two way details
    fig2, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    time_s = point_records * 1e-12
    
    for ax, tau, node in (
        (axes[0], tau1_rt_ps_records, 1),
        (axes[1], tau2_rt_ps_records, 2),
    ):
        # tau_diff = tau - tau_ref
        ax.plot(time_s, tau - tau[0], "o-", color="#7FA6C4",
                label=rf"$\tau_{{{node},\mathrm{{RT}}}}$", ms=2)
        # ax.plot(time_s, tau_ref - tau_ref[0], "o-", color="#D9A080",
        #         label=rf"$\tau_{{{node},\mathrm{{ref}}}}$")
        # ax.plot(time_s, tau_diff - tau_diff[0], "o-", color="#8FB39A",
        #         label=rf"$\tau_{{{node},\mathrm{{diff}}}}$")
        ax.set_ylabel("Time Offset (ps)")
        ax.grid(True)
        ax.legend()
    
    axes[1].set_xlabel("Time (s)")
    fig2.tight_layout()


    # Fig3: summaries
    fig3, axes = plt.subplots(1, 2, sharex=True, figsize=(10, 7))
    time_s = point_records * 1e-12
    
    for ax, tau, tau_ref, epsilon, node in (
        (axes[0], tau1_ps_records, tau1_ref_ps_records, epsilon1_ps_records, 1),
        (axes[1], tau2_ps_records, tau2_ref_ps_records, epsilon2_ps_records, 2),
    ):
        tau_diff = tau - tau_ref
        epsilon_diff = epsilon - tau_ref
        ax.plot(time_s, tau - np.mean(tau), "-", color="#569FD6",
                        label=rf"$\tau_{node}$", lw=1.25)
        ax.plot(time_s, epsilon_diff - np.mean(epsilon_diff), "-", color="#D87474",
                        label=rf"$\epsilon_{{{node},\mathrm{{diff}}}}$", lw=1.5)
        # ax.plot(time_s, tau - np.mean(tau), "o-", color="#569FD6",
        #         label=rf"$\tau_{node}$", ms=2)
        # ax.plot(time_s, tau_ref - tau_ref[0], "o-", color="#D9A080",
        #         label=rf"$\tau_{{{node},\mathrm{{ref}}}}$")
        # ax.plot(time_s, tau_diff - np.mean(tau_diff), "o-", color="#8FB39A",
        #         label=rf"$\tau_{{{node},\mathrm{{diff}}}}$", ms=2)
        # ax.plot(time_s, epsilon_diff - np.mean(epsilon_diff), "o-", color="#D87474",
        #         label=rf"$\epsilon_{{{node},\mathrm{{diff}}}}$", ms=2)
        ax.set_ylabel("Time Offset (ps)")
        ax.set_ylim(-15, 15)
        ax.grid(True)
        ax.legend()
    
    axes[1].set_xlabel("Time (s)")
    fig3.tight_layout()


    print("tau1_diff", np.std(tau1_ps_records - tau1_ref_ps_records))
    print("tau2_diff", np.std(tau2_ps_records - tau2_ref_ps_records))
    print("epsilon1_diff", np.std(epsilon1_ps_records - tau1_ref_ps_records))
    print("epsilon2_diff", np.std(epsilon2_ps_records - tau2_ref_ps_records))
    print("tau1_ref", np.std(tau1_ref_ps_records))
    print("tau2_ref", np.std(tau2_ref_ps_records))

    plt.show()

    return {"figure1": fig1, "figure2": fig2, "figure3": fig3}


def qcs_plot_20261208(results, results2):
    """Plot saved traces using the same figures as the read-only kernel."""
    
    point_records = results["center"]
    tau1_ps_records = results["tau1"]
    tau2_ps_records = results["tau2"]
    tau1_rt_ps_records = results["tau1_rt"]
    tau2_rt_ps_records = results["tau2_rt"]
    tau1_ref_ps_records = results["tau1_ref"]
    tau2_ref_ps_records = results["tau2_ref"]
    epsilon1_ps_records = results["epsilon1"]
    epsilon2_ps_records = results["epsilon2"]

    point_records2 = results2["center"]
    tau3_ps_records = results2["tau"]
    tau3_rt_ps_records = results2["tau_rt"]
    tau3_ref_ps_records = results2["tau_ref"]
    epsilon3_ps_records = results2["epsilon"]

    # Fig1: one way details
    fig1, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    time_s = point_records * 1e-12

    for ax, tau, tau_ref, node in (
        (axes[0], tau1_ps_records, tau1_ref_ps_records, 1),
        (axes[1], tau2_ps_records, tau2_ref_ps_records, 2),
    ):
        tau_diff = tau - tau_ref
        ax.plot(time_s, tau - tau[0], "o-", color="#7FA6C4",
                label=rf"$\tau_{node}$", ms=2)
        ax.plot(time_s, tau_ref - tau_ref[0], "o-", color="#D9A080",
                label=rf"$\tau_{{{node},\mathrm{{ref}}}}$", ms=2)
        ax.plot(time_s, tau_diff - tau_diff[0], "o-", color="#8FB39A",
                label=rf"$\tau_{{{node},\mathrm{{diff}}}}$", ms=2)
        ax.set_ylabel("Time Offset (ps)")
        ax.grid(True)
        ax.legend()

    axes[1].set_xlabel("Time (s)")
    fig1.tight_layout()


    # Fig2: two way details
    fig2, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    time_s = point_records * 1e-12
    
    for ax, tau, node in (
        (axes[0], tau1_rt_ps_records, 1),
        (axes[1], tau2_rt_ps_records, 2),
    ):
        # tau_diff = tau - tau_ref
        ax.plot(time_s, tau - tau[0], "o-", color="#7FA6C4",
                label=rf"$\tau_{{{node},\mathrm{{RT}}}}$", ms=2)
        # ax.plot(time_s, tau_ref - tau_ref[0], "o-", color="#D9A080",
        #         label=rf"$\tau_{{{node},\mathrm{{ref}}}}$")
        # ax.plot(time_s, tau_diff - tau_diff[0], "o-", color="#8FB39A",
        #         label=rf"$\tau_{{{node},\mathrm{{diff}}}}$")
        ax.set_ylabel("Time Offset (ps)")
        ax.grid(True)
        ax.legend()
    
    axes[1].set_xlabel("Time (s)")
    fig2.tight_layout()


    # Fig3: summaries
    fig3, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    time_s = point_records * 1e-12
    time_s2 = point_records2 * 1e-12
    
    for ax, T, tau, tau_ref, epsilon, node in (
        (axes[0], time_s, tau1_ps_records, tau1_ref_ps_records, epsilon1_ps_records, 1),
        (axes[1], time_s, tau2_ps_records, tau2_ref_ps_records, epsilon2_ps_records, 2),
        (axes[2], time_s2, tau3_ps_records, tau3_ref_ps_records, epsilon3_ps_records, 3),
    ):
        tau_diff = tau - tau_ref
        epsilon_diff = epsilon - tau_ref
        ax.plot(T, tau - np.mean(tau), "-", color="#569FD6",
                        label=rf"$\tau_{node}$", lw=1.25)
        ax.plot(T, epsilon_diff - np.mean(epsilon_diff), "-", color="#D87474",
                        label=rf"$\epsilon_{{{node},\mathrm{{diff}}}}$", lw=1.5)
        # ax.plot(time_s, tau - np.mean(tau), "o-", color="#569FD6",
        #         label=rf"$\tau_{node}$", ms=2)
        # ax.plot(time_s, tau_ref - tau_ref[0], "o-", color="#D9A080",
        #         label=rf"$\tau_{{{node},\mathrm{{ref}}}}$")
        # ax.plot(time_s, tau_diff - np.mean(tau_diff), "o-", color="#8FB39A",
        #         label=rf"$\tau_{{{node},\mathrm{{diff}}}}$", ms=2)
        # ax.plot(time_s, epsilon_diff - np.mean(epsilon_diff), "o-", color="#D87474",
        #         label=rf"$\epsilon_{{{node},\mathrm{{diff}}}}$", ms=2)
        ax.set_xlim(0, 300)
        ax.set_ylabel("Time Offset (ps)")
        ax.set_ylim(-15, 15)
        ax.grid(True)
        ax.legend()
    
    axes[2].set_xlabel("Time (s)")
    fig3.tight_layout()


    print("tau1_diff", np.std(tau1_ps_records - tau1_ref_ps_records))
    print("tau2_diff", np.std(tau2_ps_records - tau2_ref_ps_records))
    print("tau3_diff", np.std(tau3_ps_records - tau3_ref_ps_records))
    print("epsilon1_diff", np.std(epsilon1_ps_records - tau1_ref_ps_records))
    print("epsilon2_diff", np.std(epsilon2_ps_records - tau2_ref_ps_records))
    print("epsilon3_diff", np.std(epsilon3_ps_records - tau3_ref_ps_records))
    print("tau1_ref", np.std(tau1_ref_ps_records))
    print("tau2_ref", np.std(tau2_ref_ps_records))
    print("tau3_ref", np.std(tau3_ref_ps_records))

    plt.show()
    fig3.savefig("20261208_4nodes.png", dpi=600, bbox_inches="tight")

    return {"figure1": fig1, "figure2": fig2, "figure3": fig3}
