"""Backward-compatible entry point for the QCS analyzer.

For new code, import from the focused ``qcs_analyzer`` modules instead:

* ``qcs_analyzer.io`` — load, merge, and truncate timetags
* ``qcs_analyzer.analysis`` — correction, g2 processing, and fitting
* ``qcs_analyzer.plotting`` — visualisations
* ``qcs_analyzer.results`` — save and load processed results
* ``qcs_analyzer.config`` — configure the default file-dialog folder
"""

# Re-export every public function from qcs_analyzer's focused submodules. This
# lets an existing notebook use one import, for example:
#     from QCS_delay_estimator_v4 import *
# Private helpers (names beginning with _) intentionally remain internal.
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft
from qcs_analyzer import *
from qcs_analyzer import __all__ as _QCS_ANALYZER_PUBLIC_API
from qcs_analyzer.analysis import g2_process_sep, timetag_correction_sep
from qcs_analyzer.io import load_timetag, load_timetag_sep, timetag_to_h5_TTXonly
from qcs_analyzer.results import save_time_dependent_results, save_dict_npz, load_dict_npz
from qcs_analyzer.qcs_kernal import qcs_kernal_sep, qcs_print, qcs_kernal_sep_readonly
from qcs_analyzer.allan_deviation import (
    allan_deviation_estimator_sep,
    allan_deviation_estimator_single_channel,
    allan_deviation_estimator_tau_input,
)
from qcs_analyzer.global_freq_analysis import global_freq_alignment, global_freq_alignment_g2
from qcs_analyzer.freq_test import (
    plot_photon_virtual_clock,
    scan_photon_virtual_clock_ppm,
)
from qcs_analyzer.tcspc_waveform import fit_tcspc_waveform

__all__ = _QCS_ANALYZER_PUBLIC_API

# MODE = "Process"
# MODE = "Truncate"
# MODE = "Trace"
# MODE = "Trace_readonly"
# MODE = "Trace_print"
# MODE = "G2"
# MODE = "Freq_Test"
MODE = "TCSPC"


if __name__ == "__main__":
    if MODE == "Process":
        # timetag_to_h5_sep()
        timetag_to_h5_sep(align_triggers=False)
        # timetag_to_h5_TTXonly()
        # timetag_to_h5_divider(divider=10)
        sys.exit()
    elif MODE == "Truncate":
        truncate_timetag_sep(2)
        sys.exit()
    elif MODE == "Trace_print":
        results = load_dict_npz()
        qcs_print(results)
    elif MODE == "TCSPC":
        t1_ps, ch1, t2_ps, ch2, filename = load_timetag_sep()
        print(r"Data import complete.")

        t2_ps = t2_ps[ch2==7]
        t2_ps = t2_ps - t2_ps[0]
        photon_times_ps = t2_ps

        period_ps = 1280/33 * 8
        N_0 = 4
        N_1 = 4
        phase_ps = (photon_times_ps - photon_times_ps[0]) % period_ps

        # Use 1 ps bins; the final bin may be shorter than 1 ps.
        edges = np.arange(0, period_ps, 1.0)
        edges = np.append(edges, period_ps)
        hist, edges = np.histogram(phase_ps, bins=edges)
        bin_centers_ns = (edges[:-1] + edges[1:]) / 2 * 1e-3

        plt.figure()
        plt.plot(bin_centers_ns, hist)
        plt.xlabel("Time within folding period (ns)")
        plt.ylabel("Photon counts per bin")
        plt.grid(True)
        plt.tight_layout()
        # plt.show()

        from scipy.ndimage import gaussian_filter1d

        # Combined jitter in ps RMS
        sigma_snspd_ps = 47.0 / (2 * np.sqrt(2 * np.log(2)))  # FWHM → RMS
        sigma_tagger_ps = 8.0
        sigma_total_ps = np.hypot(sigma_snspd_ps, sigma_tagger_ps)

        # Circular Gaussian filtering requires equal bins across the period.
        uniform_bins = max(1, round(period_ps))
        measured, uniform_edges = np.histogram(
            phase_ps, bins=uniform_bins, range=(0, period_ps)
        )
        bin_width_ps = uniform_edges[1] - uniform_edges[0]
        sigma_bins = sigma_total_ps / bin_width_ps

        # Iterative Poisson deconvolution with periodic boundaries.
        measured = measured.astype(float)
        estimate = np.full_like(measured, max(measured.mean(), 1e-12))

        iterations = 100
        for _ in range(iterations):
            blurred = gaussian_filter1d(estimate, sigma_bins, mode="wrap")
            ratio = measured / np.maximum(blurred, 1e-12)
            estimate *= gaussian_filter1d(ratio, sigma_bins, mode="wrap")

        # Check the reconstruction by applying the timing response again.
        reconvolved = gaussian_filter1d(estimate, sigma_bins, mode="wrap")
        time_ns = (uniform_edges[:-1] + uniform_edges[1:]) / 2 * 1e-3

        print("Histogram bin width: 1 ps (final bin may be shorter)")
        print("Deconvolution bin width:", bin_width_ps, "ps")
        print("Jitter sigma:", sigma_total_ps, "ps")
        print("Gaussian sigma:", sigma_bins, "bins")

        # Set these to the known repeating transmitter pattern and symbol time.
        fit_pattern = [0] * N_0 + [1] * N_1
        fit_symbol_time_ps = 1280 / 33
        fit_level_0 = 0.0
        fit_level_1 = 1.0
        fit_period_ps = len(fit_pattern) * fit_symbol_time_ps
        fit_bin_width_ps = 1.0
        fit_bins = max(1, round(fit_period_ps / fit_bin_width_ps))
        fit_phase_ps = photon_times_ps % fit_period_ps
        fit_hist, fit_edges = np.histogram(
            fit_phase_ps, bins=fit_bins, range=(0, fit_period_ps)
        )
        fit_result = fit_tcspc_waveform(
            fit_hist, fit_edges, fit_pattern, fit_symbol_time_ps, sigma_total_ps,
            level_0=fit_level_0, level_1=fit_level_1,
        )
        print(f"Fitted 10–90% rise/fall: {fit_result['rise_fall_10_90_ps']:.3f} ps")
        print(f"Fitted phase: {fit_result['phase_ps']:.3f} ps")

        fig_fit, axes_fit = plt.subplots(2, 1, sharex=True)
        fit_time_ns = fit_result["time_ps"] * 1e-3
        axes_fit[0].step(fit_time_ns, fit_hist, where="mid", label="Measured")
        axes_fit[0].plot(fit_time_ns, fit_result["fitted_counts"], label="Fitted TCSPC")
        axes_fit[0].set_ylabel("Counts per bin")
        axes_fit[0].legend()
        axes_fit[0].grid(True)
        axes_fit[1].plot(fit_time_ns, fit_result["reconstructed_waveform"])
        axes_fit[1].set_xlabel("Time within pattern (ns)")
        axes_fit[1].set_ylabel("Relative optical rate")
        axes_fit[1].grid(True)
        fig_fit.tight_layout()

        # plt.figure()
        # plt.plot(time_ns, measured, label="Measured", alpha=0.7)
        # plt.plot(time_ns, estimate, label="Deconvolved")
        # plt.plot(time_ns, reconvolved, "--", label="Reconvolved")
        # plt.xlabel("Time within folding period (ns)")
        # plt.ylabel("Counts per bin")
        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()
        plt.show()
    else:
        t1_ps, ch1, t2_ps, ch2, filename = load_timetag_sep()
        print(r"Data import complete.")

        t1_ps = t1_ps - t1_ps[0]
        t2_ps = t2_ps - t2_ps[0]

        # hh_ch6_raw_ps = t2_ps[ch2 == 6].copy()
        # hh_ch6_raw_ps = t1_ps[ch1 == 1].copy()

        # t1_ps, ch1, t2_ps, ch2, details = timetag_correction_sep(
        #     t1_ps, ch1, t2_ps, ch2,
        #     ch_qutag=3,
        #     ch_hh=7,
        #     return_parameters=True,
        #     # correction_mode="first",
        #     correction_mode="last",
        #     # correction_mode="global",
        #     # correction_mode="per_trigger",
        # )
        t1_ps, ch1, t2_ps, ch2, details = timetag_correction_sep_short(
            t1_ps, ch1, t2_ps, ch2,
            time_start_s=1,
            ch_qutag=3,
            ch_hh=7,
            return_parameters=True,
        )
        # tref1 = t1_ps[ch1 == 3]
        # tref2 = t2_ps[ch2 == 7]
        # print (np.size(tref1))
        # print(np.size(tref2))

        if MODE == "Trace":
            Ta_s = 0.1
            qcs_result = qcs_kernal_sep_readonly(
                t1_ps,
                ch1,
                t2_ps,
                ch2,
        
                Ta_s_init=Ta_s,
                # tau_ps_init=29491209,
                # tau_ps_init=28991684,
                # tau_rt_ps_init=58968630,
        
                fit_curve="g2calib_2",
                time_bin_ps_init=20,
                # Ta_s_max=10,
                Ta_s_max=Ta_s,
                tau_span_ps_init=1000e3,
        
                # Ta_ref_s=0.1,
                Ta_ref_s=Ta_s,
                # show_fit=True,
                # second_order_fit=True,
        
                # Ta_rt_s_max=30,
                Ta_rt_s_max=Ta_s,
        
                Freq = 100e6,
        
                # T_calib = 67758.085,
                # T_calib_rt = 107332.02,
            )
            save_dict_npz(qcs_result)
            sys.exit()

        elif MODE == "Trace_readonly":
           
            Ta_s = 2.0
            qcs_result = qcs_kernal_sep_readonly(
                t1_ps,
                ch1,
                t2_ps,
                ch2,
        
                Ta_s_init=Ta_s,
                # tau_ps_init=858_000,
                # tau_rt_ps_init=1700_000,
                # tau_ps_init=24608_000,
                # tau_rt_ps_init=49216_000,
                # tau_ps_init=49347_000,
                # tau_rt_ps_init=98400_000,
                # tau_ps_init=78710_000,
                # tau_rt_ps_init=157420_000,
        
                fit_curve="g2calib_2",
                time_bin_ps_init=10,
                # Ta_s_max=10,
                Ta_s_max=Ta_s,
                tau_span_ps_init=1000e3,
        
                # Ta_ref_s=0.1,
                Ta_ref_s=Ta_s,
                # show_fit=True,
        
                # Ta_rt_s_max=30,
                Ta_rt_s_max=Ta_s,
        
                Freq = 100e6,
        
                # T_calib = 67758.085,
                # T_calib_rt = 107332.02,
            )
            save_dict_npz(qcs_result)
            sys.exit()

        elif MODE == "G2":
            results = g2_process_sep(
                t1_ps[ch1==1],
                # t1_ps[ch1==3],
                # t2_ps[ch2==6],
                # t2_ps[ch2==7],
                t1_ps[ch1==2],
                # t_center=67.754,
                # t_center=107.32,
                # t_center=29489.62,
                t_center=98712.63,
                # t_center = 1600.0,
                t_stop=2,
                t_span=2000,
                # t_span=50,
                time_bin=0.02,
                # time_bin=2,
                sig_half=5.0,
                freq=50e6,
                filename=filename,
            )
            g2_plot(results=results)
            # save_g2_results(results)
            sys.exit()

        elif MODE == "Freq_Test":
            # plot_photon_virtual_clock(
            #     hh_ch6_raw_ps,
            #     rep_hz=49999982.5,
            #     bins=256,
            #     channel_name="HH ch1",
            #     show_plot=True
            # )
            ppm_scan = scan_photon_virtual_clock_ppm(
                hh_ch6_raw_ps,
                nominal_rep_hz=50e6,
                ppm_min=-0.001,
                ppm_max=0.001,
                ppm_step=0.00001,
                bins=1024,
                channel_name="HydraHarp physical input 1",
                show_live_plot=False,
            )
            period_ps = ppm_scan["period_ps"]
            phase_ps = ppm_scan["phase_ps"]
            counts = ppm_scan["counts"]
            print(
                f"Best scan point: {ppm_scan['best_ppm']:+.6f} ppm; "
                f"repetition rate={ppm_scan['best_rep_hz']:.9f} Hz; "
                f"period={period_ps:.6f} ps"
            )


    sys.exit()

    # results = load_g2_results()
    # fit = fit_g2(
    #     results,
    #     curve="expogaussconv",
    #     parameters={
    #         # "center": 67.7,
    #         "center": 107.32,
    #         "height": 100,
    #         "gamma": 0.1,
    #         "sigma": 0.02,
    #         "offset": 1,
    #     },
    #     fit_window=8,
    #     use_rate=50e6,
    #     show=True,
    # )
    # print(f"sigma: {fit["parameters"]["sigma"]:.8g}", f"gamma: {fit["parameters"]["gamma"]:.8g}", f"center: {fit["parameters"]["center"]:.8g}")
    # sys.exit()
    # region Gauss Fit
    # fit = fit_g2(
    #     results,
    #     curve="gaussian",
    #     parameters={
    #         "center": -0.02,
    #         "height": 30000,
    #         "sigma": 0.002,
    #         "offset": 0.0,
    #     },
    #     fit_window=8,
    #     use_rate=50e6,
    #     show=True,
    # )
    # print(f"sigma: {fit["parameters"]["sigma"]:.8g}")
    # sys.exit()
    # endregion

    # qcs_results = load_dict_npz()
    # tau_diff = qcs_results["tau_diff"]
    # tau_rt = qcs_results["tau_rt"]
    # t = qcs_results["center"]
    # # mask = (t < 480e12) & np.isfinite(tau_diff)
    # tau_diff = tau_diff - np.mean(tau_diff)
    # # tau_diff = tau_diff[mask]
    # tau_rt = tau_rt - np.mean(tau_rt)
    # # tau_rt = tau_rt[mask]
    # s1 = np.std(tau_diff, ddof=1)
    # s2 = np.std(tau_rt, ddof=1)
    # print("error_diff:", s1)
    # print("error_rt:", s2)
    # N = len(tau_diff)
    # se_s1 = s1 / np.sqrt(2 * (N - 1))
    # print(se_s1)
    # se_s2 = s2 / np.sqrt(2 * (N - 1))
    # print(se_s2)
    # CC = qcs_results["CC"]
    # print(np.mean(CC))
    # qcs_plot(qcs_results)
    # sys.exit()

    # t1_ps, ch1, filename = load_timetag(return_filename=True)
    t1_ps, ch1, t2_ps, ch2, filename = load_timetag_sep()
    print(r"Data import complete.")

    # t01_us = 1794337862493679
    # t02_us = 1794337862881127
    # # offset_ps = (t02_us - t01_us) * 1_000_000 - 20_000_000_000
    # offset_ps = (t02_us - t01_us) * 1_000_000

    # a = t1_ps[ch1==3][0] - t1_ps[0]
    # b = t2_ps[ch2==7][0] - t2_ps[0] + offset_ps
    # # b = t2_ps[ch2==7][0] - t2_ps[0]
    # print(a * 1e-9)
    # print(b * 1e-9)
    # print(b * 1e-9 - a * 1e-9)
    # t1_ps = t1_ps - t1_ps[0]
    # t2_ps = t2_ps - t2_ps[0] + offset_ps
    # sys.exit()

    # region ADEV
    # Single-channel ADEV against tagger 1's timebase, using uncorrected data.
    # adev_result = allan_deviation_estimator_single_channel(
    #     t1_ps,
    #     ch1,
    #     ch_clk=2,
    #     nominal_frequency_hz=None,
    #     number_of_tau_points=200,
    # )
    # save_dict_npz({
    #     key: value
    #     for key, value in adev_result.items()
    #     if key not in ("x_samples_ps", "figure", "axis")
    # })

    # adev_result = allan_deviation_estimator_sep(t1_ps, ch1, t1_ps, ch1, number_of_tau_points=500, ch_clk_0=3, ch_clk_1=4)
    # save_dict_npz({
    #     key: value
    #     for key, value in adev_result.items()
    #     if key not in ("x_samples_ps", "figure", "axis")
    # })

    # qcs_result = load_dict_npz()
    # adev_result = allan_deviation_estimator_tau_input(qcs_result["tau_ref"], qcs_result["center"], number_of_tau_points=200)
    # # save_dict_npz(adev_result)
    # adev_result = allan_deviation_estimator_tau_input(qcs_result["tau"], qcs_result["center"], number_of_tau_points=200)
    # # save_dict_npz(adev_result)
    # sys.exit()
    # endregion

    # qcs_results = load_dict_npz()
    # fig1, axes = plt.subplots(3, 1, sharex=True, squeeze=False)
    # axes = axes[:, 0]
    # ax1 = axes[0]
    # tau = qcs_results["tau"]
    # ax1.plot(qcs_results["center"] * 1e-12, tau - tau[0], "-", linewidth=2.0)
    # ax1.set_ylabel(r"$\tau$ (ps)")
    # ax1.grid(True)
    # ax2 = axes[1]
    # tau_ref = qcs_results["tau_ref"]
    # ax2.plot(qcs_results["center"] * 1e-12, tau_ref - tau_ref[0], "-", linewidth=2.0)
    # ax2.set_ylabel(r"$\tau$ (ps)")
    # ax2.grid(True)
    # ax3 = axes[2]
    # tau_diff = qcs_results["tau_diff"]
    # ax3.plot(qcs_results["center"] * 1e-12, tau_diff - np.mean(tau_diff), "-", linewidth=2.0)
    # ax3.set_ylabel(r"$\tau$ (ps)")
    # ax3.grid(True)
    # axes[-1].set_xlabel("Record Points (s)")
    # fig1.tight_layout()
    # plt.show()

    sys.exit()
    
