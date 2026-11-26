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
from qcs_analyzer.qcs_kernal import qcs_kernal_sep, qcs_plot, qcs_kernal_sep_readonly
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

__all__ = _QCS_ANALYZER_PUBLIC_API

# MODE = "Process"
# MODE = "Trace"
MODE = "Trace_readonly"
# MODE = "G2"
# MODE = "Freq_Test"


if __name__ == "__main__":
    if MODE == "Process":
        # timetag_to_h5_sep()
        timetag_to_h5_sep(align_triggers=False)
        # timetag_to_h5_TTXonly()
        # timetag_to_h5_divider(divider=10)
        # truncate_timetag_sep(5)
        sys.exit()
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
        # print(np.size(tref1))
        # print(np.size(tref2))

        if MODE == "Trace":
            Ta_s = 2.0
            qcs_result = qcs_kernal_sep_readonly(
                t1_ps,
                ch1,
                t2_ps,
                ch2,
        
                Ta_s_init=Ta_s,
                tau_ps_init=29491209,
                # tau_ps_init=28991684,
                tau_rt_ps_init=58968630,
        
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
        
                Freq = 50e6,
        
                T_calib = 67758.085,
                T_calib_rt = 107332.02,
            )
            save_dict_npz(qcs_result)
            sys.exit()

        elif MODE == "Trace_readonly":

            # result = global_freq_alignment_g2(
            #     t1_ps[ch1 == 1],
            #     t2_ps[ch2 == 6],
            #     init_time_offset_range_ms=200,
            #     init_bin_number=1_000_000,
            #     sweep_center_ps_per_s=0,
            #     sweep_range_ps_per_s=100,
            #     coarse_steps=20,
            #     time_offset_range_ns=1000,
            #     show_plot=True,
            # )
            # print(f"Clock skew correction: {result['skew_s_per_s']:.3e} s/s")
            # print(f"Relative offset: {result['offset_ps']:.1f} ps")
            # t2_ps = t2_ps+ result['offset_ps']
            # sys.exit()

                
            Ta_s = 2.0
            qcs_result = qcs_kernal_sep_readonly(
                t1_ps,
                ch1,
                t2_ps,
                ch2,
        
                Ta_s_init=Ta_s,
                # tau_ps_init=29491209,
                # tau_rt_ps_init=58968630,
        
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
        
                Freq = 50e6,
        
                # T_calib = 67758.085,
                # T_calib_rt = 107332.02,
            )
            save_dict_npz(qcs_result)
            sys.exit()

        elif MODE == "G2":
            results = g2_process_sep(
                # t1_ps[ch1==1],
                t1_ps[ch1==3],
                # t2_ps[ch2==6],
                t2_ps[ch2==7],
                # t1_ps[ch1==2],
                # t_center=67.754,
                # t_center=107.32,
                # t_center=29489.62,
                # t_center=58968.63,
                t_center = 0.0,
                t_stop=10,
                t_span=500,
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
    
    t1_ps, ch1, t2_ps, ch2, details = timetag_correction_sep(
        t1_ps, ch1, t2_ps, ch2,
        ch_qutag=3,
        ch_hh=7,
        return_parameters=True,
        correction_mode="first",
        # correction_mode="global",
        # correction_mode="per_trigger",
    )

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
    
