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
from qcs_analyzer.qcs_kernal import qcs_plot, qcs_kernal_sep_readonly, qcs_plot_20261208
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

MODE = "Process"
# MODE = "Truncate"
# MODE = "Trace_readonly"
# MODE = "Trace_plot"
# MODE = "Trace_plot_20261208"
# MODE = "G2"
# MODE = "Freq_Test"


if __name__ == "__main__":
    if MODE == "Process":
        timetag_to_h5_sep(align_triggers=False)
        # timetag_to_h5_divider(divider=10)
        sys.exit()
    elif MODE == "Truncate":
        truncate_timetag_sep(2)
        sys.exit()
    elif MODE == "Trace_plot":
        qcs_result = load_dict_npz()  # Select the saved NPZ file in a dialog.
        qcs_plot(qcs_result)
    elif MODE == "Trace_plot_20261208":
        qcs_result = load_dict_npz()
        qcs_result2 = load_dict_npz()
        qcs_plot_20261208(qcs_result, qcs_result2)
    else:
        t1_ps, ch1, t2_ps, ch2, t3_ps, ch3, filename = load_timetag_sep(
            include_node2=True
        )
        print(r"Data import complete.")

        t1_ps = t1_ps - t1_ps[0]
        t2_ps = t2_ps - t2_ps[0]
        t3_ps = t3_ps - t3_ps[0]

        t1_ps, ch1, t2_ps, ch2, t3_ps, ch3, details = timetag_correction_sep_short(
            t1_ps, ch1, t2_ps, ch2,
            t3_ps=t3_ps,
            ch3=ch3,
            time_start_s=1,
            ch_qutag=3,
            ch_hh=7,
            ch_node2=12,
            return_parameters=True,
        )

        if MODE == "Trace_readonly":
            Ta_s = 2.0
            qcs_result = qcs_kernal_sep_readonly(
                t1_ps,
                ch1,
                t2_ps,
                ch2,
                t3_ps,
                ch3,
        
                Ta_s_init=Ta_s,
        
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
                t_center=50000.63,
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


    sys.exit()
    
