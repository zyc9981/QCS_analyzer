"""Run 24 logarithmically spaced acquisition times from 0.05 to 10 s."""

import gc
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from qcs_analyzer.io import load_timetag_sep
from qcs_analyzer.analysis import timetag_correction_sep_short
from qcs_analyzer.qcs_kernal import qcs_kernal_sep_readonly
from qcs_analyzer.results import save_dict_npz


INPUT = (
    Path(__file__).resolve().parent.parent
    / "20261129_QCS_3Node_LinkVerification"
    / "011_100MHz_Qsync_SoftClock_sep.h5"
)
OUTPUT_DIR = INPUT.with_suffix("")
TA_VALUES = np.geomspace(0.05, 10.0, 24)
TA_LABELS = tuple(format(value, ".9g") for value in TA_VALUES)


def close_shown_figures(*args, **kwargs):
    plt.close("all")


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for label in TA_LABELS:
        output = OUTPUT_DIR / f"{label.replace('.', 'p')}.npz"
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite {output}")

    plt.show = close_shown_figures
    print(f"Loading {INPUT}", flush=True)

    t1_ps, ch1, t2_ps, ch2, filename = load_timetag_sep(str(INPUT))
    print(r"Data import complete.")

    t1_ps = t1_ps - t1_ps[0]
    t2_ps = t2_ps - t2_ps[0]

    t1_ps, ch1, t2_ps, ch2, details = timetag_correction_sep_short(
        t1_ps, ch1, t2_ps, ch2,
        time_start_s=1,
        ch_qutag=3,
        ch_hh=7,
        return_parameters=True,
    )

    for ta_s, label in zip(TA_VALUES, TA_LABELS):
        output = OUTPUT_DIR / f"{label.replace('.', 'p')}.npz"
        print(f"Starting Ta_s={label} s", flush=True)
        qcs_result = qcs_kernal_sep_readonly(
            t1_ps,
            ch1,
            t2_ps,
            ch2,
    
            Ta_s_init=ta_s,
            # tau_ps_init=858_000,
            # tau_rt_ps_init=1700_000,
            # tau_ps_init=24608_000,
            # tau_rt_ps_init=49216_000,
            # tau_ps_init=29491209,
            # tau_rt_ps_init=58968630,
    
            fit_curve="g2calib_2",
            time_bin_ps_init=10,
            # Ta_s_max=10,
            Ta_s_max=ta_s,
            tau_span_ps_init=1000e3,
    
            # Ta_ref_s=0.1,
            Ta_ref_s=ta_s,
            # show_fit=True,
    
            # Ta_rt_s_max=30,
            Ta_rt_s_max=ta_s,
    
            Freq = 100e6,
        )
        plt.close("all")
        saved = save_dict_npz(qcs_result, output_filename=str(output))
        print(f"Saved Ta_s={label} s: {saved}", flush=True)
        del qcs_result
        gc.collect()


if __name__ == "__main__":
    main()
