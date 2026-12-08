from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator


# ------------------------------------------------------------
# Figure 1: Precision vs Acquisition Time - 200m
# ------------------------------------------------------------

# DATA_DIR = (
#     Path(__file__).resolve().parent.parent
#     / "20261129_QCS_3Node_LinkVerification"
# )
# SWEEPS = (
#     ("1 clock", DATA_DIR / "023_50MHz_900s_1clock_sep", "tab:blue"),
#     ("2 clocks", DATA_DIR / "027_50MHz_900s_2clock_sep", "tab:red"),
# )

Ta_s = np.array([0.0500, 0.0793, 0.1256, 0.1582,
                 0.199, 0.251, 0.316, 0.398,
                 0.500, 0.0629, 0.631, 0.793,
                 0.0998, 0.999, 1.258, 1.584,
                 1.994, 2.510, 3.161, 3.979,
                 5.010, 6.308, 7.942, 10.0])
TtE = 480
epsilon_Esync_std = np.array([4.8514, 3.8904, 3.1853, 2.9195,
                              2.6282, 2.3778, 2.1771, 1.9889, 
                              1.7733, 4.3480, 1.6751, 1.4304,
                              3.5554, 1.3512, 1.2419, 1.1309,
                              0.9562, 0.8974, 0.7459, 0.6943,
                              0.5657, 0.5445, 0.4987, 0.5170])
TtQ = 600
epsilon_Qsync_std = np.array([4.8450, 3.9248, 3.1508, 2.8740,
                              2.6070, 2.3494, 2.1495, 1.9449,
                              1.7865, 4.3750, 1.6622, 1.5038,
                              3.5196, 1.3629, 1.2728, 1.1673,
                              1.1126, 0.9724, 0.9216, 0.8652,
                              0.8296, 0.7783, 0.7529, 0.7020])

sort_idx = np.argsort(Ta_s)
Ta_s = np.asarray(Ta_s)[sort_idx]
epsilon_Qsync_std = np.asarray(epsilon_Qsync_std)[sort_idx]
epsilon_Esync_std = np.asarray(epsilon_Esync_std)[sort_idx]

N_Esync = np.floor(TtE / Ta_s).astype(int)
err_epsilon_Esync_std = epsilon_Esync_std / np.sqrt(2 * (N_Esync - 1))
N_Qsync = np.floor(TtQ / Ta_s).astype(int)
err_epsilon_Qsync_std = epsilon_Qsync_std / np.sqrt(2 * (N_Qsync - 1))

# plt.rcParams["font.family"] = "Arial"
# plt.rcParams["mathtext.fontset"] = "custom"
# plt.rcParams["mathtext.rm"] = "Arial"
# plt.rcParams["mathtext.it"] = "Arial:italic"
# plt.rcParams["mathtext.bf"] = "Arial:bold"
# plt.rcParams.update({
#     "font.family": "Liberation Sans",
#     "font.size": 12,
#     "mathtext.fontset": "custom",
#     "mathtext.rm": "Liberation Sans",
#     "mathtext.it": "Liberation Sans:italic",
#     "mathtext.bf": "Liberation Sans:bold",
# })

fig1 = plt.figure()
fit_time_s = np.geomspace(Ta_s.min(), Ta_s.max(), 300)
log_time = np.log10(Ta_s)
log_fit_time = np.log10(fit_time_s)

for values, errors, total_duration_s, color, label in (
    (epsilon_Esync_std, err_epsilon_Esync_std, TtE, "#547FA3", "Esync"),
    (epsilon_Qsync_std, err_epsilon_Qsync_std, TtQ, "#FF954F", "Qsync"),
):
    # Fit log10(std) = slope * log10(Ta) + intercept.
    log_errors = errors / (values * np.log(10))
    # polyfit weights multiply residuals. Treat input errors as absolute 1σ.
    coefficients = np.polyfit(log_time, np.log10(values), 1, w=1 / log_errors)
    # coefficients = np.polyfit(log_time, np.log10(values), 1)
    log_fit = np.polyval(coefficients, log_fit_time)

    # Approximate std sampling error for independent Gaussian acquisition windows.
    fit_values = 10 ** log_fit
    sample_count = np.floor(total_duration_s / fit_time_s).astype(int)
    fit_std_error = fit_values / np.sqrt(2 * (sample_count - 1))

    plt.fill_between(
        fit_time_s,
        fit_values - fit_std_error,
        fit_values + fit_std_error,
        color=color,
        alpha=0.2,
        linewidth=0,
    )
    plt.plot(
        fit_time_s,
        fit_values,
        "--",
        color=color,
        alpha=0.75,
        label=f"{label} fit",
    )
    plt.errorbar(
        Ta_s,
        values,
        yerr=errors,
        fmt=".",
        color=color,
        ecolor=color,
        elinewidth=0.8,
        capsize=2,
        # label=label,
        label=f"{label} data",
        zorder=3,
        ms=8,
    )
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Acquisition Interval (s)", fontsize=12)
plt.ylabel("TDEV (ps)", fontsize=12)
plt.legend(fontsize=10)

ax = plt.gca()
ax.set_xticks([0.1, 1, 10])
ax.set_xticklabels(["0.1", "1", "10"], fontsize=12)
ax.xaxis.set_minor_locator(NullLocator())
ax.set_yticks([0.2, 0.5, 1, 2, 5])
ax.set_yticklabels(["0.2", "0.5", "1", "2", "5"], fontsize=12)
ax.yaxis.set_minor_locator(NullLocator())

ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.tick_params(which="both", direction="in", top=True, right=True)
plt.xlim(0.05, 10)
plt.ylim(0.4, 5)
plt.grid(True, which="both", ls="--", alpha=0.7)



# ------------------------------------------------------------
# Figure 2: Precision vs Distance - 2s
# ------------------------------------------------------------

TaQ = 600
Length = [1, 200, 5_000, 10_000, 16_000]
epsilon_Qsync_std = [1.1691, 1.2336, 1.2457, 1.4066, 1.8253]
N_Qsync = np.floor(TtQ / 2.0).astype(int)
err_epsilon_Qsync_std = epsilon_Qsync_std / np.sqrt(2 * (N_Qsync - 1))

loss_rate = 0.21
fit_length = np.linspace(np.min(Length), np.max(Length), 100)
loss = loss_rate * fit_length / 1000
N_photon = np.power(10, -loss/10)
epsilon_Qsync_std_pred = epsilon_Qsync_std[0] / np.sqrt(N_photon)

fig2 = plt.figure()
plt.errorbar(
    Length,
    epsilon_Qsync_std,
    yerr=err_epsilon_Qsync_std,
    fmt=".",
    color=color,
    ecolor=color,
    elinewidth=0.8,
    capsize=2,
    # label=label,
    label=f"{label} data",
    zorder=3,
    ms=8,
)
plt.plot(
    fit_length,
    epsilon_Qsync_std_pred,
    "--",
    color="#547FA3",
    alpha=0.75,
    label=f"{label} fit",
)

# plt.xscale("log")
plt.yscale("log")
plt.xlabel("Link Length (km)", fontsize=12)
plt.ylabel("TDEV (ps)", fontsize=12)

ax = plt.gca()
ax.set_xticks([0, 5000, 10000, 15000])
ax.set_xticklabels(["0", "5", "10", "15"], fontsize=12)
ax.xaxis.set_minor_locator(NullLocator())
ax.set_yticks([1.0, 1.5, 2.0])
ax.set_yticklabels(["1.0", "1.5", "2.0"], fontsize=12)
ax.yaxis.set_minor_locator(NullLocator())
plt.grid(True, which="both", ls="--", alpha=0.7)
# plt.legend(fontsize=10)




plt.show()
