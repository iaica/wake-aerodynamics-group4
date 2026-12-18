"""Loads, DELs, spectra and mean operating values from the HAWC2 LES/DWM/reconstructed/free-stream runs.

Reads the HAWC2 binary results in <run-dir>/res (cases from make_hawc2_boxes.py:
les_<xx>D, dwm_<xx>D, rec_<xx>D (reconstructed LES flow, if present), free_n2D) with
wetb.hawc2.Hawc2io.ReadHawc2 and, for each case:

- tower bottom fore-aft moment (tower base Mx, tower coordinates) and blade root flapwise
  moments (blade 1-3 root Mx, blade coordinates)
- 1 Hz damage equivalent loads with wetb.fatigue_tools.fatigue.eq_load (rainflow_windap,
  46 bins), Woehler exponent m = 4 (tower) and m = 10 (blades), over the whole record
  (neq = record length in s) and over 600 s segments (mean and std); the blade DEL is the
  mean of the three blades
- mean electrical power (generator servo), mean aero power, mean rotor-averaged free wind
  speed and rotor-averaged turbulence intensity std/mean of that same signal, and mean
  wind speed and TI (std/mean) at the rotor centre (free wind Vy at the hub point)

Outputs (in --out-dir)
----------------------
- timeseries_<signal>_<xx>D.png : LES, DWM and reconstructed at that distance, free stream
  in grey, versus LES time (t_LES = t_window_start + t_HAWC2 from <run-dir>/cases.json);
  --t-zoom limits it
- psd_<signal>_<xx>D.png : Welch PSD (Hann, 2^14 samples), log-log, 1P/3P/6P marked
- bars_relative_to_les.png : difference from the LES at the same distance in % for the DWM
  and reconstructed cases: tower and blade DEL (whole record) and mean electrical power
- summary.csv : one row per case (also printed); the dwm and rec rows also hold their DELs
  divided by the LES DELs at the same distance (columns ..._ratio_LES)

Usage:
    python scripts/hawc2/analyse_hawc2_loads.py
    python scripts/hawc2/analyse_hawc2_loads.py --run-dir scripts/hawc2/runs --t-zoom 2000 2300
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from wetb.fatigue_tools.fatigue import eq_load
from wetb.hawc2.Hawc2io import ReadHawc2

HAWC2_DIR = Path(__file__).resolve().parent
REPO = HAWC2_DIR.parents[1]

COLOR_LES = "#2a78d6"  # same as scripts/dwm/dwm_meandering_centre.py
COLOR_DWM = "#eb6834"
COLOR_REC = "#2ca02c"
COLOR_FREE = "#8c8c8c"

# 0-based channel indices in the result files (channel number - 1, see the .sel files)
CH = dict(rpm=2, wsp_hub=13, power_aero=26, wsp_rotor=29, tower_fa=30, flap1=39, flap2=42, flap3=45, power_el=61)
SIGNALS = {  # name: (channels, Woehler exponent, label)
    "tower_fa": ([CH["tower_fa"]], 4, "Tower bottom fore-aft moment"),
    "blade_flap": ([CH["flap1"], CH["flap2"], CH["flap3"]], 10, "Blade root flapwise moment"),
}
BAR_PANELS = {  # summary column: panel title of the bars relative to the LES
    "DEL_tower_fa_m4_MNm": "Tower bottom fore-aft DEL (m = 4)",
    "DEL_blade_flap_m10_MNm": "Blade root flapwise DEL (m = 10)",
    "P_el_mean_kW": "Mean electrical power",
}
SEGMENT_S = 600.0
NPERSEG = 2 ** 14


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=HAWC2_DIR / "runs",
                   help="HAWC2 run folder with res/ and cases.json")
    p.add_argument("--out-dir", type=Path, default=REPO / "plots" / "hawc2_loads", help="output folder")
    p.add_argument("--t-zoom", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                   help="LES time window [s] for the time series plots (default: whole record)")
    p.add_argument("--dpi", type=int, default=150, help="figure resolution")
    return p.parse_args()


def load_case(res_dir, case):
    """Time [s] and data (n, channels) of one HAWC2 binary result file.

    The binary time channel is stored as int16 with a scale factor (~0.1 s resolution), so
    the time axis is rebuilt from the first sample and the sampling frequency in the header.
    """
    reader = ReadHawc2(str(res_dir / case))
    data = reader.ReadAll()
    t = data[0, 0] + np.arange(len(data)) / reader.Freq
    return t, data


def del_1hz(x, m, duration):
    """1 Hz damage equivalent load of x for Woehler exponent m."""
    return eq_load(x, no_bins=46, m=[m], neq=[duration])[0][0]


def del_stats(t, x, m):
    """DEL over the whole record and mean/std of the DELs of full 600 s segments."""
    dt = t[1] - t[0]
    duration = len(t) * dt
    whole = del_1hz(x, m, duration)
    n_seg = int(round(SEGMENT_S / dt))
    segs = [del_1hz(x[i:i + n_seg], m, SEGMENT_S) for i in range(0, len(x) - n_seg + 1, n_seg)]
    return whole, np.mean(segs), np.std(segs, ddof=1) if len(segs) > 1 else np.nan, len(segs)


def analyse(case, t, d):
    row = dict(case=case, duration_s=len(t) * (t[1] - t[0]))
    for name, (chans, m, _) in SIGNALS.items():
        stats = np.array([del_stats(t, d[:, c] / 1e3, m) for c in chans])  # kNm -> MNm
        whole, seg_mean, seg_std, n_seg = stats.mean(axis=0)  # mean over blades
        row.update({f"DEL_{name}_m{m}_MNm": whole, f"DEL_{name}_m{m}_seg_mean_MNm": seg_mean,
                    f"DEL_{name}_m{m}_seg_std_MNm": seg_std, "n_segments": int(n_seg)})
    u = d[:, CH["wsp_rotor"]]
    u_hub = d[:, CH["wsp_hub"]]
    row.update(P_el_mean_kW=d[:, CH["power_el"]].mean() / 1e3, P_aero_mean_kW=d[:, CH["power_aero"]].mean(),
               U_rotor_mean_ms=u.mean(), TI_rotor=u.std() / u.mean(),
               U_hub_mean_ms=u_hub.mean(), TI_hub=u_hub.std() / u_hub.mean(),
               rotor_speed_mean_rpm=d[:, CH["rpm"]].mean())
    return row


def case_style(case):
    if case.startswith("les"):
        return "LES", COLOR_LES, 1.0
    if case.startswith("dwm"):
        return "DWM", COLOR_DWM, 1.0
    if case.startswith("rec"):
        return "Reconstructed", COLOR_REC, 1.0
    return "Free stream", COLOR_FREE, 0.8


def add_les_ratios(summary):
    """DEL columns of the dwm/rec rows divided by the LES row at the same distance."""
    del_cols = [c for c in summary.columns if c.startswith("DEL_") and not c.endswith("_seg_std_MNm")]
    for col in del_cols:
        ratio = pd.Series(np.nan, index=summary.index)
        for case in summary.index:
            m = re.fullmatch(r"(dwm|rec)_(\d+D)", case)
            if m and f"les_{m.group(2)}" in summary.index:
                ratio[case] = summary.at[case, col] / summary.at[f"les_{m.group(2)}", col]
        summary[col.replace("_MNm", "_ratio_LES")] = ratio
    return summary


def plot_timeseries(cases, data, signal, x_d, t0, t_zoom):
    chans, _, label = SIGNALS[signal]
    fig, ax = plt.subplots(figsize=(11, 4))
    for case in cases:
        t, d = data[case]
        name, color, lw = case_style(case)
        t_les = t0 + t
        m = slice(None) if t_zoom is None else (t_les >= t_zoom[0]) & (t_les <= t_zoom[1])
        ax.plot(t_les[m], d[m, chans[0]] / 1e3, color=color, lw=lw * 0.6, label=name,
                alpha=0.7 if name == "Free stream" else 0.9, zorder=1 if name == "Free stream" else 2)
    blade = " (blade 1)" if len(chans) > 1 else ""
    ax.set_title(f"{label}{blade}, turbine at {x_d}D")
    ax.set_xlabel("LES time [s]")
    ax.set_ylabel("Moment [MNm]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_psd(cases, data, signal, x_d, rows):
    chans, _, label = SIGNALS[signal]
    fig, ax = plt.subplots(figsize=(8, 5))
    for case in cases:
        t, d = data[case]
        name, color, lw = case_style(case)
        f, p = welch(d[:, chans[0]] / 1e3, fs=1 / (t[1] - t[0]), window="hann", nperseg=NPERSEG)
        k = (f >= 0.005) & (f <= 5)
        f1p = rows[case]["rotor_speed_mean_rpm"] / 60
        ax.loglog(f[k], p[k], color=color, lw=lw, label=f"{name} (1P = {f1p:.3f} Hz)",
                  zorder=1 if name == "Free stream" else 2)
        for n in (1, 3, 6):
            ax.axvline(n * f1p, color=color, ls="--", lw=0.8, alpha=0.6)
    blade = " (blade 1)" if len(chans) > 1 else ""
    ax.set_title(f"{label}{blade}, turbine at {x_d}D\ndashed: 1P, 3P, 6P of each case (mean rotor speed)",
                 fontsize=10)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("PSD [MNm$^2$/Hz]")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def plot_bars_relative_to_les(summary, distances):
    """Difference from the LES at the same distance [%], one panel per quantity.

    Distances without an LES case are left out; returns None if there is nothing to plot.
    """
    distances = [x_d for x_d in distances if f"les_{x_d:02d}D" in summary.index]
    kinds = [k for k in ("dwm", "rec") if any(f"{k}_{x_d:02d}D" in summary.index for x_d in distances)]
    if not kinds:
        return None
    width = 0.8 / max(len(kinds), 2)
    fig, axes = plt.subplots(1, len(BAR_PANELS), figsize=(11, 4.2), sharey=True)
    for ax, (col, title) in zip(axes, BAR_PANELS.items()):
        for i, kind in enumerate(kinds):
            name, color, _ = case_style(kind)
            pos = [j for j, x_d in enumerate(distances) if f"{kind}_{x_d:02d}D" in summary.index]
            diff = [100 * (summary.at[f"{kind}_{distances[j]:02d}D", col]
                           / summary.at[f"les_{distances[j]:02d}D", col] - 1) for j in pos]
            bars = ax.bar(np.array(pos) + (i - (len(kinds) - 1) / 2) * width, diff, width, color=color,
                          edgecolor="white", linewidth=1.5, label=name, zorder=2)
            ax.bar_label(bars, labels=[f"{v:+.1f}%" for v in diff], padding=3, fontsize=9)
        ax.axhline(0, color="black", lw=1, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(distances)), [f"{x_d}D" for x_d in distances])
        ax.set_xlim(-0.6, len(distances) - 0.4)
        ax.set_xlabel("Turbine position")
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].margins(y=0.12)  # room for the value labels (shared y axis)
    axes[0].set_ylabel("Difference from LES [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(kinds), fontsize=9, frameon=False)
    fig.suptitle("Loads and power relative to the LES (LES = 0%)", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = args.run_dir / "res"
    info = json.loads((args.run_dir / "cases.json").read_text())
    t0 = info["t_window_start"]

    cases = sorted(f.stem for f in res_dir.glob("*.sel"))
    if not cases:
        raise SystemExit(f"No HAWC2 results in {res_dir}")
    data, rows = {}, {}
    for case in cases:
        print(f"Reading {case}", flush=True)
        data[case] = load_case(res_dir, case)
        rows[case] = analyse(case, *data[case])

    summary = add_les_ratios(pd.DataFrame(rows.values()).set_index("case"))
    summary.to_csv(args.out_dir / "summary.csv", float_format="%.6g")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.4g}".format):
        print(summary.T)

    distances = sorted({int(m.group(1)) for c in cases if (m := re.fullmatch(r"(?:les|dwm|rec)_(\d+)D", c))})
    free = [c for c in cases if c.startswith("free")]
    for x_d in distances:
        group = [c for c in (f"les_{x_d:02d}D", f"dwm_{x_d:02d}D", f"rec_{x_d:02d}D") if c in data] + free
        group = free + [c for c in group if c not in free]  # free stream drawn first (behind)
        for signal in SIGNALS:
            for kind, fig in [("timeseries", plot_timeseries(group, data, signal, x_d, t0, args.t_zoom)),
                              ("psd", plot_psd(group, data, signal, x_d, rows))]:
                path = args.out_dir / f"{kind}_{signal}_{x_d:02d}D.png"
                fig.savefig(path, dpi=args.dpi)
                plt.close(fig)
                print(f"Saved {path}")

    fig = plot_bars_relative_to_les(summary, distances)
    if fig is not None:
        path = args.out_dir / "bars_relative_to_les.png"
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
