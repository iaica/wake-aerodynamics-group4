"""Compare the HAWC2 LES/DWM ghost-turbine results of this study with Steiner et al. (2026).

Steiner, J. et al. (2026), A multi-fidelity model intercomparison for wake steering of a large
turbine in a conventionally neutral atmospheric boundary layer, Wind Energ. Sci. 11, 1679-1703.
Their Setup I, aligned case (gamma = 0), HAWC2 ghost turbines in the wake of a single IEA 22 MW
turbine, is the same configuration as the les_<xx>D / dwm_<xx>D runs of this study.

Paper values are read off the published figures (rendered at 300-400 dpi), accuracy about
+-0.02 in relative error / normalised deficit:
- Fig. 6  : relative power error of the DWM ghost turbine (dotted bars), gamma = 0
- Fig. 8  : relative DEL error, DWM ghost vs LES ghost turbine, gamma = 0
- Fig. C1 : normalised hub-height velocity deficit at y = 0, single turbine, aligned

This study (from the HAWC2 result files in <run-dir>/res):
- relative errors (DWM - LES) / LES of mean electrical power and of the 1 Hz DELs of the
  tower bottom fore-aft moment (m = 4), blade root flapwise moment (m = 10, mean of 3 blades)
  and tower top yaw moment (yaw bearing Mz, m = 4; the paper does not state its exponent)
- hub-height deficit (U_free - U_case) / U0 from the HAWC2 free wind at the hub point,
  U_free from free_n2D
- tower fore-aft response frequency of each case from the peak of its tower-top fore-aft
  acceleration PSD (0.1-0.5 Hz), and the 3P frequency of each case from its mean rotor speed

Outputs (in --out-dir)
----------------------
- steiner2026_comparison.png : six panels, paper vs this study
- steiner2026_comparison.csv : the numbers behind the figure

Usage:
    python scripts/hawc2/compare_steiner2026.py
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from analyse_hawc2_loads import (COLOR_DWM, COLOR_FREE, COLOR_LES, HAWC2_DIR, NPERSEG, REPO, del_stats,
                                 load_case)

# 0-based channel indices (channel number - 1 in the .sel files)
CH = dict(rpm=2, wsp_hub=13, tower_fa=30, yaw_mz=35, flap=(39, 42, 45), tt_acc_fa=51, power_el=61)
LOADS = {  # name: (channels, Woehler exponent, label)
    "blade_flap": (CH["flap"], 10, "Blade root flapwise DEL"),
    "tower_fa": ((CH["tower_fa"],), 4, "Tower bottom fore-aft DEL"),
    "tower_yaw": ((CH["yaw_mz"],), 4, "Tower top yaw DEL"),
}

# --- Steiner et al. (2026), read off the figures, gamma = 0, DWM ghost vs LES ghost -------------
PAPER_X = np.array([2, 4, 6, 8, 10, 12, 14])
PAPER_ERR = {
    "power": np.array([-0.15, -0.01, 0.00, 0.03, 0.05, 0.05, 0.05]),  # Fig. 6
    "blade_flap": np.array([0.15, 0.00, -0.12, -0.08, -0.04, -0.06, -0.05]),  # Fig. 8
    "tower_fa": np.array([-0.31, -0.61, -0.54, -0.38, -0.33, -0.30, -0.27]),  # Fig. 8
    "tower_yaw": np.array([0.04, 0.08, 0.10, 0.105, 0.10, 0.08, 0.075]),  # Fig. 8
}
PAPER_DEF_X = np.array([4, 6, 8, 10, 12, 14])  # Fig. C1, single turbine, peak at y = 0
PAPER_DEF = {"LES": np.array([0.51, 0.37, 0.29, 0.24, 0.20, 0.18]),
             "DWM": np.array([0.50, 0.36, 0.27, 0.24, 0.20, 0.17])}
COLOR_PAPER = "#b59a2a"  # the paper's DWM colour, darkened


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-dir", type=Path, default=HAWC2_DIR / "runs", help="HAWC2 run folder with res/")
    p.add_argument("--out-dir", type=Path, default=REPO / "plots" / "steiner2026_comparison", help="output folder")
    p.add_argument("--x-d", type=int, nargs="+", default=[5, 10], help="downstream distances [D]")
    p.add_argument("--dpi", type=int, default=150, help="figure resolution")
    return p.parse_args()


def case_values(t, d):
    row = dict(P_el_kW=d[:, CH["power_el"]].mean() / 1e3, U_hub=d[:, CH["wsp_hub"]].mean(),
               rpm=d[:, CH["rpm"]].mean())
    for name, (chans, m, _) in LOADS.items():
        row[f"DEL_{name}"] = np.mean([del_stats(t, d[:, c] / 1e3, m)[0] for c in chans])
    return row


def tower_frequency(t, d):
    """Peak of the tower-top fore-aft acceleration PSD between 0.1 and 0.5 Hz."""
    f, p = welch(d[:, CH["tt_acc_fa"]], fs=1 / (t[1] - t[0]), window="hann", nperseg=NPERSEG)
    band = (f > 0.1) & (f < 0.5)
    return f[band][np.argmax(p[band])]


def main():
    args = parse_args()
    res = args.run_dir / "res"
    data = {c: load_case(res, c) for c in ["free_n2D"] + [f"{k}_{x:02d}D" for x in args.x_d for k in ("les", "dwm")]}
    vals = {c: case_values(*td) for c, td in data.items()}
    f_peak = {c: tower_frequency(*td) for c, td in data.items()}
    U0 = 9.22

    rows = []
    for x in args.x_d:
        les, dwm = vals[f"les_{x:02d}D"], vals[f"dwm_{x:02d}D"]
        row = dict(x_D=x, err_power=dwm["P_el_kW"] / les["P_el_kW"] - 1)
        for name in LOADS:
            row[f"err_{name}"] = dwm[f"DEL_{name}"] / les[f"DEL_{name}"] - 1
        for k, v in (("LES", les), ("DWM", dwm)):
            row[f"deficit_hub_{k}"] = (vals["free_n2D"]["U_hub"] - v["U_hub"]) / U0
            row[f"f3P_{k}_Hz"] = 3 * v["rpm"] / 60
            row[f"f_tower_peak_{k}_Hz"] = f_peak[f"{k.lower()}_{x:02d}D"]
            row[f"P_el_{k}_kW"] = v["P_el_kW"]
            for name in LOADS:
                row[f"DEL_{name}_{k}_MNm"] = v[f"DEL_{name}"]
        for name, arr in PAPER_ERR.items():
            row[f"paper_err_{name}"] = np.interp(x, PAPER_X, arr)
        row["paper_deficit_LES"] = np.interp(x, PAPER_DEF_X, PAPER_DEF["LES"], left=np.nan)
        row["paper_deficit_DWM"] = np.interp(x, PAPER_DEF_X, PAPER_DEF["DWM"], left=np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["f_tower_peak_free_Hz"] = f_peak["free_n2D"]
    df["f3P_free_Hz"] = 3 * vals["free_n2D"]["rpm"] / 60
    for name in LOADS:
        df[f"DEL_{name}_free_MNm"] = vals["free_n2D"][f"DEL_{name}"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "steiner2026_comparison.csv", index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.T)

    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    xs = df.x_D.values
    paper_kw = dict(color=COLOR_PAPER, marker="s", ms=5, lw=1.5, label="Steiner et al. 2026: DWM vs LES (ghost)")
    ours_kw = dict(color=COLOR_DWM, marker="o", ms=9, ls="none", mec="k", label="This study: DWM vs LES (ghost)")

    ax = axs[0, 0]
    ax.plot(PAPER_DEF_X, PAPER_DEF["LES"], color=COLOR_LES, ls="--", marker="s", ms=4, label="Paper LES")
    ax.plot(PAPER_DEF_X, PAPER_DEF["DWM"], color=COLOR_PAPER, ls="--", marker="s", ms=4, label="Paper DWM")
    ax.plot(xs, df.deficit_hub_LES, color=COLOR_LES, marker="o", ms=9, ls="none", mec="k", label="This study LES")
    ax.plot(xs, df.deficit_hub_DWM, color=COLOR_DWM, marker="o", ms=9, ls="none", mec="k", label="This study DWM")
    ax.set(title="(a) Mean hub-height deficit $\\Delta U/U_{hub}$ (paper: Fig. C1)", ylabel="$\\Delta U/U_{hub}$ [-]",
           ylim=(0, 0.65))
    ax.legend(fontsize=8)

    panels = [("power", "(b) Mean power (paper: Fig. 6)"),
              ("blade_flap", "(c) Blade root flapwise DEL, m=10 (paper: Fig. 8)"),
              ("tower_fa", "(d) Tower bottom fore-aft DEL, m=4 (paper: Fig. 8)"),
              ("tower_yaw", "(e) Tower top yaw DEL, m=4 (paper: Fig. 8)")]
    for ax, (name, title) in zip([axs[0, 1], axs[0, 2], axs[1, 0], axs[1, 1]], panels):
        ax.axhline(0, color="k", lw=0.8)
        ax.plot(PAPER_X, PAPER_ERR[name], **paper_kw)
        ax.plot(xs, df[f"err_{name}"], **ours_kw)
        for x, e in zip(xs, df[f"err_{name}"]):
            ax.annotate(f"{e:+.0%}", (x, e), textcoords="offset points", xytext=(10, -3), fontsize=9)
        ax.set(title=title, ylabel="(DWM - LES) / LES [-]")
        ax.set_ylim(min(-0.85, ax.get_ylim()[0]), max(0.4, ax.get_ylim()[1]))
    axs[0, 1].legend(fontsize=8, loc="lower right")

    ax = axs[1, 2]
    cases = ["free_n2D"] + [f"{k}_{x:02d}D" for x in args.x_d for k in ("les", "dwm")]
    f3p = [3 * vals[c]["rpm"] / 60 for c in cases]
    dels = [vals[c]["DEL_tower_fa"] for c in cases]
    colors = [COLOR_FREE if c.startswith("free") else COLOR_LES if c.startswith("les") else COLOR_DWM for c in cases]
    fmin, fmax = min(f_peak.values()), max(f_peak.values())
    ax.axvspan(fmin, fmax, color="k", alpha=0.12,
               label=f"tower FA response peak, all cases\n({fmin:.2f}-{fmax:.2f} Hz, tower-top acc. PSD)")
    ax.scatter(f3p, dels, c=colors, s=80, edgecolors="k", zorder=3)
    for c, f, dl in zip(cases, f3p, dels):
        ax.annotate(c, (f, dl), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set(title="(f) Tower bottom fore-aft DEL vs 3P frequency", xlabel="3P from mean rotor speed [Hz]",
           ylabel="DEL [MNm]", ylim=(0, 1.25 * max(dels)))
    ax.legend(fontsize=8, loc="upper right")
    for ax in axs.flat[:5]:
        ax.set_xlabel("Downstream distance x/D")
        ax.set_xlim(0, 15)
        ax.grid(alpha=0.3)
    axs[1, 2].grid(alpha=0.3)
    fig.suptitle("HAWC2 ghost turbine in the wake of an IEA 22 MW turbine, aligned: this study vs Steiner et al. (2026)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "steiner2026_comparison.png", dpi=args.dpi)
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
