"""
convolution_distributions.py
============================
Beyond the mean: what the passive-tracer assumption predicts for the
*distribution* of the wake, and plots to compare it with LES.

If D_i(y, z) = D_mov(y - Yc_i, z - Zc_i) for every frame i, then not only the
mean but the whole time series at a fixed point is set by D_mov and eta(t).
Two predicted fixed-frame ensembles are built, frame by frame:

  "meander only"  D_mov(y - eta_i)                 mean moving-frame wake, shifted by eta_i
                                                   -> fluctuations due to meandering ONLY
  "independent"   D_mov,k(y - eta_i), k = perm(i)  a randomly chosen *other* re-centred
                                                   frame (with its own turbulence), shifted by eta_i
                                                   -> what LES should look like if wake shape and
                                                      wake position are statistically independent

The "independent" ensemble is the convolution test applied to every frame instead
of to the mean: its time mean is ~D_pred, and its histograms can be compared
one-to-one with the LES fixed-frame histograms.

Variance decomposition (independence):
  Var_fix(y) = E_eta[ Var_mov(y - eta) ]           moving-frame turbulence, smeared
             + Var_eta[ D_mov(y - eta) ]           meandering-induced ("meander only")

Usage
-----
    from convolution_test import run_convolution_test
    from convolution_distributions import run_distributions, plot_all

    res  = run_convolution_test(D, y, z, Yc, Zc, box=(-3, 3, -1.7, 1.7))
    dist = run_distributions(D, y, z, Yc, Zc, res)
    figs = plot_all(dist, y, z, probes=(0.0, 0.5, 1.0))
"""
import warnings
import numpy as np
from scipy import stats

# all-NaN columns at the masked edges are expected; silence nanstd/nanpercentile warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

from convolution_test import _Shifter

# Fixed colour per ensemble (same everywhere); line style is a second cue.
STYLE = {
    "fix":   dict(color="#2b2b2b", ls="-",  label="LES fixed frame"),
    "mov":   dict(color="#2a78d6", ls="-",  label="LES moving frame"),
    "indep": dict(color="#eb6834", ls="--", label="predicted (independent)"),
    "mean":  dict(color="#1baf7a", ls=":",  label="predicted (meander only)"),
}


def run_distributions(D, y, z, Yc, Zc, res, seed=0):
    """Build the four ensembles along the hub-height row and the centre column.

    D, y, z, Yc, Zc : same inputs as run_convolution_test
    res             : output of run_convolution_test (uses res["D_mov"])
    Returns arrays of shape (N, ny) for rows and (N, nz) for columns.
    """
    D, y, z = np.asarray(D), np.asarray(y), np.asarray(z)
    Yc, Zc = np.asarray(Yc), np.asarray(Zc)
    keep = np.isfinite(Yc) & np.isfinite(Zc)          # same frames as the mean test
    D, Yc, Zc = D[keep], Yc[keep], Zc[keep]
    N = len(Yc)

    sh = _Shifter(y, z)
    D_mov = res["D_mov"]
    iz0, iy0 = np.argmin(np.abs(z)), np.argmin(np.abs(y))
    perm = np.random.default_rng(seed).permutation(N)

    rows = {k: np.empty((N, len(y))) for k in STYLE}
    cols = {k: np.empty((N, len(z))) for k in STYLE}
    for i in range(N):
        Dm_i = sh(D[i], Yc[i], Zc[i])                  # re-centred frame i
        k = perm[i]
        Dm_k = sh(D[k], Yc[k], Zc[k])                  # re-centred *other* frame k
        fields = {
            "fix":   D[i],
            "mov":   Dm_i,
            "indep": sh(Dm_k, -Yc[i], -Zc[i]),         # shape of k at position of i
            "mean":  sh(D_mov, -Yc[i], -Zc[i]),        # mean shape at position of i
        }
        for name, f in fields.items():
            rows[name][i] = f[iz0, :]
            cols[name][i] = f[:, iy0]

    return dict(rows=rows, cols=cols, Yc=Yc, Zc=Zc, N=N,
                D_fix=res["D_fix"], D_mov=D_mov, D_pred=res["D_pred"],
                iz0=iz0, iy0=iy0)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def plot_meandering(dist, unit="R"):
    """Histograms of eta_y, eta_z with a Gaussian of the same mean/std, and the joint PDF."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, eta, name in [(ax[0], dist["Yc"], r"$\eta_y$"), (ax[1], dist["Zc"], r"$\eta_z$")]:
        mu, sd = eta.mean(), eta.std()
        a.hist(eta, bins=40, density=True, color="#9ec5f4", edgecolor="white", lw=0.5)
        x = np.linspace(eta.min(), eta.max(), 200)
        a.plot(x, stats.norm.pdf(x, mu, sd), color="#2b2b2b", lw=2, label="Gaussian, same μ, σ")
        a.set(xlabel=f"{name} [{unit}]", ylabel="PDF",
              title=f"{name}: σ = {sd:.3f}{unit}, skew = {stats.skew(eta):.2f}, "
                    f"exc. kurt = {stats.kurtosis(eta):.2f}")
        a.legend(frameon=False); _clean(a)
    h = ax[2].hist2d(dist["Yc"], dist["Zc"], bins=40, cmap="Blues", density=True)
    fig.colorbar(h[3], ax=ax[2], label="joint PDF")
    r = np.corrcoef(dist["Yc"], dist["Zc"])[0, 1]
    ax[2].set(xlabel=rf"$\eta_y$ [{unit}]", ylabel=rf"$\eta_z$ [{unit}]", aspect="equal",
              title=f"joint p(η_y, η_z), corr = {r:.2f}")
    fig.suptitle("Meandering distribution  p(η)  — the kernel of the convolution")
    fig.tight_layout()
    return fig


def plot_anatomy(dist, y, unit="R"):
    """Convolution, hub-height row: kernel p(eta_y) on top, profiles below (shared y-axis)."""
    import matplotlib.pyplot as plt
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 2]))
    a0.hist(dist["Yc"], bins=40, density=True, color="#c3c2b7", edgecolor="white", lw=0.5)
    a0.set(ylabel=r"p($\eta_y$)", title="kernel  p(η_y)  (marginal; the 2-D test uses the joint p)")
    _clean(a0)
    iz0 = dist["iz0"]
    a1.plot(y, dist["D_mov"][iz0], lw=2, **{**STYLE["mov"], "label": r"$D_{mov}$ (vs. $y'$)"})
    a1.plot(y, dist["D_fix"][iz0], lw=2, **{**STYLE["fix"], "label": r"$D_{fix}$ LES"})
    a1.plot(y, dist["D_pred"][iz0], lw=2,
            **{**STYLE["indep"], "label": r"$D_{mov} * p$ (prediction)"})
    a1.set(xlabel=f"y [{unit}]", ylabel="deficit", title="moving wake  ∗  kernel  →  prediction")
    a1.legend(frameon=False); _clean(a1)
    fig.tight_layout()
    return fig


def plot_spread(dist, y, z, axis="y", unit="R"):
    """Percentile bands of the instantaneous profiles + std profiles.

    axis = "y": hub-height row, "z": centre column.
    """
    import matplotlib.pyplot as plt
    data = dist["rows"] if axis == "y" else dist["cols"]
    x = y if axis == "y" else z
    panels = [("fix", f"{axis} [{unit}]"), ("mov", f"{axis}' (moving) [{unit}]"),
              ("indep", f"{axis} [{unit}]")]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4), sharey=False)
    for a, (name, xl) in zip(ax[:3], panels):
        d, c = data[name], STYLE[name]["color"]
        p5, p25, p50, p75, p95 = np.nanpercentile(d, [5, 25, 50, 75, 95], axis=0)
        a.fill_between(x, p5, p95, color=c, alpha=0.15, lw=0, label="5–95 %")
        a.fill_between(x, p25, p75, color=c, alpha=0.35, lw=0, label="25–75 %")
        a.plot(x, np.nanmean(d, axis=0), color=c, lw=2, label="mean")
        a.plot(x, p50, color=c, lw=1, ls="--", label="median")
        a.set(xlabel=xl, ylabel="deficit", title=STYLE[name]["label"])
        a.legend(frameon=False, fontsize=8); _clean(a)
    ylim = (min(a.get_ylim()[0] for a in ax[:3]), max(a.get_ylim()[1] for a in ax[:3]))
    for a in ax[:3]:
        a.set_ylim(ylim)
    for name in ["fix", "indep", "mean", "mov"]:
        lab = STYLE[name]["label"] + (" (vs. moving coord.)" if name == "mov" else "")
        ax[3].plot(x, np.nanstd(data[name], axis=0), lw=2,
                   **{**STYLE[name], "label": lab})
    ax[3].set(xlabel=f"{axis} [{unit}]", ylabel="std of deficit", title="fluctuation level")
    ax[3].legend(frameon=False, fontsize=8); _clean(ax[3])
    where = "hub-height row" if axis == "y" else "centre column"
    fig.suptitle(f"Spread of instantaneous profiles, {where}")
    fig.tight_layout()
    return fig


def plot_probe_histograms(dist, y, z, probes=(0.0, 0.5, 1.0), axis="y", unit="R"):
    """Histograms of the instantaneous deficit at fixed points: LES vs predictions."""
    import matplotlib.pyplot as plt
    data = dist["rows"] if axis == "y" else dist["cols"]
    x = y if axis == "y" else z
    fig, ax = plt.subplots(1, len(probes), figsize=(5 * len(probes), 4), squeeze=False)
    for a, p in zip(ax[0], probes):
        j = np.argmin(np.abs(x - p))
        samples = {k: data[k][:, j][np.isfinite(data[k][:, j])] for k in ["fix", "indep", "mean"]}
        lo = min(s.min() for s in samples.values()); hi = max(s.max() for s in samples.values())
        bins = np.linspace(lo, hi, 40)
        for k, s in samples.items():
            a.hist(s, bins=bins, density=True, histtype="step", lw=2,
                   color=STYLE[k]["color"], ls=STYLE[k]["ls"], label=STYLE[k]["label"])
        ks = stats.ks_2samp(samples["fix"], samples["indep"])
        a.set(xlabel="deficit", ylabel="PDF",
              title=f"{axis} = {x[j]:.2f}{unit}   KS(LES, indep.) = {ks.statistic:.3f}")
        _clean(a)
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Pointwise distribution of the deficit (fixed frame)")
    fig.tight_layout()
    return fig


def plot_all(dist, y, z, probes=(0.0, 0.5, 1.0), unit="R"):
    return [plot_meandering(dist, unit), plot_anatomy(dist, y, unit),
            plot_spread(dist, y, z, "y", unit), plot_spread(dist, y, z, "z", unit),
            plot_probe_histograms(dist, y, z, probes, "y", unit)]


# ----------------------------------------------------------------------------
# Synthetic demo: passive tracer with moving-frame turbulence
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    from convolution_test import run_convolution_test

    rng = np.random.default_rng(1)
    y = np.linspace(-4, 4, 161); z = np.linspace(-2, 2, 81)
    Z, Y = np.meshgrid(z, y, indexing="ij")
    nt = 1500

    def ar1(n, sig, a=0.98):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = a * x[i - 1] + np.sqrt(1 - a**2) * sig * rng.standard_normal()
        return x
    Yc, Zc = ar1(nt, 0.4), ar1(nt, 0.2)

    # passive tracer + amplitude turbulence that is independent of position
    D = np.stack([0.4 * (1 + 0.15 * rng.standard_normal())
                  * np.exp(-((Y - a) ** 2 + (Z - b) ** 2) / (2 * 0.6 ** 2))
                  for a, b in zip(Yc, Zc)])

    res = run_convolution_test(D, y, z, Yc, Zc, box=(-3, 3, -1.5, 1.5))
    dist = run_distributions(D, y, z, Yc, Zc, res)
    for n, f in enumerate(plot_all(dist, y, z)):
        f.savefig(f"demo_dist_{n}.png", dpi=110)
    print("eps =", round(res["eps"], 4))