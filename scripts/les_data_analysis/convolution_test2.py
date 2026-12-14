import numpy as np
import xarray as xr
import sys
import warnings
from pathlib import Path
from matplotlib import pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent     # .../wake-aerodynamics-group4/scripts/les_data_analysis
ROOT = HERE.parents[1]                     # .../wake-aerodynamics-group4

sys.path.insert(0, str(ROOT))              # so that "scripts.les_data_analysis..." can be found
from scripts.les_data_analysis.sigma_meandering import wake_centre

def load_data(full_set=False, dist="10"):
    """Load the LES data and return the wake plane and upstream plane as xarray datasets.

    full_set=True  -> full record on the DTU cluster (/work3), only works there
    full_set=False -> short test files in <repo>/data/test_les_data
    dist           -> downstream distance without the 'D', e.g. "05" or "10"
    """
    if full_set:
        DATA = Path("/work3/emlh/IgnacioJoey/flowdata")
    else:
        DATA = ROOT / "data" / "test_les_data"
    if not DATA.exists():
        raise FileNotFoundError(f"Data folder not found: {DATA}")
    ds_les = xr.open_dataset(DATA / f"Flowpos_{dist}D.nc")
    ds_up  = xr.open_dataset(DATA / "Flowpos_n2D.nc")
    return ds_les, ds_up

def define_inflow_profile(ds_up, U_da):
    """Define the inflow profile U0(z) from the upstream plane."""
    U_up = ds_up["U"].squeeze("x", drop=True)
    U0_z = U_up.mean(dim=("t", "y"))
    U0_z = U0_z.interp(z=U_da.z)
    U0_prof = U0_z.values[:, None]
    return U0_z, U0_prof

def wake_deficit_fixed_frame(U_da, U0_prof, Yc):
    """Compute the wake deficit in the fixed frame."""
    # Find the wake velocity at hub height (z=0)
    iz_hub = np.argmin(np.abs(U_da.z.values - 0.0))
    U_hub = U_da.values[:, iz_hub, :]           # (nt, ny)
    # Get the inflow velocity at hub height
    U0_hub = U0_prof[iz_hub, 0]                 # (single value)
    # Compute the deficit 
    dU = U0_hub - U_hub                         # (nt, ny)
    ok = np.isfinite(Yc)
    dU = dU[ok]
    Yc = Yc[ok]
    return dU, Yc

def wake_deficit_moving_frame(dU, Yc, y_R):
    """Compute the wake deficit in the moving frame."""
    N = len(Yc)
    dU_mov_all = np.empty_like(dU)              # (N, ny), one re-centred profile per frame
    for i in range(N):
        dU_mov_all[i] = np.interp(y_R + Yc[i], y_R, dU[i],
                                  left=np.nan, right=np.nan)
    with warnings.catch_warnings():             # edge columns that are NaN in every frame
        warnings.simplefilter("ignore", category=RuntimeWarning)
        dU_mov = np.nanmean(dU_mov_all, axis=0) # average over frames -> (ny,)
    return dU_mov, dU_mov_all

def probability_distribution_of_wake_centres(Yc, y_R):
    """Compute the probability distribution of the wake centre."""
    dy = y_R[1] - y_R[0]                                            # spacing of the y_R grid
    n = int(np.ceil(np.max(np.abs(Yc)) / dy)) + 1                   # how many bins needed on each side
    eta = np.arange(-n, n + 1) * dy                                 # bin centres
    edges = np.append(eta - dy / 2, eta[-1] + dy / 2)               # bin edges
    counts, _ = np.histogram(Yc, bins=edges)                        # count the number of occurrences in each bin
    p_eta = counts / (counts.sum() * dy)                            # normalise to get probability
    return eta, p_eta, dy

def Convolution_with_histogram(dU_mov, p_eta, dy):
    """Convolve the moving-frame deficit with the histogram of wake centres."""
    dU_mov_filled = np.nan_to_num(dU_mov, nan=0.0)   # convolve can't handle NaN
    weights = p_eta * dy                             # = fraction of frames per bin, sums to 1
    dU_pred = np.convolve(dU_mov_filled, weights, mode="same")   # (ny,)
    return dU_pred


# Fixed colour + line style per curve, used in every panel
C_FIX, C_MOV, C_PRED, C_SHIFT = "#2b2b2b", "#2a78d6", "#eb6834", "#8a8a8a"
 
 
def convolution_metrics(y_R, dU_fix_avg, dU_mov, dU_pred, Yc,
                        dU_mov_all=None, region=(-2.5, 2.5)):
    """Numbers that summarise the convolution test.
 
    eps        = RMS(pred - fix) / RMS(mov - fix)    vs. ignoring meandering altogether
    eps_shift  = RMS(pred - fix) / RMS(shift - fix)  vs. knowing only the MEAN wake position
    eps_floor  = same as eps, for each frame shifted back by its own centre
                 (pure interpolation error; only computed if dU_mov_all is given)
    All RMS values are taken inside `region` (in R) to keep the domain edges out.
    """
    dU_mov_filled = np.nan_to_num(dU_mov, nan=0.0)
    # Baseline: moving-frame wake moved by the mean centre only, no spreading
    dU_shift = np.interp(y_R - Yc.mean(), y_R, dU_mov_filled)
 
    mask = ((y_R > region[0]) & (y_R < region[1])
            & np.isfinite(dU_mov) & np.isfinite(dU_fix_avg))
 
    def rms(a):
        return np.sqrt(np.mean(a[mask] ** 2))
 
    m = dict(
        dU_shift=dU_shift, mask=mask,
        rms_meander=rms(dU_mov - dU_fix_avg),     # how much meandering changes the wake
        rms_error=rms(dU_pred - dU_fix_avg),      # how far off the prediction is
        eps=rms(dU_pred - dU_fix_avg) / rms(dU_mov - dU_fix_avg),
        eps_shift=rms(dU_pred - dU_fix_avg) / rms(dU_shift - dU_fix_avg),
        peak_fix=np.nanmax(dU_fix_avg), peak_mov=np.nanmax(dU_mov), peak_pred=np.nanmax(dU_pred),
        eps_floor=np.nan,
    )
    if dU_mov_all is not None:
        dU_back = np.mean([np.interp(y_R - yc, y_R, np.nan_to_num(row))
                           for row, yc in zip(dU_mov_all, Yc)], axis=0)
        m["eps_floor"] = rms(dU_back - dU_fix_avg) / m["rms_meander"]
    return m
 
 
def plot_convolution_results(y_R, dU_fix_avg, dU_mov, dU_pred, eta, p_eta, Yc,
                             dU_mov_all=None, dist="", region=(-2.5, 2.5),
                             save_as=None):
    """Four-panel overview of the convolution test.
 
    (a) p(eta): histogram of wake centres + Gaussian with the same mean and std
    (b) fixed / moving / predicted wake (+ mean-shift-only baseline) and the numbers
    (c) where the prediction differs from the LES fixed frame
    (d) spread of the re-centred frames around the moving-frame mean (uniqueness)
        -- only if dU_mov_all is given
    """
    m = convolution_metrics(y_R, dU_fix_avg, dU_mov, dU_pred, Yc, dU_mov_all, region)
    dy = eta[1] - eta[0]
 
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    (a, b), (c, d) = ax
 
    # ---------------- (a) wake-centre distribution ----------------
    mu, sd = Yc.mean(), Yc.std()
    a.bar(eta, p_eta, width=dy, color="#b7d3f6", edgecolor="white", lw=0.5,
          label="histogram of $Y_C$")
    x = np.linspace(eta.min(), eta.max(), 300)
    a.plot(x, stats.norm.pdf(x, mu, sd), color=C_FIX, lw=1.8, label="Gaussian, same μ and σ")
    a.axvline(mu, color=C_FIX, lw=1, ls=":")
    a.set(xlabel=r"$\eta$ / R", ylabel=r"$p(\eta)$  [1/R]",
          title="(a) Wake-centre distribution  $p(\\eta)$")
    a.text(0.02, 0.97,
           f"N = {len(Yc)}\nμ = {mu:.3f} R\nσ = {sd:.3f} R\n"
           f"skewness = {stats.skew(Yc):.2f}\nexcess kurtosis = {stats.kurtosis(Yc):.2f}",
           transform=a.transAxes, va="top", fontsize=9,
           bbox=dict(boxstyle="round", fc="white", ec="0.8"))
    a.legend(frameon=False, loc="upper right", fontsize=9)
 
    # ---------------- (b) the three wakes ----------------
    b.axvspan(*region, color="0.95", zorder=0, label="comparison region")
    b.plot(y_R, dU_mov, color=C_MOV, lw=2, label="moving frame (LES)")
    b.plot(y_R, dU_fix_avg, color=C_FIX, lw=2, label="fixed frame (LES)")
    b.plot(y_R, dU_pred, color=C_PRED, lw=2, ls="--", label=r"prediction  $\Delta U_{mov} * p(\eta)$")
    b.plot(y_R, m["dU_shift"], color=C_SHIFT, lw=1.5, ls=":", label="moving, shifted by μ only")
    b.axhline(0, color="0.6", lw=0.8)
    b.set(xlabel="y / R", ylabel="ΔU  [m/s]", title="(b) Fixed, moving and predicted wake")
    floor = "" if np.isnan(m["eps_floor"]) else f"\nnoise floor = {m['eps_floor']:.3f}"
    b.text(0.02, 0.97,
           f"ε (vs. no meandering) = {m['eps']:.3f}\n"
           f"ε_shift (vs. mean shift) = {m['eps_shift']:.3f}{floor}\n"
           f"peak  fix / pred / mov = {m['peak_fix']:.2f} / {m['peak_pred']:.2f} / "
           f"{m['peak_mov']:.2f} m/s",
           transform=b.transAxes, va="top", fontsize=9,
           bbox=dict(boxstyle="round", fc="white", ec="0.8"))
    b.legend(frameon=False, loc="upper right", fontsize=8)
 
    # ---------------- (c) differences with the LES fixed frame ----------------
    c.axvspan(*region, color="0.95", zorder=0)
    c.plot(y_R, dU_mov - dU_fix_avg, color=C_MOV, lw=1.5, label="moving − fixed  (effect of meandering)")
    c.plot(y_R, m["dU_shift"] - dU_fix_avg, color=C_SHIFT, lw=1.5, ls=":", label="mean shift only − fixed")
    c.plot(y_R, dU_pred - dU_fix_avg, color=C_PRED, lw=2, ls="--", label="prediction − fixed  (error)")
    c.axhline(0, color="0.6", lw=0.8)
    c.set(xlabel="y / R", ylabel="difference  [m/s]", title="(c) Difference with the LES fixed frame")
    c.legend(frameon=False, fontsize=8)
 
    # ---------------- (d) spread of the re-centred frames ----------------
    if dU_mov_all is not None:
        with warnings.catch_warnings():         # all-NaN edge columns are expected
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sd_mov = np.nanstd(dU_mov_all, axis=0)
            p5, p95 = np.nanpercentile(dU_mov_all, [5, 95], axis=0)
        d.fill_between(y_R, p5, p95, color=C_MOV, alpha=0.15, lw=0, label="5–95 % of frames")
        d.fill_between(y_R, dU_mov - sd_mov, dU_mov + sd_mov, color=C_MOV, alpha=0.30, lw=0,
                       label="mean ± 1 std")
        d.plot(y_R, dU_mov, color=C_MOV, lw=2, label="moving-frame mean")
        d.axhline(0, color="0.6", lw=0.8)
        d.set(xlabel="y' / R  (moving frame)", ylabel="ΔU  [m/s]",
              title="(d) Spread of re-centred frames (uniqueness)")
        d.text(0.02, 0.97, f"max std = {np.nanmax(sd_mov):.2f} m/s\n"
                           f"= {np.nanmax(sd_mov) / m['peak_mov']:.0%} of peak deficit",
               transform=d.transAxes, va="top", fontsize=9,
               bbox=dict(boxstyle="round", fc="white", ec="0.8"))
        d.legend(frameon=False, loc="upper right", fontsize=8)
    else:
        d.axis("off")
        d.text(0.5, 0.5, "pass dU_mov_all to show the\nspread of the re-centred frames",
               ha="center", va="center", color="0.5")
 
    for axis in ax.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Convolution test{f' at {dist}D' if dist else ''}  (hub height)", fontsize=13)
    fig.tight_layout()
    if save_as is not None:
        fig.savefig(save_as, dpi=150, bbox_inches="tight")
    return fig, m


if __name__ == "__main__":

    # -------------- SETTINGS ------------------------------------------------------------------
    full_set = True        # True: full record on the cluster (/work3); False: local test files
    dist = "10"             # downstream distance, e.g. "05" or "10"
    show = True             # show the figure on screen (set False on the cluster)

    # -------------- LOAD DATA -----------------------------------------------------------------
    ds_les, ds_up = load_data(full_set=full_set, dist=dist)

    # -------------- WAKE PLANE -----------------------------------------------------------------
    if full_set:
        t_start, t_end = 1000, 4600            # seconds
    else:
        t_start, t_end = 1000, 1060            # seconds

    U_da = (ds_les["U"]
        .squeeze("x", drop=True)
        .sel(t=slice(t_start, t_end))
        .transpose("t", "z", "y"))      # xarray, shape (nt, nz, ny)

    y = U_da["y"].values                   # (ny,)
    z = U_da["z"].values                   # (nz,)
    t = U_da["t"].values                   # (nt,)

    R = ds_les["R"].item()  # [m] rotor radius

    y_R = y / R      # lateral coordinate in R, relative to the hub
    z_R = z / R      # vertical coordinate in R, relative to the hub

    # -------------- WAKE CENTRES -----------------------------------------------------------------
    U0_z, U0_prof = define_inflow_profile(ds_up, U_da)          # Vertical wind profile of inflow

    # Create meshgrid for y and z coordinates
    yg, zg = np.meshgrid(y, U0_z.z)
    centres = np.array([wake_centre(yg, zg, U_da.isel(t=i).values, U0_prof, R=R, half_width_y=3.0)
                        for i in range(U_da.sizes["t"])])
    Yc, Zc = centres[:, 0], centres[:, 1]

    # -------------- WAKE DEFICIT - FIXED FRAME ---------------------------------------------------
    # Wake deficit at hub height; frames without a valid centre are removed
    dU_fix, Yc_fix = wake_deficit_fixed_frame(U_da, U0_prof, Yc)
    print(f"{len(Yc_fix)} of {len(Yc)} frames have a valid wake centre")

    # Time-averaged deficit
    dU_fix_avg = dU_fix.mean(axis=0)        # average over time -> shape (ny,)

    # -------------- WAKE DEFICIT - MOVING FRAME --------------------------------------------------
    # From here on use Yc_fix: the centres that belong to the rows of dU_fix
    dU_mov, dU_mov_all = wake_deficit_moving_frame(dU_fix, Yc_fix, y_R)

    # -------------- PROBABILITY DISTRIBUTION OF WAKE CENTRES -------------------------------------
    eta, p_eta, dy = probability_distribution_of_wake_centres(Yc_fix, y_R)

    # ------------- CONVOLUTION -------------------------------------------------------------------
    dU_pred = Convolution_with_histogram(dU_mov, p_eta, dy)

    # ------------- PLOT + NUMBERS ----------------------------------------------------------------
    out_dir = ROOT / "plots" / "convolution_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "full" if full_set else "test"
    fig, metrics = plot_convolution_results(
        y_R, dU_fix_avg, dU_mov, dU_pred, eta, p_eta, Yc_fix,
        dU_mov_all=dU_mov_all, dist=dist,
        save_as=out_dir / f"convolution_test_{dist}D_{tag}.png")

    print(f"\n--- Convolution test at {dist}D ({tag} data, t = {t_start}-{t_end} s) ---")
    print(f"wake centre       mean = {Yc_fix.mean():.3f} R,  std = {Yc_fix.std():.3f} R")
    print(f"RMS(mov - fix)    = {metrics['rms_meander']:.3f} m/s   (effect of meandering)")
    print(f"RMS(pred - fix)   = {metrics['rms_error']:.3f} m/s   (prediction error)")
    print(f"eps               = {metrics['eps']:.3f}")
    print(f"eps_shift         = {metrics['eps_shift']:.3f}")
    print(f"noise floor       = {metrics['eps_floor']:.3f}")
    print(f"peak fix/pred/mov = {metrics['peak_fix']:.2f} / {metrics['peak_pred']:.2f} / "
          f"{metrics['peak_mov']:.2f} m/s")
    print(f"figure saved to {out_dir / f'convolution_test_{dist}D_{tag}.png'}")

    plt.show()