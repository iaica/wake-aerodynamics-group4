"""Side-by-side comparison of the LES, DWM and reconstructed wake planes.

Post-processing only: reads the y-z planes written by the other scripts and runs no model.
- LES           <les-dir>/Flowpos_<xx>D.nc
- DWM           <dwm-dir>/dwm_Flowpos_<xx>D.nc, from scripts/dwm/dwm_meandering_centre.py
- Reconstructed <rec-dir>/rec_Flowpos_<xx>D.nc, from scripts/dwm/les_reconstruction.py
- Free stream   --free (default <les-dir>/Flowpos_n2D.nc)
The LES and free-stream planes are required. A distance without a DWM or reconstructed
plane is plotted with the sources it has.

Common basis
------------
- Time window: the LES times available in every source (DWM: nearest sample within dt/2),
  optionally limited by --t-start / --t-end. All statistics and frames use these times.
- Grid: the LES wake grid cut to the free-stream extent (sigma_fix_fit.load_aligned),
  which is the grid of the DWM and reconstructed planes.
- Free-stream reference, the same for all sources: U_free(t - tau) over the window, with
  tau the travel time from the free-stream plane to the wake plane. tau is the
  `time_shift_s` stored in the reconstructed file if there is one, else
  (x_plane - x_free) / U0 rounded to the time step; --time-shift overrides both.
- Wake centre: sigma_meandering.wake_centre on the u of each source, with U0(z) the time-
  and y-average of the free-stream reference. It is detected again on the reconstructed
  flow. That flow is built on the LES wake centres, so its agreement with the LES is a
  consistency check, not a prediction.

Output (in --out-dir), per distance
-----------------------------------
- mean_deficit_profiles_<xx>D.png  : mean(U_free) - mean(U) through the hub (z = 0 and
  y = 0) with Gaussian fits
- sigma_U_profiles_<xx>D.png       : standard deviation in time of U along the same lines,
  with the free-stream reference
- U_mean_<xx>D.png, U_std_<xx>D.png : time mean and standard deviation of U in the y-z
  plane (fixed frame), one panel per source
- wake_centre_histogram_<xx>D.png  : wake-centre distributions with Gaussian fits
- u_yz_<xx>D.gif                   : u in the y-z plane, one panel per source, with the
  wake centre (red x). --no-gif skips it, --no-centre hides the marker.

Usage:
    python scripts/dwm/compare_les_dwm_rec.py --les-dir /work3/emlh/IgnacioJoey/flowdata \
        --dwm-dir plots/dwm_meandering_centre --rec-dir plots/les_reconstruction --x-d 5 10

Run `python scripts/dwm/compare_les_dwm_rec.py --help` for all options.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import xarray as xr
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import curve_fit

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.les_data_analysis.sigma_fix_fit import FIT_YLIM, U_LIM, gaussian, load_aligned  # noqa: E402
from scripts.les_data_analysis.sigma_moving_fit import wake_centres  # noqa: E402

# Same colours as scripts/hawc2/analyse_hawc2_loads.py
COLORS = {"LES": "#2a78d6", "DWM": "#eb6834", "Reconstructed": "#2ca02c"}
COLOR_FREE = "#8c8c8c"
SIGMA_LIM = (0.0, 2.0)  # colormap of sigma_U [m/s], fixed so the distances are comparable


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--les-dir", type=Path, default=Path("/work3/emlh/IgnacioJoey/flowdata"),
                   help="folder with the LES wake planes Flowpos_<xx>D.nc")
    p.add_argument("--free", type=Path, default=None,
                   help="free-stream plane (default: <les-dir>/Flowpos_n2D.nc)")
    p.add_argument("--dwm-dir", type=Path, default=REPO / "plots" / "dwm_meandering_centre",
                   help="folder with the DWM planes dwm_Flowpos_<xx>D.nc")
    p.add_argument("--rec-dir", type=Path, default=REPO / "plots" / "les_reconstruction",
                   help="folder with the reconstructed planes rec_Flowpos_<xx>D.nc")
    p.add_argument("--x-d", type=int, nargs="+", default=[5, 10], help="downstream distances [D]")
    p.add_argument("--t-start", type=float, default=None, help="earliest LES time [s]")
    p.add_argument("--t-end", type=float, default=None, help="latest LES time [s]")
    p.add_argument("--time-shift", type=float, default=None,
                   help="free-stream time shift tau [s] (default: see the module docstring)")
    p.add_argument("--out-dir", type=Path, default=REPO / "plots" / "les_dwm_rec_comparison",
                   help="output folder")
    p.add_argument("--dpi", type=int, default=150, help="figure resolution")
    a = p.add_argument_group("animation")
    a.add_argument("--no-gif", action="store_true", help="do not write the GIFs")
    a.add_argument("--no-centre", action="store_true", help="do not mark the wake centre")
    a.add_argument("--anim-duration", type=float, default=600,
                   help="animation length [s] from the start of the common window")
    a.add_argument("--anim-stride", type=int, default=1, help="use every n-th time step")
    a.add_argument("--anim-fps", type=int, default=10, help="GIF frame rate")
    a.add_argument("--anim-dpi", type=int, default=80, help="GIF resolution")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- input
def shared_times(t, t_other, tol):
    """The times t that have a sample of t_other (sorted) within tol."""
    idx = np.clip(np.searchsorted(t_other, t), 1, len(t_other) - 1)
    nearest = np.minimum(np.abs(t_other[idx - 1] - t), np.abs(t_other[idx] - t))
    return t[nearest <= tol]


def load_planes(args, xd):
    """U of every source at one distance, on the same times and grid.

    Returns U ({source: (t, z, y) DataArray}), the free-stream reference U_free (same
    coordinates), and a dict with R, x_D and tau. None if there is nothing to compare.
    """
    tag = f"{xd:02d}D"
    path = args.les_dir / f"Flowpos_{tag}.nc"
    if not path.exists():
        print(f"{tag}: no LES plane {path}; distance skipped")
        return None
    ds_les = xr.open_dataset(path)
    ds_free = xr.open_dataset(args.free or args.les_dir / "Flowpos_n2D.nc")
    others = {}
    for name, p in [("DWM", args.dwm_dir / f"dwm_Flowpos_{tag}.nc"),
                    ("Reconstructed", args.rec_dir / f"rec_Flowpos_{tag}.nc")]:
        if p.exists():
            others[name] = xr.open_dataset(p)
        else:
            print(f"{tag}: no {name} plane {p}; plotted without it")

    t = ds_les.t.values
    dt = float(np.diff(t).mean())
    U0 = float(ds_les.U0.item())
    for name, ds in others.items():
        if not np.isclose(ds.U0.item(), U0):
            raise ValueError(f"{tag}: U0 of {name} ({ds.U0.item()} m/s) differs from the LES ({U0} m/s)")

    if args.time_shift is not None:
        tau = args.time_shift
    elif "Reconstructed" in others:
        tau = float(others["Reconstructed"].attrs["time_shift_s"])
    else:
        tau = round((float(ds_les.x.item()) - float(ds_free.x.item())) / U0 / dt) * dt

    # Common window. LES, free stream and reconstruction share the LES time steps (up to
    # round-off, or half a step if tau is not a multiple of dt); DWM has a sub-step offset.
    half_step = dt / 2 + 1e-6
    t = shared_times(t, ds_free.t.values + tau, half_step)
    for ds in others.values():
        if ds.sizes["t"] < 2:
            t = t[:0]
            break
        t = shared_times(t, ds.t.values, half_step)
    if args.t_start is not None:
        t = t[t >= args.t_start - 1e-9]
    if args.t_end is not None:
        t = t[t <= args.t_end + 1e-9]
    if len(t) < 2:
        raise SystemExit(f"{tag}: the sources have no common time window (free stream shifted by {tau:g} s)")

    sel_free = ds_free[["U"]].sel(t=t - tau, method="nearest").assign_coords(t=t)
    ds_w, ds_f = load_aligned(ds_les[["U"]].sel(t=t), sel_free.load())

    def frames(ds):
        return ds["U"].squeeze("x", drop=True).transpose("t", "z", "y").load()

    U = {"LES": frames(ds_w)}
    U_free = frames(ds_f)
    for name, ds in others.items():
        for c in "yz":
            a, b = ds[c].values, U["LES"][c].values
            if a.size != b.size or not np.allclose(a, b, atol=1e-3):
                raise ValueError(f"{tag}: the {c} grid of {name} differs from the LES grid cut to the free stream")
        u = frames(ds[["U"]].sel(t=t, method="nearest"))
        U[name] = u.assign_coords({c: U["LES"][c] for c in "tzy"})

    print(f"{tag}: {', '.join(U)}; LES t = {t[0]:g}-{t[-1]:g} s ({len(t)} frames), "
          f"free stream shifted by {tau:g} s")
    return U, U_free, dict(R=float(ds_les.R.item()), x_D=xd, tau=tau)


# --------------------------------------------------------------------------- profiles
def fit_profile(profile, dim, R):
    """Gaussian fit of a deficit profile: (A, mu, sigma, R2), NaN if the fit fails."""
    s, d = profile[dim].values, profile.values
    try:
        popt, _ = curve_fit(gaussian, s, d, p0=[d.max(), 0, R])
    except (RuntimeError, ValueError):
        return (np.nan,) * 4
    r2 = 1 - np.sum((d - gaussian(s, *popt)) ** 2) / np.sum((d - d.mean()) ** 2)
    return (popt[0], popt[1], abs(popt[2]), r2)


def profile_axes(R):
    """Horizontal and vertical profile panels. Returns fig and [(ax, dim, other), ...]."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    panels = []
    for ax, dim, other, name in zip(axes, "yz", "zy", ["Horizontal", "Vertical"]):
        ax.axvspan(-R, R, color="grey", alpha=0.15, lw=0)
        ax.set_xlabel(f"{dim} [m]")
        ax.set_title(f"{name} profile ({other} = 0)", fontsize=10)
        ax.grid(alpha=0.3)
        panels.append((ax, dim, other))
    return fig, panels


def plot_deficit_profiles(deficits, info):
    """Mean deficit through the hub with Gaussian fits. Returns the figure and the fits."""
    R = info["R"]
    fig, panels = profile_axes(R)
    fits, (d_min, d_max) = {}, FIT_YLIM
    for ax, dim, other in panels:
        for name, field in deficits.items():
            profile = field.interp({other: 0})  # linear, to exactly the hub line
            A, mu, sigma, r2 = fits.setdefault(name, {})[dim] = fit_profile(profile, dim, R)
            s = profile[dim].values
            d_max = max(d_max, 1.05 * float(profile.max()), 1.05 * np.nan_to_num(A))
            d_min = min(d_min, 1.05 * float(profile.min()))
            label = f"{name}: no fit"
            if np.isfinite(A):
                label = (fr"{name}: $A$={A:.2f} m/s, $\mu$={mu:.1f} m, "
                         fr"$\sigma$={sigma:.1f} m ($R^2$={r2:.2f})")
                s_fine = np.linspace(s.min(), s.max(), 500)
                ax.plot(s_fine, gaussian(s_fine, A, mu, sigma), color=COLORS[name], lw=2, label=label)
                label = None
            ax.plot(s, profile.values, "o", ms=3, color=COLORS[name], alpha=0.6, label=label)
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
    # Fixed range of sigma_fix_fit.py, extended if a deficit exceeds it
    panels[0][0].set_ylim(d_min, d_max)
    panels[0][0].set_ylabel(r"$\overline{U}_{free} - \overline{U}$ [m/s]")
    fig.suptitle(f"Time-averaged wake deficit at {info['x_D']}D (grey: rotor)")
    fig.tight_layout()
    return fig, fits


def plot_sigma_profiles(sigmas, sigma_free, info):
    """Standard deviation in time of U through the hub, with the free-stream reference."""
    fig, panels = profile_axes(info["R"])
    for ax, dim, other in panels:
        p = sigma_free.interp({other: 0})
        ax.plot(p[dim], p.values, color=COLOR_FREE, lw=1.5, ls="--", label="Free stream")
        for name, field in sigmas.items():
            p = field.interp({other: 0})
            ax.plot(p[dim], p.values, "-o", ms=3, lw=1.5, color=COLORS[name], label=name)
    ax = panels[0][0]
    ax.set_ylim(bottom=0)
    ax.set_ylabel(r"$\sigma_U$ [m/s]")
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(fr"Standard deviation of U at {info['x_D']}D (grey: rotor)")
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


# --------------------------------------------------------------------------- planes
def plane_panels(names, y, z, R, clim, cmap, label):
    """One empty y-z panel per source with a shared colour bar. Returns fig, axes, meshes."""
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(1.5 + 4.8 * n, 4.2), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    axes = axes[0]
    meshes = []
    for ax, name in zip(axes, names):
        meshes.append(ax.pcolormesh(y, z, np.full((len(z), len(y)), np.nan), cmap=cmap,
                                    vmin=clim[0], vmax=clim[1], shading="nearest"))
        ax.add_patch(plt.Circle((0, 0), R, fill=False, color="white", ls="--", lw=1))
        ax.set_aspect("equal")
        ax.set_xlabel("y [m]")
        ax.set_title(name)
    axes[0].set_ylabel("z [m]")
    fig.colorbar(meshes[0], ax=axes, label=label, extend="max" if clim[0] == 0 else "both")
    return fig, axes, meshes


def plot_maps(fields, info, t, clim, cmap, label, title):
    """One figure with a y-z map per source."""
    first = next(iter(fields.values()))
    fig, _, meshes = plane_panels(list(fields), first.y.values, first.z.values, info["R"], clim, cmap, label)
    for mesh, field in zip(meshes, fields.values()):
        mesh.set_array(field.transpose("z", "y").values)
    fig.suptitle(f"{title} at {info['x_D']}D, t = {t[0]:.0f}–{t[-1]:.0f} s")
    return fig


def save_gif(U, centres, info, args, path):
    """GIF of u, one panel per source, at the same LES time. centres is None or {source: (t, 2) [R]}."""
    t = U["LES"].t.values
    frames = np.where(t <= t[0] + args.anim_duration + 1e-6)[0][::args.anim_stride]
    arrays = {name: u.values for name, u in U.items()}
    clim = np.percentile(np.concatenate([a[frames].ravel() for a in arrays.values()]), [1, 99])
    fig, axes, meshes = plane_panels(list(U), U["LES"].y.values, U["LES"].z.values, info["R"], clim,
                                     "viridis", "u [m/s]")
    title = fig.suptitle(" ")  # non-empty, so the layout keeps room for it
    markers = [] if centres is None else [
        ax.plot([], [], "x", color="red", ms=12, mew=2.5)[0] for ax in axes]

    def update(i):
        for mesh, a in zip(meshes, arrays.values()):
            mesh.set_array(a[i])
        for marker, name in zip(markers, arrays):
            yc, zc = centres[name][i] * info["R"]
            marker.set_data([yc], [zc])
        title.set_text(f"u, y-z plane at {info['x_D']}D, LES time t = {t[i]:.1f} s")
        return [*meshes, *markers, title]

    FuncAnimation(fig, update, frames=frames, blit=False).save(
        path, writer=PillowWriter(fps=args.anim_fps), dpi=args.anim_dpi)
    plt.close(fig)
    print(f"Saved {path} ({len(frames)} frames)")


# --------------------------------------------------------------------------- wake centre
def plot_histograms(centres, info):
    """Wake-centre distributions with Gaussian fits. Returns the figure and {source: [(mu, sigma)] * 2}."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    fits = {}
    for i, (ax, label) in enumerate(zip(axes, ["$Y_C/R$", "$Z_C/R$"])):
        series = {name: c[np.isfinite(c[:, i]), i] for name, c in centres.items()}
        bins = np.histogram_bin_edges(np.concatenate(list(series.values())), bins="auto")
        for name, s in series.items():
            mu, sigma = (s.mean(), s.std(ddof=1)) if len(s) > 1 else (np.nan, np.nan)
            fits.setdefault(name, []).append((mu, sigma))
            if not sigma > 0:
                continue
            ax.hist(s, bins=bins, density=True, histtype="stepfilled", color=COLORS[name], alpha=0.12)
            ax.hist(s, bins=bins, density=True, histtype="step", color=COLORS[name], lw=1, alpha=0.8)
            xx = np.linspace(s.min() - sigma, s.max() + sigma, 200)
            ax.plot(xx, stats.norm.pdf(xx, mu, sigma), color=COLORS[name], lw=2,
                    label=fr"{name}: $\mu$={mu:.3f}, $\sigma$={sigma:.3f}")
        ax.set_xlabel(label)
        # Legend below the axes so it does not cover the data
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    axes[0].set_ylabel("Probability density [-]")
    fig.suptitle(f"Wake-centre distribution at {info['x_D']}D")
    fig.tight_layout()
    return fig, fits


# --------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    plt.switch_backend("Agg")  # no display needed, only files are written
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for xd in args.x_d:
        loaded = load_planes(args, xd)
        if loaded is None:
            continue
        U, U_free, info = loaded
        tag, t, D = f"{xd:02d}D", U_free.t.values, 2 * info["R"]

        mean = {name: u.mean("t") for name, u in U.items()}
        sigma = {name: u.std("t") for name, u in U.items()}
        mean_free, sigma_free = U_free.mean("t"), U_free.std("t")
        centres = {name: wake_centres(u, U_free, info["R"]) for name, u in U.items()}

        figs = {}
        figs["mean_deficit_profiles"], fits = plot_deficit_profiles(
            {name: mean_free - m for name, m in mean.items()}, info)
        figs["sigma_U_profiles"] = plot_sigma_profiles(sigma, sigma_free, info)
        figs["U_mean"] = plot_maps(mean, info, t, U_LIM, "viridis", r"$\overline{U}$ [m/s]", "Time-averaged U")
        figs["U_std"] = plot_maps(sigma, info, t, SIGMA_LIM, "viridis", r"$\sigma_U$ [m/s]",
                                  "Standard deviation of U")
        figs["wake_centre_histogram"], centre_fits = plot_histograms(centres, info)

        for name in U:
            (mu_y, sd_y), (mu_z, sd_z) = centre_fits[name]
            n_ok = int(np.isfinite(centres[name]).all(axis=1).sum())
            print(f"{tag} {name} wake centre: Yc/R mu={mu_y:.3f} sigma={sd_y:.3f} | "
                  f"Zc/R mu={mu_z:.3f} sigma={sd_z:.3f} ({n_ok} of {len(t)} frames)")
            print(f"{tag} {name} mean deficit fit: " + " | ".join(
                f"{dim}: A={A:.3f} m/s mu={mu:.2f} m sigma={sd:.2f} m = {sd / D:.3f}D R2={r2:.3f}"
                for dim, (A, mu, sd, r2) in fits[name].items()))

        for name, fig in figs.items():
            path = args.out_dir / f"{name}_{tag}.png"
            fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {path}")
        if not args.no_gif:
            save_gif(U, None if args.no_centre else centres, info, args, args.out_dir / f"u_yz_{tag}.gif")


if __name__ == "__main__":
    main()
