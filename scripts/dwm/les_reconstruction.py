"""DWM-style reconstruction of the LES wake planes, written in the LES/DWM plane layout.

For every downstream distance x_D the LES wake plane (<les-dir>/Flowpos_<xx>D.nc) is
rebuilt from the free-stream plane (--free, default <les-dir>/Flowpos_n2D.nc) as

    U_rec(t, y, z) = U_bg(t, y, z) - deficit(y - yc(t), z - zc(t))
                     + sigma_add_u(y - yc(t), z - zc(t)) * u_Mann(t, y, z)
    V_rec = V_bg,  W_rec = W_bg

- Background (U_bg, V_bg, W_bg): the free-stream plane shifted by the plane-to-plane
  travel time, U_bg(t) = U_free(t - tau) with tau = (x_plane - x_free) / U0 rounded to a
  whole number of time steps (nearest frame). This matches the DWM time alignment in
  dwm_meandering_centre.py, where the ambient flow at x at LES time t is the inflow plane
  at t - (x - x_free) / U0. --time-shift overrides tau.
- Wake centre (yc, zc): from the LES wake plane at t (sigma_meandering.wake_centre via
  sigma_moving_fit.wake_centres). Frames where it is not found are filled by linear
  interpolation in time (flag `centre_filled`).
- Deficit and sigma_add_u: moving-frame statistics over the output window,
  deficit = mean(U_bg) - mean(U_wake), sigma_add_u = sqrt(sigma_wake^2 - sigma_bg^2),
  both tapered to zero between 2R and 3R from the wake centre.
- u_Mann: isotropic (Gamma = 0) Mann box, L = D/16 (the Dynamiks default), unit variance,
  on the LES y-z grid; Taylor with the moving-frame mean speed inside r < R (U_c), one box
  cell per time step. One box over the whole record (no periodic repetition), same seed
  at every distance.

The grid is the LES wake grid cut to the free-stream extent (sigma_fix_fit.load_aligned),
the same grid as the DWM planes.

Output (in --out-dir)
---------------------
- rec_Flowpos_<xx>D.nc : U, V, W (t, z, y, x) in LES time with U0, TI0, R, Prated, zHub as
  length-1 coordinates (as the LES files), plus yc, zc, centre_filled (t) and the
  moving-frame deficit and sigma_add_u (z_rel, y_rel). Read by scripts/hawc2/make_hawc2_boxes.py.
- rec_U_yz_<xx>D_animation.gif with --gif

Usage:
    python scripts/dwm/les_reconstruction.py --les-dir /work3/emlh/IgnacioJoey/flowdata
    python scripts/dwm/les_reconstruction.py --x-d 5 --time-shift 10 --gif   # 60 s test files

Run `python scripts/dwm/les_reconstruction.py --help` for all options.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hipersim import MannTurbulenceField  # noqa: E402

from scripts.les_data_analysis.sigma_fix_fit import load_aligned  # noqa: E402
from scripts.les_data_analysis.sigma_moving_fit import (  # noqa: E402
    common_grid, moving_frame_mean, moving_frame_std, wake_centres)
from scripts.les_data_analysis.wake_added_turbulence import added_sigma  # noqa: E402

HERE = Path(__file__).resolve().parent     # .../wake-aerodynamics-group4/scripts/dwm
ROOT = HERE.parents[1]                     # .../wake-aerodynamics-group4
TEST_DATA = ROOT / "data" / "test_les_data"

TAPER = (2.0, 3.0)        # taper radii [R]: weight 1 inside r1, cosine to 0 at r2
L_OVER_D = 1 / 16         # Mann length scale [D], the Dynamiks default


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--les-dir", type=Path, default=TEST_DATA,
                   help="folder with the LES wake planes Flowpos_<xx>D.nc")
    p.add_argument("--free", type=Path, default=None,
                   help="free-stream plane (default: <les-dir>/Flowpos_n2D.nc)")
    p.add_argument("--x-d", type=int, nargs="+", default=None,
                   help="distances [D] (default: every Flowpos_<xx>D.nc in --les-dir)")
    p.add_argument("--t-start", type=float, default=None, help="earliest LES time of the output [s]")
    p.add_argument("--t-end", type=float, default=None, help="latest LES time of the output [s]")
    p.add_argument("--time-shift", type=float, default=None,
                   help="background time shift tau [s], U_bg(t) = U_free(t - tau) "
                        "(default: (x_plane - x_free) / U0, rounded to the time step)")
    p.add_argument("--seed", type=int, default=1, help="Mann box seed (same at every distance)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "plots" / "les_reconstruction",
                   help="output folder")
    p.add_argument("--gif", action="store_true", help="also write an animation of U_rec")
    p.add_argument("--fps", type=int, default=10, help="GIF frame rate")
    p.add_argument("--show", action="store_true", help="show the animation interactively")
    return p.parse_args(argv)


def find_distances(les_dir):
    """Distances [D] with an LES wake plane Flowpos_<xx>D.nc (n2D is not matched)."""
    return sorted(int(m.group(1)) for f in les_dir.glob("Flowpos_*D.nc")
                  if (m := re.fullmatch(r"Flowpos_(\d+)D\.nc", f.name)))


# --------------------------------------------------------------------------- input
def load_shifted(wake_path, free_path, t_start, t_end, time_shift):
    """Wake U, V, W at LES time t and the background at t - tau, on the aligned grid.

    Returns wake, bg (dicts of (t, z, y) DataArrays with the same t), tau and the
    wake dataset (for the metadata).
    """
    ds_wake, ds_free = xr.open_dataset(wake_path), xr.open_dataset(free_path)
    t = ds_wake.t.values
    dt = float(np.diff(t).mean())
    U0 = float(ds_wake.U0.item())
    if time_shift is None:
        tau = (float(ds_wake.x.item()) - float(ds_free.x.item())) / U0
        tau = round(tau / dt) * dt  # nearest frame
    else:
        tau = float(time_shift)

    if t_start is not None:
        t = t[t >= t_start - 1e-9]
    if t_end is not None:
        t = t[t <= t_end + 1e-9]
    # keep the times whose shifted background frame exists
    t = t[np.isin(np.round((t - tau) / dt), np.round(ds_free.t.values / dt))]
    if len(t) < 2:
        raise SystemExit(f"{wake_path.name}: no LES time with a free-stream frame {tau:g} s earlier "
                         f"(free stream {ds_free.t.values[0]:g}-{ds_free.t.values[-1]:g} s)")

    t_free = ds_free.t.values[np.searchsorted(np.round(ds_free.t.values / dt), np.round((t - tau) / dt))]
    sel_wake = ds_wake.sel(t=t)
    sel_free = ds_free.sel(t=t_free).assign_coords(t=t)  # relabel to the wake time
    ds_w, ds_f = load_aligned(sel_wake, sel_free, parse=False)

    def frames(ds, var):
        return ds[var].squeeze("x", drop=True).transpose("t", "z", "y").load()

    wake = {v: frames(ds_w, v) for v in "UVW"}
    bg = {v: frames(ds_f, v) for v in "UVW"}
    return wake, bg, tau, ds_wake


def filled_centres(U, U_bg, R):
    """Wake centres [m] per frame; frames without a centre are filled linearly in time."""
    c = wake_centres(U, U_bg, R) * R
    ok = np.all(np.isfinite(c), axis=1)
    if not ok.any():
        raise SystemExit("No wake centre found in any frame")
    t = U.t.values
    yc = np.interp(t, t[ok], c[ok, 0])
    zc = np.interp(t, t[ok], c[ok, 1])
    return yc, zc, ~ok


# --------------------------------------------------------------------------- reconstruction
def taper(field, r1, r2):
    """Weight 1 for r < r1, cosine down to 0 between r1 and r2, 0 beyond r2; NaN -> 0."""
    r = np.sqrt(field.y**2 + field.z**2)
    w = xr.where(r < r1, 1.0,
                 xr.where(r > r2, 0.0, 0.5 * (1 + np.cos(np.pi * (r - r1) / (r2 - r1)))))
    return (field * w).fillna(0.0)


def place_on_centre(field, like, yc, zc):
    """Evaluate a moving-frame field (z', y') at (y - yc(t), z - zc(t)) on the grid of `like` (t, z, y).

    Offsets outside the moving-frame domain are clipped to its edge, where the tapered
    fields are zero.
    """
    t = like.t
    yc = xr.DataArray(yc, dims="t", coords={"t": t})
    zc = xr.DataArray(zc, dims="t", coords={"t": t})
    f = field.rename({"y": "yp", "z": "zp"})
    yp = (like.y - yc).clip(float(f.yp.min()), float(f.yp.max()))
    zp = (like.z - zc).clip(float(f.zp.min()), float(f.zp.max()))
    out = f.interp(yp=yp, zp=zp).drop_vars(["yp", "zp"], errors="ignore")
    return out.transpose("t", "z", "y")


def unit_mann_u(t, y, z, U_c, L, seed):
    """u of an isotropic Mann box (Gamma = 0) on the LES y-z grid, unit variance, dims (t, z, y).

    Taylor: one box cell in x per time step, dx = U_c * dt. nx is the next power of 2
    >= the number of frames, so the box covers the record without repeating.
    """
    dt = float(np.diff(t).mean())
    dy, dz = float(np.diff(y).mean()), float(np.diff(z).mean())
    nx = int(2 ** np.ceil(np.log2(t.size)))
    mtf = MannTurbulenceField.generate(alphaepsilon=1, L=L, Gamma=0,
                                       Nxyz=(nx, y.size, z.size),
                                       dxyz=(U_c * dt, dy, dz), seed=seed)
    u = mtf.uvw[0]                                   # [x, y, z]
    u = u / u.std()                                  # unit variance over the whole box
    return xr.DataArray(u[:t.size], dims=("t", "y", "z"),
                        coords={"t": t, "y": y, "z": z}).transpose("t", "z", "y")


def reconstruct(wake, bg, R, seed):
    """Reconstructed U, V, W (t, z, y) and the diagnostics of one plane."""
    U, U_bg = wake["U"], bg["U"]
    yc, zc, filled = filled_centres(U, U_bg, R)
    y_new, z_new = common_grid(U.y.values, U.z.values, yc, zc)
    r1, r2 = TAPER[0] * R, TAPER[1] * R

    # moving-frame deficit and wake-added u std
    mean_wake = moving_frame_mean(U, yc, zc, y_new, z_new)
    mean_bg = moving_frame_mean(U_bg, yc, zc, y_new, z_new)
    deficit = taper(mean_bg - mean_wake, r1, r2).rename("deficit")
    sigma_add_u = taper(added_sigma(moving_frame_std(U, yc, zc, y_new, z_new),
                                    moving_frame_std(U_bg, yc, zc, y_new, z_new)), r1, r2).rename("sigma_add_u")

    # wake advection speed for Taylor
    r = np.sqrt(mean_wake.y**2 + mean_wake.z**2)
    U_c = float(mean_wake.where(r < R).mean())

    u_box = unit_mann_u(U.t.values, U.y.values, U.z.values, U_c=U_c, L=L_OVER_D * 2 * R, seed=seed)
    env_u = place_on_centre(sigma_add_u, U_bg, yc, zc)
    U_mean = U_bg - place_on_centre(deficit, U_bg, yc, zc)
    U_mean, env_u, u_box = xr.align(U_mean, env_u, u_box, join="exact")  # raises if the grids differ

    rec = {"U": U_mean + env_u * u_box, "V": bg["V"], "W": bg["W"]}
    diag = dict(yc=yc, zc=zc, filled=filled, deficit=deficit, sigma_add_u=sigma_add_u, U_c=U_c)
    return rec, diag


def to_dataset(rec, diag, ds_wake, tau, seed, free_path):
    """Reconstructed plane in the layout of the LES Flowpos_<xx>D.nc files."""
    R = float(ds_wake.R.item())
    t, z, y = rec["U"].t.values, rec["U"].z.values, rec["U"].y.values
    coords = {"t": t, "z": z, "y": y, "x": [float(ds_wake.x.item())]}
    coords.update({k: [float(ds_wake[k].item())] for k in ("U0", "TI0", "R", "Prated", "zHub")})
    dims = ("t", "z", "y", "x")
    data = {c: (dims, rec[c].transpose("t", "z", "y").values[..., None].astype(np.float32)) for c in "UVW"}
    data.update(yc=("t", diag["yc"]), zc=("t", diag["zc"]), centre_filled=("t", diag["filled"].astype(np.int8)))
    for name in ("deficit", "sigma_add_u"):
        f = diag[name].rename({"y": "y_rel", "z": "z_rel"}).transpose("z_rel", "y_rel")
        data[name] = (("z_rel", "y_rel"), f.values)
    coords.update(y_rel=diag["deficit"].y.values, z_rel=diag["deficit"].z.values)
    attrs = dict(source="LES reconstruction (les_reconstruction.py): free stream shifted by tau, "
                        "moving-frame deficit and sigma_add_u * isotropic Mann u on the LES wake centre",
                 wake_file=str(ds_wake.encoding.get("source", "")), free_file=str(free_path),
                 time_shift_s=tau, mann_L_m=L_OVER_D * 2 * R, mann_Gamma=0.0, mann_seed=seed,
                 U_c=diag["U_c"], taper_r1_R=TAPER[0], taper_r2_R=TAPER[1],
                 n_centres_filled=int(diag["filled"].sum()),
                 components="U: deficit + added turbulence; V, W: shifted free stream")
    return xr.Dataset(data, coords=coords, attrs=attrs)


# --------------------------------------------------------------------------- animation
def animate_field(U, yc, zc, R, x_d, interval=100):
    """Animate U(t, z, y) with the rotor outline at (0, 0) and the wake centre."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    U = U.transpose("t", "z", "y")
    fig, ax = plt.subplots()
    extent = [float(U.y.min()), float(U.y.max()), float(U.z.min()), float(U.z.max())]
    im = ax.imshow(U.isel(t=0).values, origin="lower", extent=extent,
                   vmin=float(U.min()), vmax=float(U.max()))
    fig.colorbar(im, ax=ax, label="U [m/s]")
    ax.set_xlabel("y [m]")
    ax.set_ylabel("z [m]")
    ax.set_aspect("equal")
    ax.add_patch(Circle((0.0, 0.0), R, fill=False, edgecolor="white", linestyle="--", linewidth=1.5))
    (cross,) = ax.plot(yc[0], zc[0], "rx", markersize=10, markeredgewidth=2)

    def update(i):
        im.set_array(U.isel(t=i).values)
        cross.set_data([yc[i]], [zc[i]])
        ax.set_title(f"Reconstructed U at x = {x_d}D, t = {U.t.values[i]:.1f} s")
        return [im, cross]

    return fig, FuncAnimation(fig, update, frames=U.sizes["t"], interval=interval)


# --------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    free_path = args.free or args.les_dir / "Flowpos_n2D.nc"
    x_d = args.x_d or find_distances(args.les_dir)
    if not x_d:
        raise SystemExit(f"No Flowpos_<xx>D.nc in {args.les_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for xd in x_d:
        wake_path = args.les_dir / f"Flowpos_{xd:02d}D.nc"
        wake, bg, tau, ds_wake = load_shifted(wake_path, free_path, args.t_start, args.t_end, args.time_shift)
        R = float(ds_wake.R.item())
        t = wake["U"].t.values
        print(f"{xd:02d}D: LES t = {t[0]:g}-{t[-1]:g} s ({len(t)} frames), background shifted by {tau:g} s")

        rec, diag = reconstruct(wake, bg, R, args.seed)
        print(f"{xd:02d}D: {int(diag['filled'].sum())} wake centres filled, U_c = {diag['U_c']:.2f} m/s, "
              f"max sigma_add_u = {float(diag['sigma_add_u'].max()):.2f} m/s")

        out = to_dataset(rec, diag, ds_wake, tau, args.seed, free_path)
        fn = args.out_dir / f"rec_Flowpos_{xd:02d}D.nc"
        out.to_netcdf(fn)
        print(f"{xd:02d}D: -> {fn}")

        if args.gif or args.show:
            import matplotlib.pyplot as plt
            from matplotlib.animation import PillowWriter
            fig, anim = animate_field(rec["U"], diag["yc"], diag["zc"], R, xd)
            if args.gif:
                fn_gif = args.out_dir / f"rec_U_yz_{xd:02d}D_animation.gif"
                anim.save(fn_gif, writer=PillowWriter(fps=args.fps), dpi=80)
                print(f"{xd:02d}D: -> {fn_gif}")
            if args.show:
                plt.show()
            plt.close(fig)


if __name__ == "__main__":
    main()
