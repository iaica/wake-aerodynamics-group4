"""HAWC2 turbulence boxes and htc files from the LES and DWM y-z flow planes.

For every downstream distance x_D where both an LES plane (<les-dir>/Flowpos_<xx>D.nc)
and a DWM plane (<dwm-dir>/dwm_Flowpos_<xx>D.nc, from scripts/dwm/dwm_meandering_centre.py)
exist, the y-z time series is turned into a HAWC2 turbulence box with Taylor's frozen
turbulence hypothesis (time -> x = U0 * t), written with hipersim's
TurbulenceField.to_hawc2. A free-stream reference box is made from <les-dir>/Flowpos_n2D.nc.
Where a reconstructed plane <rec-dir>/rec_Flowpos_<xx>D.nc (from
scripts/dwm/les_reconstruction.py) exists, a reconstructed-flow box is made as well
(optional: it does not change which distances are used; --no-rec skips it).
Each box gets an htc file rendered from templates/template_iea_22mw.htc.j2 with the wind
block from templates/wind_section/waked_wind.j2.

Cases: les_<xx>D, dwm_<xx>D and (if available) rec_<xx>D for each distance, and free_n2D.

Time window
-----------
All boxes cover the same LES times: the LES time steps that lie in every LES file, every
reconstructed file, every DWM file (within dt/2 of a DWM sample) and the free-stream file,
optionally limited by --t-start / --t-end. The LES, reconstructed and free-stream planes
are used as they are (the reconstructed planes are already in LES time, their background
shifted by the travel time as in DWM). Each DWM frame
is the DWM sample nearest in time to the LES time (DWM times are LES times + a sub-step
offset, ~0.6 s; the actual offset is printed and stored in cases.json). The free-stream
plane is not shifted by the travel time.

HAWC2 time t maps to LES time as  t_LES = t_window_start + t. The simulation runs for the
box duration, (N - 1) dt, and output is written from --transient onwards.

Box content
-----------
u = U - U0, v = V, w = W, and the htc sets wsp = U0 with a uniform profile, so HAWC2
sees the plane's U (mean shear, wake deficit and meandering included). dx = U0 dt;
dy, dz are the plane's grid spacings. The LES, DWM and reconstructed boxes use the DWM
grid (the LES wake grid cut to the free-stream plane extent); the free-stream box keeps
its own grid.
Optional --y-lim / --z-lim crop all boxes. Box plane 0 is the first time step (reaches
the rotor first); the box is centred on the plane's y-z centre through center_pos0. The y
index is reversed so that the plane's +y lands on HAWC2 global +x (see write_box).

Output (in --out-dir)
---------------------
turb/<case>_{u,v,w}.turb, htc/<case>.htc, control/ and data/ (copied from scripts/hawc2),
empty res/ and log/, and cases.json (window, offsets, grid and centre of each case).
Run HAWC2 from --out-dir, e.g.  hawc2mb htc/les_05D.htc

Usage:
    python scripts/hawc2/make_hawc2_boxes.py --les-dir /work3/emlh/IgnacioJoey/flowdata \
        --dwm-dir plots/dwm_meandering_centre --rec-dir plots/les_reconstruction \
        --out-dir /work3/<user>/hawc2_runs

Run `python scripts/hawc2/make_hawc2_boxes.py --help` for all options.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import jinja2
import numpy as np
import xarray as xr
from hipersim import TurbulenceField

HAWC2_DIR = Path(__file__).resolve().parent
REPO = HAWC2_DIR.parents[1]
TEMPLATES = HAWC2_DIR / "templates"
CONTROLLER_EXT = {"linux": "so", "windows": "dll"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--les-dir", type=Path, default=REPO / "data" / "test_les_data",
                   help="folder with the LES planes Flowpos_<xx>D.nc and Flowpos_n2D.nc")
    p.add_argument("--dwm-dir", type=Path, default=REPO / "plots" / "dwm_meandering_centre",
                   help="folder with the DWM planes dwm_Flowpos_<xx>D.nc")
    p.add_argument("--rec-dir", type=Path, default=REPO / "plots" / "les_reconstruction",
                   help="folder with the reconstructed planes rec_Flowpos_<xx>D.nc")
    p.add_argument("--no-rec", action="store_true", help="skip the reconstructed-flow cases")
    p.add_argument("--free-name", default="Flowpos_n2D.nc", help="free-stream plane file in --les-dir")
    p.add_argument("--x-d", type=int, nargs="+", default=None,
                   help="distances [D] (default: every distance with both an LES and a DWM file)")
    p.add_argument("--no-free", action="store_true", help="skip the free-stream reference case")
    p.add_argument("--t-start", type=float, default=None, help="earliest LES time of the window [s]")
    p.add_argument("--t-end", type=float, default=None, help="latest LES time of the window [s]")
    p.add_argument("--transient", type=float, default=200.0,
                   help="HAWC2 start-up time [s] excluded from the output")
    p.add_argument("--y-lim", type=float, nargs=2, default=None, metavar=("YMIN", "YMAX"),
                   help="crop the boxes to this y range [m, relative to the hub]")
    p.add_argument("--z-lim", type=float, nargs=2, default=None, metavar=("ZMIN", "ZMAX"),
                   help="crop the boxes to this z range [m, relative to the hub]")
    p.add_argument("--platform", choices=list(CONTROLLER_EXT), default="linux",
                   help="platform HAWC2 runs on (controller library extension)")
    p.add_argument("--out-dir", type=Path, default=HAWC2_DIR / "runs",
                   help="run folder: turb/, htc/, control/, data/, res/, log/ are created here")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- input planes
def find_distances(les_dir, dwm_dir):
    """Distances [D] with both an LES and a DWM plane file."""
    les = {int(m.group(1)) for f in les_dir.glob("Flowpos_*D.nc") if (m := re.fullmatch(r"Flowpos_(\d+)D\.nc", f.name))}
    dwm = {int(m.group(1)) for f in dwm_dir.glob("dwm_Flowpos_*D.nc")
           if (m := re.fullmatch(r"dwm_Flowpos_(\d+)D\.nc", f.name))}
    return sorted(les & dwm)


def time_step(t, name):
    dt = np.diff(t)
    if not np.allclose(dt, dt[0], rtol=1e-6, atol=1e-6):
        raise ValueError(f"{name}: time step is not constant ({dt.min()}-{dt.max()} s)")
    return float(dt[0])


def common_window(les_ds, dwm_ds, t_start, t_end):
    """LES times shared by all files (DWM within dt/2), limited to [t_start, t_end]."""
    t = les_ds[0].t.values
    dt = time_step(t, "LES")
    for ds in les_ds[1:]:
        if not np.isclose(time_step(ds.t.values, "LES"), dt):
            raise ValueError("LES files have different time steps")
        t = t[np.isin(np.round(t / dt), np.round(ds.t.values / dt))]
    for ds in dwm_ds:
        td = ds.t.values
        if not np.isclose(time_step(td, "DWM"), dt):
            raise ValueError(f"DWM time step {time_step(td, 'DWM')} s differs from the LES {dt} s")
        idx = np.clip(np.searchsorted(td, t), 1, len(td) - 1)
        nearest = np.minimum(np.abs(td[idx - 1] - t), np.abs(td[idx] - t))
        t = t[nearest <= dt / 2 + 1e-9]
    if t_start is not None:
        t = t[t >= t_start - 1e-9]
    if t_end is not None:
        t = t[t <= t_end + 1e-9]
    if len(t) and not np.allclose(np.diff(t), dt):
        raise ValueError("The common window has gaps")
    return t, dt


def crop(ds, y_ref, z_ref, y_lim, z_lim):
    """Restrict ds to the y-z range of the reference grid and the optional limits."""
    y_lo, y_hi = y_ref.min(), y_ref.max()
    z_lo, z_hi = z_ref.min(), z_ref.max()
    if y_lim is not None:
        y_lo, y_hi = max(y_lo, y_lim[0]), min(y_hi, y_lim[1])
    if z_lim is not None:
        z_lo, z_hi = max(z_lo, z_lim[0]), min(z_hi, z_lim[1])
    tol = 1e-3
    y, z = ds.y.values, ds.z.values
    return ds.sel(y=y[(y >= y_lo - tol) & (y <= y_hi + tol)], z=z[(z >= z_lo - tol) & (z <= z_hi + tol)])


def plane_uvw(ds, t, U0, nearest=False):
    """U - U0, V, W of plane ds at times t as float32 arrays (t, y, z)."""
    if nearest:
        ds = ds.sel(t=t, method="nearest")
    else:
        ds = ds.sel(t=t)
    out = [ds[c].squeeze("x", drop=True).transpose("t", "y", "z").values.astype(np.float32) for c in "UVW"]
    out[0] = out[0] - np.float32(U0)
    for c, a in zip("UVW", out):
        if not np.isfinite(a).all():
            raise ValueError(f"{c} has non-finite values")
    return out


def grid_spacing(a):
    return float((a[-1] - a[0]) / (len(a) - 1))


# --------------------------------------------------------------------------- HAWC2 output
def write_box(uvw, dt, U0, y, z, turb_dir, case):
    """Write the HAWC2 box files with hipersim.

    Box index (x, y, z) = (time, reversed y, z). Checked with HAWC2 13.2 and
    'box_front first_plane' (scratch test with free_wind output): plane 0 reaches the rotor
    first, z index increases upwards, but the y index increases towards HAWC2 global -x,
    whereas the plane's +y (left, looking downwind) is global +x. Reversing y puts each
    point at global x = y about center_pos0. v and w keep their sign (global Vx = v, Vz = -w).
    """
    box = np.array(uvw)[:, :, ::-1, :]  # (3, Nt, Ny, Nz); plane 0 = first time step, y reversed
    Nxyz = box.shape[1:]
    dxyz = (U0 * dt, grid_spacing(y), grid_spacing(z))
    tf = TurbulenceField(box, Nxyz=Nxyz, dxyz=dxyz, generator="LES/DWM plane (Taylor)")
    tf.to_hawc2(folder=str(turb_dir), basename=f"{case}_")
    return Nxyz, dxyz


def render_htc(case, Nxyz, dxyz, U0, centre, zHub, time_stop, transient, platform, header):
    """htc text for one case; paths are relative to the run folder."""
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES)),
                             undefined=jinja2.StrictUndefined, keep_trailing_newline=True)
    (Nx, Ny, Nz), (dx, dy, dz) = Nxyz, dxyz
    yc, zc = centre
    wind = env.get_template("wind_section/waked_wind.j2").render(
        wsp=f"{U0:g}",
        # HAWC2 global coordinates: x lateral (= plane y), y downwind, z downwards
        center_pos0_x=f"{yc:.4f}", center_pos0_y="0.0", center_pos0_z=f"{-(zHub + zc):.4f}",
        filename_u=f"./turb/{case}_u.turb", filename_v=f"./turb/{case}_v.turb",
        filename_w=f"./turb/{case}_w.turb",
        Nx=Nx, Ny=Ny, Nz=Nz, dx=f"{dx:.6f}", dy=f"{dy:.6f}", dz=f"{dz:.6f}")
    htc = env.get_template("template_iea_22mw.htc.j2").render(
        time_stop=f"{time_stop:g}", logfile_path=f"./log/{case}.log", wind_block=wind,
        controller_ext=CONTROLLER_EXT[platform], output_path=f"./res/{case}",
        time_out_start=f"{transient:g}", time_out_end=f"{time_stop:g}")
    return "".join(f"; {line}\n" for line in header) + htc


def prepare_run_dir(out_dir):
    for sub in ("turb", "htc", "res", "log"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("control", "data"):
        if (HAWC2_DIR / sub).resolve() != (out_dir / sub).resolve():
            shutil.copytree(HAWC2_DIR / sub, out_dir / sub, dirs_exist_ok=True)


# --------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    x_d = args.x_d or find_distances(args.les_dir, args.dwm_dir)
    if not x_d:
        raise SystemExit(f"No distance with both an LES file in {args.les_dir} and a DWM file in {args.dwm_dir}")

    les = {xd: xr.open_dataset(args.les_dir / f"Flowpos_{xd:02d}D.nc") for xd in x_d}
    dwm = {xd: xr.open_dataset(args.dwm_dir / f"dwm_Flowpos_{xd:02d}D.nc") for xd in x_d}
    free = None if args.no_free else xr.open_dataset(args.les_dir / args.free_name)
    rec = {} if args.no_rec else {xd: xr.open_dataset(p) for xd in x_d
                                  if (p := args.rec_dir / f"rec_Flowpos_{xd:02d}D.nc").exists()}
    missing = [xd for xd in x_d if xd not in rec]
    if not args.no_rec and missing:
        print(f"No reconstructed plane in {args.rec_dir} for {missing} D: no rec case there")

    ref = les[x_d[0]]
    U0, zHub, R = float(ref.U0.item()), float(ref.zHub.item()), float(ref.R.item())
    for ds in [*les.values(), *dwm.values(), *rec.values()] + ([free] if free is not None else []):
        if not (np.isclose(ds.U0.item(), U0) and np.isclose(ds.zHub.item(), zHub)):
            raise ValueError("U0 or zHub differ between the input files")

    t, dt = common_window(list(les.values()) + list(rec.values()) + ([free] if free is not None else []),
                          list(dwm.values()), args.t_start, args.t_end)
    if len(t) < 2:
        raise SystemExit("The LES, DWM and reconstructed files have no common time window")
    time_stop = (len(t) - 1) * dt
    if time_stop <= args.transient:
        raise SystemExit(f"Common window ({t[0]:g}-{t[-1]:g} s, {time_stop:g} s) is not longer than the "
                         f"transient ({args.transient:g} s)")
    print(f"Common window: LES t = {t[0]:g}-{t[-1]:g} s ({len(t)} steps, dt = {dt:g} s), "
          f"HAWC2 time_stop = {time_stop:g} s, output from {args.transient:g} s")

    out = args.out_dir
    prepare_run_dir(out)

    cases = {}
    for xd in x_d:
        # LES and DWM on the DWM grid (the LES wake grid cut to the free-stream extent)
        y_ref, z_ref = dwm[xd].y.values, dwm[xd].z.values
        kinds = [("les", les[xd], False), ("dwm", dwm[xd], True)]
        if xd in rec:
            kinds.append(("rec", rec[xd], False))
        for kind, ds, nearest in kinds:
            cases[f"{kind}_{xd:02d}D"] = dict(ds=crop(ds, y_ref, z_ref, args.y_lim, args.z_lim), nearest=nearest,
                                             source=str(ds.encoding.get("source", "")), x_D=xd)
    if free is not None:
        cases["free_n2D"] = dict(ds=crop(free, free.y.values, free.z.values, args.y_lim, args.z_lim),
                                 nearest=False, source=str(free.encoding.get("source", "")), x_D=-2)

    # Same grid for the LES, DWM and reconstructed box at each distance
    for xd in x_d:
        b = cases[f"dwm_{xd:02d}D"]["ds"]
        for kind in ("les", "rec"):
            if f"{kind}_{xd:02d}D" not in cases:
                continue
            a = cases[f"{kind}_{xd:02d}D"]["ds"]
            if not (a.y.size == b.y.size and a.z.size == b.z.size
                    and np.allclose(a.y, b.y, atol=1e-3) and np.allclose(a.z, b.z, atol=1e-3)):
                raise ValueError(f"{kind.upper()} and DWM grids differ at {xd}D")

    summary = dict(t_window_start=float(t[0]), t_window_end=float(t[-1]), dt=dt, n_steps=len(t),
                   time_stop=time_stop, transient=args.transient, U0=U0, zHub=zHub, R=R,
                   platform=args.platform, t_les="t_window_start + t_hawc2", cases={})
    for case, c in cases.items():
        ds = c["ds"]
        y, z = ds.y.values, ds.z.values
        if c["nearest"]:
            t_used = ds.t.sel(t=t, method="nearest").values
            offset = t_used - t
            print(f"{case}: DWM sample offset from LES time {offset.min():+.3f} to {offset.max():+.3f} s")
        else:
            offset = np.zeros(1)
        uvw = plane_uvw(ds, t, U0, nearest=c["nearest"])
        Nxyz, dxyz = write_box(uvw, dt, U0, y, z, out / "turb", case)
        centre = ((y[0] + y[-1]) / 2, (z[0] + z[-1]) / 2)
        header = [f"Case {case}: box from {c['source']}",
                  f"Generated by scripts/hawc2/make_hawc2_boxes.py (hipersim TurbulenceField.to_hawc2)",
                  f"LES time window {t[0]:g}-{t[-1]:g} s; t_LES = {t[0]:g} + t_HAWC2",
                  f"Box: u = U - U0 (U0 = {U0:g} m/s), v = V, w = W; plane y {y[0]:.2f}..{y[-1]:.2f} m, "
                  f"z {z[0]:.2f}..{z[-1]:.2f} m (relative to the hub)"]
        if c["nearest"]:
            header.append(f"DWM samples nearest to LES time, offset {offset.mean():+.3f} s")
        (out / "htc" / f"{case}.htc").write_text(
            render_htc(case, Nxyz, dxyz, U0, centre, zHub, time_stop, args.transient, args.platform, header))
        summary["cases"][case] = dict(source=c["source"], x_D=c["x_D"], Nxyz=list(map(int, Nxyz)),
                                      dxyz=list(map(float, dxyz)), y_range=[float(y[0]), float(y[-1])],
                                      z_range=[float(z[0]), float(z[-1])], centre_yz=list(map(float, centre)),
                                      time_offset_mean=float(offset.mean()),
                                      htc=f"htc/{case}.htc", turb=[f"turb/{case}_{c}.turb" for c in "uvw"])
        mean_u = float(uvw[0][:, np.abs(y) <= R][:, :, np.abs(z) <= R].mean() + U0)
        print(f"{case}: box {Nxyz} with d = ({dxyz[0]:.3f}, {dxyz[1]:.3f}, {dxyz[2]:.3f}) m, "
              f"mean U over |y|,|z| <= R = {mean_u:.2f} m/s -> htc/{case}.htc")

    (out / "cases.json").write_text(json.dumps(summary, indent=2))
    print(f"Run folder: {out} (run HAWC2 from there, e.g. hawc2mb htc/{next(iter(cases))}.htc)")


if __name__ == "__main__":
    main()
