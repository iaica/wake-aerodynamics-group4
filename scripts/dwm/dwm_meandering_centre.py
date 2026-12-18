"""Wake-centre position from the Dynamiks DWM meandering model, driven by the LES inflow plane.

The LES free-stream y-z plane 2D upstream of the rotor (Flowpos_n2D.nc) is turned
into a Dynamiks turbulence box with Taylor's frozen-turbulence hypothesis
(time -> x = -U0 * t). A single IEA 22 MW turbine (PyWake IEA_22MW_280_RWT) is simulated with
`dynamiks.dwm.DWMFlowSimulation`. At the requested downstream distances the DWM u is
sampled on the y-z plane at every valid time step, and the wake centre is found with the
same method as for the LES: `wake_centre` from sigma_meandering.py, with U0(z) the
time- and y-averaged free-stream u (the DWM u without wakes for DWM, Flowpos_n2D U for
LES). The meandering particle path is kept in the NetCDF output for reference only.

Model set-up
------------
- Particle motion: `dynamiks.dwm.particle_motion_models.ParticleMotionModel`.
  Lateral particle velocities are the low-pass filtered v, w at the particle
  position; the x speed, temporal filter and spatial filter are CLI options. The default
  temporal filter is the Larsen et al. (2008) cut-off U/(2D), as in Steiner et al. (2026).
- Deficit: `jDWMAinslieGenerator`. The eddy-viscosity model is a CLI option (--viscosity);
  the default is the Keck (2012) mixing-length model (k1 = 0.0914, k2 = 0.0216) with the
  Keck boundary condition, as in Steiner et al. (2026). 'madsen' and 'larsen' use the
  Madsen boundary condition, 'madsen' being the jDWM default. --k1 and --k2 override the
  model's coefficients. The deficit does not move the particles (`include_wakes=False`),
  so it has no effect on the particle path, only on the DWM flow field (and so on the
  deficit-based wake centre and mean deficit).
- Added turbulence: by default (--added-turbulence mann) the Dynamiks default
  SynchronizedAutoScalingIsotropicMannTurbulence; --added-turbulence none switches it off.
  It changes the DWM flow field (and so the deficit-based wake centre), not the particle
  path or the mean deficit.
- Turbulence box: u = U - U0 at each grid point, and the site adds the uniform U0
  back, so the DWM free stream reproduces the LES U exactly, including its mean shear
  and lateral variation. V and W are used as they are (mean veer/upflow included),
  unless --fluctuations-only is given. Transport speed and site mean wind speed are U0
  from the file. The box repeats periodically in x.

Time alignment
--------------
With frozen turbulence and a constant particle x speed, a particle released at
simulation time t_r keeps sampling the plane at LES time t_0 + t_r all the way
downstream. The model's time axis is mapped to LES time as
    t_LES = t_0 + time_offset + t_sim,
where time_offset is the plane-to-rotor travel time, by default
(x_rotor - x_plane) / U0 = 2D / U0. Use --time-offset to set it by hand.

A sample at distance x and time t_sim is valid only if the particles it is
interpolated from were released while the record was playing at the rotor:
    spin_up + dt_p <= t_sim - x / U_x <= (N - 1) dt - dt_p,
where dt_p = d_particle * D / U_x is the release interval between neighbouring
particles. Invalid samples (particles placed at t = 0, wrapped box) are NaN.

Outputs (in --out-dir)
----------------------
- dwm_wake_centre.nc : yc, zc [m] and yc_R, zc_R [R] versus (t, x_D), in LES time, from
  wake_centre; yc_particle, zc_particle [m] from the particle path
- dwm_wake_centre_timeseries_<xx>D.png : time series at each distance, LES overlay
- dwm_wake_centre_histogram_<xx>D.png  : histograms with Gaussian fits, LES overlay
- dwm_mean_deficit_profiles_<xx>D.png : time-averaged deficit U_free - U_wake along the
  horizontal (z = 0) and vertical (y = 0) lines through the hub, with Gaussian fits, DWM
  next to LES (as in sigma_fix_fit.py). The DWM deficit is mean(u without wakes) -
  mean(u with wakes) on the LES wake grid, averaged over the valid window at each
  distance; the LES deficit is mean(Flowpos_n2D U) - mean(Flowpos_<xx>D U) over the whole
  of each file.
- dwm_Flowpos_<xx>D.nc : DWM U, V, W (wakes included) on the same y-z grid, in the layout
  of the LES Flowpos_<xx>D.nc files (t in LES time, valid window at that distance only)
- dwm_U_mean_<xx>D.png : time-averaged DWM U in that y-z plane (as sigma_fix_fit.py)
- with --animate: dwm_vs_les_u_yz_<xx>D.gif and dwm_vs_les_u_xy_hub.gif, the DWM u
  (meandering Ainslie wake included) next to the LES u at the same LES time. Frames
  cover the valid window at the largest distance (--anim-duration, --anim-stride to
  shorten or thin). Planes are cropped to the inflow box's y-z extent, and the
  hub-height plane to -2D <= x <= max(x_d) + 1D. The LES panel is blank at times the
  LES file does not cover. --anim-centre adds a red 'x' at the wake centre in each y-z panel
  (wake_centre for both).

The LES wake centres are computed on <les-dir>/Flowpos_<xx>D.nc when that file exists,
the DWM ones on the LES wake grid cut to the inflow-plane extent (the DWM grid).

Usage:
    python scripts/dwm/dwm_meandering_centre.py
    python scripts/dwm/dwm_meandering_centre.py --free /work3/emlh/IgnacioJoey/flowdata/Flowpos_n2D.nc \
        --les-dir /work3/emlh/IgnacioJoey/flowdata --t-start 1000 --t-end 4600 --x-d 5 10

Run `python scripts/dwm/dwm_meandering_centre.py --help` for all options.
"""
import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import scipy.stats as stats
import xarray as xr
from scipy.optimize import curve_fit
from dynamiks.dwm import DWMFlowSimulation
from dynamiks.dwm.added_turbulence_models import SynchronizedAutoScalingIsotropicMannTurbulence
from dynamiks.dwm.particle_deficit_profiles.ainslie import jDWMAinslieGenerator
from dynamiks.dwm.particle_motion_models import (CutOffFrqLarsen2008,
                                                 CutOffFrqLio2021,
                                                 ParticleMotionModel, XSpeed)
from dynamiks.sites import TurbulenceFieldSite
from dynamiks.sites.turbulence_fields import TurbulenceField
from dynamiks.wind_turbines import PyWakeWindTurbines
from jDWM import BoundaryCondition, EddyViscosityModel
from py_wake.examples.data.iea22mw import IEA_22MW_280_RWT
from py_wake.rotor_avg_models import CGIRotorAvg

REPO = Path(__file__).resolve().parents[2]
#TEST_DATA = REPO / "data" / "test_les_data"
TEST_DATA = Path("/work3/emlh/IgnacioJoey/flowdata")
sys.path.insert(0, str(REPO))  # for the scripts.* imports inside sigma_moving_fit
sys.path.insert(0, str(REPO / "scripts" / "les_data_analysis"))
from sigma_fix_fit import FIT_YLIM, U_LIM, gaussian, plot_plane  # noqa: E402
from sigma_meandering import wake_centre  # noqa: E402
from sigma_moving_fit import load_frames, wake_centres  # noqa: E402

COLOR_LES = "#2a78d6"  # categorical slot 1
COLOR_DWM = "#eb6834"  # categorical slot 2

TEMPORAL_FILTERS = {"lio2021": CutOffFrqLio2021, "larsen2008": CutOffFrqLarsen2008, "none": None}
# name: (eddy-viscosity model, boundary condition, name of its ambient coefficient)
VISCOSITY_MODELS = {"keck": (EddyViscosityModel.keck, BoundaryCondition.keck, "k1"),
                    "madsen": (EddyViscosityModel.madsen, BoundaryCondition.madsen, "k1"),
                    "larsen": (EddyViscosityModel.larsen, BoundaryCondition.madsen, "kamb")}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--free", type=Path, default=TEST_DATA / "Flowpos_n2D.nc",
                   help="free-stream (upstream) y-z plane file used as model inflow")
    p.add_argument("--les-dir", type=Path, default=TEST_DATA,
                   help="folder with the LES wake planes Flowpos_<xx>D.nc for the comparison")
    p.add_argument("--x-d", type=float, nargs="+", default=[5, 10],
                   help="downstream distances [D] where the wake centre is extracted")
    p.add_argument("--t-start", type=float, default=None, help="first LES time of the inflow [s] (default: first)")
    p.add_argument("--t-end", type=float, default=None, help="last LES time of the inflow [s] (default: last)")
    p.add_argument("--time-offset", type=float, default=None,
                   help="plane-to-rotor travel time [s] used to map model time to LES time "
                        "(default: (x_rotor - x_plane) / U0)")
    p.add_argument("--spin-up", type=float, default=0.0,
                   help="extra time [s] after the start of the record before particles count as valid")
    p.add_argument("--x-speed", choices=[s.name.lower() for s in XSpeed], default="global",
                   help="particle advection speed along x (Dynamiks XSpeed)")
    p.add_argument("--temporal-filter", default="larsen2008",
                   help="'lio2021' (U/4D), 'larsen2008' (U/2D), 'none' or a cut-off frequency in Hz")
    p.add_argument("--spatial-filter", choices=["none", "cgi"], default="cgi",
                   help="spatial average of the particle velocity over the wake area (CGIRotorAvg(7))")
    p.add_argument("--fluctuations-only", action="store_true",
                   help="also remove the time-mean of V and W from the inflow")
    p.add_argument("--d-particle", type=float, default=0.2, help="particle spacing [D]")
    p.add_argument("--viscosity", choices=list(VISCOSITY_MODELS), default="keck",
                   help="Ainslie eddy-viscosity model (jDWM); 'keck' also uses the Keck boundary "
                        "condition, the others the Madsen one")
    p.add_argument("--k1", type=float, default=None,
                   help="ambient eddy-viscosity coefficient (default: model default; 'larsen' calls it kamb)")
    p.add_argument("--k2", type=float, default=None, help="wake eddy-viscosity coefficient (default: model default)")
    p.add_argument("--added-turbulence", choices=["none", "mann"], default="mann",
                   help="wake-added turbulence: 'none', or 'mann' for the Dynamiks default "
                        "SynchronizedAutoScalingIsotropicMannTurbulence")
    p.add_argument("--out-dir", type=Path, default=REPO / "plots" / "dwm_meandering_centre",
                   help="directory for the NetCDF and PNG output")
    p.add_argument("--dpi", type=int, default=150, help="figure resolution")
    p.add_argument("--show", action="store_true", help="also show the figures interactively")
    a = p.add_argument_group("animation of u (DWM next to LES)")
    a.add_argument("--animate", action="store_true",
                   help="save GIFs of u in the y-z planes at --x-d and in the hub-height x-y plane")
    a.add_argument("--les-hh", type=Path, default=None,
                   help="LES hub-height x-y plane file (default: <les-dir>/Flowpos_hubheightplane.nc)")
    a.add_argument("--anim-duration", type=float, default=600,
                   help="animation length [s] from the start of the valid window (default: whole window)")
    a.add_argument("--anim-stride", type=int, default=1, help="use every n-th time step in the animation")
    a.add_argument("--anim-fps", type=int, default=10, help="GIF frame rate")
    a.add_argument("--anim-dpi", type=int, default=80, help="GIF resolution")
    a.add_argument("--anim-centre", action="store_true",
                   help="mark the wake centre in the y-z plane animations (DWM particle path in the "
                        "DWM panel, LES wake_centres in the LES panel)")
    return p.parse_args()


class LESPlaneTurbulenceField(TurbulenceField):
    """Dynamiks turbulence field with a fixed turbulence intensity.

    The base class estimates TI as std(u)/mean(u) of the box, which breaks down
    when the box holds U - U0, whose mean is close to zero.
    """

    def __init__(self, uvw, Nxyz, dxyz, ti):
        TurbulenceField.__init__(self, uvw, Nxyz=Nxyz, dxyz=dxyz, bounds=None)
        self._ti = ti

    def get_turbulence_intensity(self, xyz, U):
        return np.zeros_like(U) + self._ti


def load_inflow(path, t_start, t_end):
    """Load the inflow plane as (t, y, z) arrays and its metadata."""
    ds = xr.open_dataset(path)
    ds = ds.sel(t=slice(t_start, t_end))
    uvw = [ds[c].squeeze("x").transpose("t", "y", "z").values for c in "UVW"]
    t = ds.t.values
    dt = np.diff(t)
    if not np.allclose(dt, dt[0]):
        raise ValueError(f"Inflow time step is not constant ({dt.min()}-{dt.max()} s)")
    meta = dict(t=t, dt=float(dt[0]), y=ds.y.values, z=ds.z.values, x_plane=float(ds.x.values[0]),
                U0=float(ds.U0.item()), TI0=float(ds.TI0.item()), R=float(ds.R.item()),
                zHub=float(ds.zHub.item()), Prated=float(ds.Prated.item()))
    return uvw, meta


def build_site(uvw, meta, hub_height, fluctuations_only):
    """Turn the plane time series into a frozen-turbulence box and a Dynamiks site.

    Box index i holds plane frame N-1-i, so that larger x means earlier time. With the
    initial x offset -U0 (N-1) dt, the rotor (x=0) sees frame 0 at t_sim=0 and frame k
    at t_sim = k dt.
    """
    U, V, W = uvw
    # The site adds the uniform U0 back, so the DWM free stream is exactly the LES U:
    # mean shear and lateral variation of U included, not only the fluctuations
    u = U - meta["U0"]
    if fluctuations_only:
        V = V - V.mean(axis=0)
        W = W - W.mean(axis=0)
    box = np.array([u, V, W])[:, ::-1].astype(np.float32)  # (3, Nx, Ny, Nz), time reversed

    N, U0, dt = box.shape[1], meta["U0"], meta["dt"]
    dy, dz = np.diff(meta["y"]).mean(), np.diff(meta["z"]).mean()
    tf = LESPlaneTurbulenceField(box, Nxyz=box.shape[1:], dxyz=(U0 * dt, dy, dz), ti=meta["TI0"])
    offset = [-U0 * (N - 1) * dt, meta["y"][0], meta["z"][0] + hub_height]
    return TurbulenceFieldSite(ws=U0, turbulenceField=tf, turbulence_offset=offset,
                               turbulence_transport_speed=U0)


def particle_motion_model(args, U0, D):
    tf = args.temporal_filter.lower()
    temporal_filter = TEMPORAL_FILTERS[tf] if tf in TEMPORAL_FILTERS else float(tf)
    return ParticleMotionModel(x_speed=XSpeed[args.x_speed.capitalize()],
                               temporal_filter=temporal_filter,
                               spatial_filter=CGIRotorAvg(7) if args.spatial_filter == "cgi" else None)


def deficit_generator(viscosity, k1=None, k2=None):
    """Ainslie deficit generator with the chosen eddy-viscosity model and boundary condition.

    TI=1 is a placeholder: Dynamiks sets the rotor-averaged TI of each particle at run time
    and keeps the other coefficients.
    """
    model, bc, k1_name = VISCOSITY_MODELS[viscosity]
    kwargs = {name: v for name, v in ((k1_name, k1), ("k2", k2)) if v is not None}
    return jDWMAinslieGenerator(boundaryConditionModel=bc, viscosity_model=model(TI=1, **kwargs))


def run_dwm(site, wt, x_targets, n_steps, dt, motion_model, d_particle, on_step=None,
            added_turbulence=None, deficit=None):
    """Run the DWM simulation and return particle-path (y, z) [m] at x_targets per step.

    on_step(fs, k), if given, is called after every step k (e.g. to sample the flow field).
    deficit is the particle deficit generator (default: deficit_generator("keck")).
    """
    D = wt.diameter()[0]
    n_particles = int(np.ceil((x_targets.max() + D) / (d_particle * D))) + 1
    deficit = deficit if deficit is not None else deficit_generator("keck")
    fs = DWMFlowSimulation(site=site, windTurbines=wt, particleDeficitGenerator=deficit,
                           dt=dt, particleMotionModel=motion_model, d_particle=d_particle,
                           n_particles=n_particles, addedTurbulenceModel=added_turbulence)
    t_sim = np.zeros(n_steps)
    yz = np.full((n_steps, 2, len(x_targets)), np.nan)
    for k in range(n_steps):
        fs.step()
        t_sim[k] = fs.time
        x, y, z = fs.get_particle_path(0, x_targets)
        idx = np.searchsorted(x_targets, x)
        yz[k, 0, idx], yz[k, 1, idx] = y, z
        if on_step is not None:
            on_step(fs, k)
        if (k + 1) % 100 == 0 or k + 1 == n_steps:
            print(f"  step {k + 1}/{n_steps}", flush=True)
    return t_sim, yz


def les_centres(les_dir, x_d, free_path, R):
    """LES wake centres [R] at x_d D, or None if the plane file does not exist."""
    path = les_dir / f"Flowpos_{int(round(x_d)):02d}D.nc"
    if not path.exists():
        print(f"  no LES file {path.name}; skipping LES overlay at {x_d:g}D")
        return None
    ds_wake, ds_free = xr.open_dataset(path), xr.open_dataset(free_path)
    U_wake, U_free = load_frames(ds_wake, ds_free, -np.inf, np.inf, 1)
    c = wake_centres(U_wake, U_free, R)
    return U_wake.t.values, c[:, 0], c[:, 1]


def gauss_stats(s):
    s = s[np.isfinite(s)]
    return (s.mean(), s.std(ddof=1)) if len(s) > 1 else (np.nan, np.nan)


def plot_timeseries(t, yc, zc, les, x_d):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for i, (ax, s, lab) in enumerate(zip(axes, [yc, zc], ["$Y_C/R$", "$Z_C/R$"])):
        ax.plot(t, s, color=COLOR_DWM, lw=1.5, label="DWM (Dynamiks)")
        if les is not None:
            ax.plot(les[0], les[1 + i], color=COLOR_LES, lw=1.5, label="LES")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_title(f"Wake centre at {x_d:g}D")
    axes[-1].set_xlabel("LES time [s]")
    fig.tight_layout()
    return fig


def plot_histograms(yc, zc, les, x_d):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    sources = [("DWM", COLOR_DWM, yc, zc)]
    if les is not None:
        sources.append(("LES", COLOR_LES, les[1], les[2]))
    for i, (ax, lab) in enumerate(zip(axes, ["$Y_C/R$", "$Z_C/R$"])):
        for name, color, *series in sources:
            s = series[i][np.isfinite(series[i])]
            if len(s) < 2:
                continue
            mu, sigma = gauss_stats(s)
            ax.hist(s, bins="auto", density=True, alpha=0.4, color=color)
            xx = np.linspace(s.min() - sigma, s.max() + sigma, 200)
            ax.plot(xx, stats.norm.pdf(xx, mu, sigma), color=color, lw=2,
                    label=fr"{name}: $\mu$={mu:.3f}, $\sigma$={sigma:.3f}")
        ax.set_xlabel(lab)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Probability density [-]")
    fig.suptitle(f"Wake-centre distribution at {x_d:g}D")
    fig.tight_layout()
    return fig


def within(a, lo, hi):
    return a[(a >= lo - 1e-6) & (a <= hi + 1e-6)]


def animation_planes(args, meta, x_d, D, hub_height):
    """Planes to animate: DWM sampling points (Dynamiks coordinates) and matching LES u.

    Each plane is cropped to the y (and z) range of the inflow box, beyond which the box
    only repeats, and the hub-height plane to -2D <= x <= max(x_d) + 1D. LES u is a lazy
    DataArray with dims (t, rows, cols), or None if the file does not exist.
    """
    y_in, z_in = meta["y"], meta["z"]
    planes = []
    for xd in x_d:
        path = args.les_dir / f"Flowpos_{int(round(xd)):02d}D.nc"
        les = None
        if path.exists():
            ds = xr.open_dataset(path)
            y = within(ds.y.values, y_in.min(), y_in.max())
            z = within(ds.z.values, z_in.min(), z_in.max())
            les = ds["U"].squeeze("x").sel(y=y, z=z).transpose("t", "z", "y")
        else:
            y, z = y_in, z_in
        Z, Y = np.meshgrid(z, y, indexing="ij")
        xyz = np.array([np.full(Y.size, xd * D), Y.ravel(), Z.ravel() + hub_height])
        planes.append(dict(name=f"yz_{int(round(xd)):02d}D", kind="yz", title=f"y-z plane at {xd:g}D", x_d=xd,
                           cols=y, rows=z, xyz=xyz, les=les))

    path = args.les_hh or args.les_dir / "Flowpos_hubheightplane.nc"
    x_lo, x_hi = -2 * D, x_d.max() * D + D
    les = None
    if path.exists():
        ds = xr.open_dataset(path)
        x = within(ds.x.values, x_lo, x_hi)
        y = within(ds.y.values, y_in.min(), y_in.max())
        les = ds["U"].squeeze("z").sel(x=x, y=y).transpose("t", "y", "x")
    else:
        x, y = np.arange(x_lo, x_hi, np.diff(y_in).mean()), y_in
    Y, X = np.meshgrid(y, x, indexing="ij")
    xyz = np.array([X.ravel(), Y.ravel(), np.full(X.size, hub_height)])
    planes.append(dict(name="xy_hub", kind="xy", title="x-y plane at hub height",
                       cols=x, rows=y, xyz=xyz, les=les))
    return planes


class FlowRecorder:
    """Samples the DWM u (wakes included) on the animation planes at selected steps."""

    def __init__(self, planes, steps):
        self.planes, self.steps = planes, set(steps)
        self.k, self.t_sim, self.frames = [], [], [[] for _ in planes]

    def __call__(self, fs, k):
        if k not in self.steps:
            return
        self.k.append(k)
        self.t_sim.append(fs.time)
        for p, frames in zip(self.planes, self.frames):
            u = np.asarray(fs.get_windspeed(p["xyz"], include_wakes=True))[0]
            frames.append(u.reshape(len(p["rows"]), len(p["cols"])))


def valid_release(t_sim, x, u_x, spin_up, dt_p, record_s):
    """True where a sample at distance x and time t_sim comes from particles released
    during the record (see 'Time alignment' in the module docstring)."""
    t_release = t_sim - x / u_x
    return (t_release >= spin_up + dt_p - 1e-6) & (t_release <= record_s - dt_p + 1e-6)


def les_mean_deficit(wake_path, free_path):
    """Time-averaged LES deficit U_free - U_wake on the wake grid, as in sigma_fix_fit.py.

    Same as sigma_fix_fit.load_aligned followed by the time mean, but the free stream is
    averaged before it is interpolated onto the wake grid (equal for linear interpolation,
    and it avoids interpolating every frame).
    """
    ds_wake, ds_free = xr.open_dataset(wake_path), xr.open_dataset(free_path)
    y_min = max(ds_wake.y.min().item(), ds_free.y.min().item())
    y_max = min(ds_wake.y.max().item(), ds_free.y.max().item())
    z_min = max(ds_wake.z.min().item(), ds_free.z.min().item())
    z_max = min(ds_wake.z.max().item(), ds_free.z.max().item())
    U_wake = ds_wake["U"].sel(y=slice(y_min, y_max), z=slice(z_min, z_max)).mean("t").squeeze("x", drop=True)
    U_free = ds_free["U"].sel(y=slice(y_min, y_max), z=slice(z_min, z_max)).mean("t").squeeze("x", drop=True)
    U_free = U_free.interp(y=U_wake.y, z=U_wake.z)
    return (U_free - U_wake).transpose("z", "y")


def deficit_planes(args, meta, x_d, D, hub_height):
    """y-z planes where the DWM mean deficit is sampled, one per distance.

    The grid is the LES wake grid cut to the free-stream plane extent (as in
    sigma_fix_fit.py) when the LES file exists, else the inflow grid. 'les' holds the
    LES mean deficit (z, y) or None.
    """
    planes = []
    for xd in x_d:
        path = args.les_dir / f"Flowpos_{int(round(xd)):02d}D.nc"
        if path.exists():
            les = les_mean_deficit(path, args.free)
            y, z = les.y.values, les.z.values
        else:
            les, y, z = None, meta["y"], meta["z"]
        Z, Y = np.meshgrid(z, y, indexing="ij")
        xyz = np.array([np.full(Y.size, xd * D), Y.ravel(), Z.ravel() + hub_height])
        planes.append(dict(x_d=xd, x=xd * D, y=y, z=z, xyz=xyz, les=les))
    return planes


class DeficitAccumulator:
    """Records the DWM flow on the deficit planes over the valid window.

    Keeps the waked U, V, W of every valid step (for the NetCDF output) and the sums of
    u with and without wakes (for the mean deficit).
    """

    def __init__(self, planes, u_x, spin_up, dt_p, record_s):
        self.planes = planes
        self.window = dict(u_x=u_x, spin_up=spin_up, dt_p=dt_p, record_s=record_s)
        shapes = [(len(p["z"]), len(p["y"])) for p in planes]
        self.sum_wake = [np.zeros(s) for s in shapes]
        self.sum_free = [np.zeros(s) for s in shapes]
        self.n = np.zeros(len(planes), dtype=int)
        self.t_sim = [[] for _ in planes]
        self.uvw = [[] for _ in planes]  # per plane: list of (3, z, y) float32 frames

    def __call__(self, fs, k):
        for j, p in enumerate(self.planes):
            if not valid_release(fs.time, p["x"], **self.window):
                continue
            shape = self.sum_wake[j].shape
            uvw = np.asarray(fs.get_windspeed(p["xyz"], include_wakes=True)).reshape(3, *shape)
            self.sum_wake[j] += uvw[0]
            self.sum_free[j] += np.asarray(fs.get_windspeed(p["xyz"], include_wakes=False))[0].reshape(shape)
            self.n[j] += 1
            self.t_sim[j].append(fs.time)
            self.uvw[j].append(uvw.astype(np.float32))

    def wake_centres(self, j, R):
        """Wake centre (Yc, Zc) [R] of every recorded frame on plane j.

        Same method as sigma_moving_fit.wake_centres for the LES: wake_centre from
        sigma_meandering.py with U0(z) the time- and y-averaged free-stream u, here the
        DWM u without wakes over the same frames.
        """
        if not self.n[j]:
            return np.zeros((0, 2))
        p = self.planes[j]
        U0_prof = (self.sum_free[j] / self.n[j]).mean(axis=1)[:, None]  # (nz, 1)
        yg, zg = np.meshgrid(p["y"], p["z"])
        return np.array([wake_centre(yg, zg, f[0], U0_prof, R=R) for f in self.uvw[j]])

    def flow_dataset(self, j, t_offset, meta):
        """Waked DWM flow on plane j in the layout of the LES Flowpos_<xx>D.nc files.

        U, V, W (t, z, y, x) with t in LES time (t_offset + t_sim), y and z relative to
        the hub, x downstream of the rotor, and the scalar U0, TI0, R, Prated, zHub as
        length-1 coordinates.
        """
        p = self.planes[j]
        shape = (0, 3, len(p["z"]), len(p["y"]))
        uvw = np.array(self.uvw[j]) if self.uvw[j] else np.zeros(shape, np.float32)
        coords = {"t": np.asarray(self.t_sim[j]) + t_offset, "z": p["z"], "y": p["y"], "x": [p["x"]]}
        coords.update({k: [meta[k]] for k in ("U0", "TI0", "R", "Prated", "zHub")})
        dims = ("t", "z", "y", "x")
        return xr.Dataset({c: (dims, uvw[:, i, :, :, None]) for i, c in enumerate("UVW")}, coords=coords,
                          attrs=dict(source="Dynamiks DWM (dwm_meandering_centre.py), wakes included",
                                     t_sim_start=float(self.t_sim[j][0]) if self.t_sim[j] else np.nan))

    def mean_deficit(self, j):
        """DWM mean deficit U_free - U_wake (z, y) on plane j."""
        p = self.planes[j]
        d = ((self.sum_free[j] - self.sum_wake[j]) / self.n[j] if self.n[j]
             else np.full(self.sum_wake[j].shape, np.nan))
        return xr.DataArray(d, dims=("z", "y"), coords={"z": p["z"], "y": p["y"]})


def fit_profile(profile, dim, R):
    """Gaussian fit of a deficit profile: (A, mu, sigma, R2), NaN if the fit fails."""
    s, d = profile[dim].values, profile.values
    ok = np.isfinite(d)
    try:
        popt, _ = curve_fit(gaussian, s[ok], d[ok], p0=[np.nanmax(d), 0, R])
    except (RuntimeError, ValueError):
        return (np.nan,) * 4
    res = d[ok] - gaussian(s[ok], *popt)
    r2 = 1 - np.sum(res ** 2) / np.sum((d[ok] - d[ok].mean()) ** 2)
    return (*popt, r2)


def plot_deficit_profiles(dwm, les, R, x_d):
    """Horizontal and vertical mean deficit profiles with Gaussian fits, DWM next to LES.

    Returns the figure and {source: {dim: (A, mu, sigma, R2)}}.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    sources = [("DWM", COLOR_DWM, dwm)] + ([("LES", COLOR_LES, les)] if les is not None else [])
    fits, d_max = {}, FIT_YLIM[1]
    for ax, (dim, other, name) in zip(axes, [("y", "z", "Horizontal"), ("z", "y", "Vertical")]):
        for src, color, field in sources:
            # Centre line through the hub, linearly interpolated to exactly 0 (as in sigma_fix_fit.py)
            profile = field.interp({other: 0})
            A, mu, sigma, r2 = fits.setdefault(src, {})[dim] = fit_profile(profile, dim, R)
            s = profile[dim].values
            d_max = max(d_max, 1.05 * np.nanmax(profile.values), 1.05 * np.nan_to_num(A))
            ax.plot(s, profile.values, "o", ms=3, color=color, alpha=0.6)
            if np.isfinite(A):
                s_fine = np.linspace(s.min(), s.max(), 500)
                ax.plot(s_fine, gaussian(s_fine, A, mu, sigma), color=color, lw=2,
                        label=fr"{src}: $A$={A:.2f} m/s, $\mu$={mu:.1f} m, $\sigma$={sigma:.1f} m ($R^2$={r2:.2f})")
        ax.axvspan(-R, R, color="grey", alpha=0.15)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel(f"{dim} [m]")
        ax.set_title(f"{name} profile ({other} = 0)", fontsize=10)
        # Legend below the axes so it does not cover the data
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
        ax.grid(alpha=0.3)
    # Fixed range of sigma_fix_fit.py, extended upwards if a deficit exceeds it
    axes[0].set_ylim(FIT_YLIM[0], d_max)
    axes[0].set_ylabel(r"$\overline{U}_{free} - \overline{U}_{wake}$ [m/s]")
    fig.suptitle(f"Time-averaged wake deficit at {x_d:g}D (grey: rotor)")
    fig.tight_layout()
    return fig, fits


def les_frame(les, t, dt):
    """LES u at time t, or None if the record has no frame within dt/2."""
    if les is None:
        return None
    i = int(np.abs(les.t.values - t).argmin())
    return les.isel(t=i).values if abs(les.t.values[i] - t) <= dt / 2 else None


def les_centre_at(les_c, t, dt):
    """LES wake centre (y, z) [m] at time t, or (nan, nan) if none within dt/2."""
    if les_c is None or len(les_c[0]) == 0:
        return np.nan, np.nan
    i = int(np.abs(les_c[0] - t).argmin())
    return (les_c[1][i], les_c[2][i]) if abs(les_c[0][i] - t) <= dt / 2 else (np.nan, np.nan)


def save_comparison_gif(plane, dwm_frames, t_les, dt, R, path, fps, dpi, centres=None):
    """GIF of DWM u next to LES u at the same LES time for one plane.

    centres (y-z planes only), if given, is (dwm_yz, les_c): dwm_yz the DWM wake centre
    (n_frames, 2) [m], NaN where invalid, and les_c the LES (t, yc, zc) [m] or None. Each
    is marked in its own panel.
    """
    les = plane["les"]
    # Shared colour limits from the DWM frames and (a sample of) the matching LES frames
    sample = [f for f in (les_frame(les, t, dt) for t in t_les[::max(1, len(t_les) // 50)]) if f is not None]
    vmin, vmax = np.nanpercentile(np.concatenate([np.ravel(dwm_frames)] + [f.ravel() for f in sample]), [1, 99])

    yz = plane["kind"] == "yz"
    # Constrained layout keeps each panel's axis labels clear of its neighbour and the colour bar
    fig, axes = (plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained") if yz
                 else plt.subplots(2, 1, figsize=(10, 6.5), layout="constrained"))
    xlab, ylab = ("y [m]", "z [m]") if yz else ("x [m]", "y [m]")
    blank = np.full(dwm_frames[0].shape, np.nan)
    meshes, notes = [], []
    for ax, name in zip(axes, ["DWM (Dynamiks)", "LES"]):
        m = ax.pcolormesh(plane["cols"], plane["rows"], blank, cmap="viridis", vmin=vmin, vmax=vmax,
                          shading="auto")
        if yz:
            ax.add_patch(plt.Circle((0, 0), R, fill=False, color="white", ls="--", lw=1))
        else:
            ax.plot([0, 0], [-R, R], color="white", lw=2)
        ax.set_aspect("equal")
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_title(name)
        meshes.append(m)
        notes.append(ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center"))
    fig.colorbar(meshes[0], ax=axes, label="u [m/s]")
    title = fig.suptitle("")
    markers = []
    if centres is not None and yz:
        # Same style as the wake-centre animation in notebooks/wake_centre_analysis.ipynb
        markers = [ax.plot([], [], marker="x", color="red", markersize=12, markeredgewidth=2.5,
                           linestyle="none", label="wake centre")[0] for ax in axes]
        #axes[0].legend(loc="upper right", fontsize=8, framealpha=0.5)

    def update(i):
        meshes[0].set_array(dwm_frames[i].ravel())
        f = les_frame(les, t_les[i], dt)
        meshes[1].set_array((blank if f is None else f).ravel())
        notes[1].set_text("no LES data at this time" if f is None else "")
        title.set_text(f"u, {plane['title']}, LES time t = {t_les[i]:.1f} s")
        if markers:
            dwm_yz, les_c = centres
            for mk, (cy, cz) in zip(markers, [dwm_yz[i], les_centre_at(les_c, t_les[i], dt)]):
                mk.set_data([cy], [cz])
        return meshes + notes + markers + [title]

    anim = FuncAnimation(fig, update, frames=len(dwm_frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    n_les = sum(les_frame(les, t, dt) is not None for t in t_les)
    print(f"Saved {path} ({len(dwm_frames)} frames, LES data in {n_les})")


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    uvw, meta = load_inflow(args.free, args.t_start, args.t_end)
    U0, dt, N, R = meta["U0"], meta["dt"], len(meta["t"]), meta["R"]

    wt = PyWakeWindTurbines(x=[0], y=[0], windTurbine=IEA_22MW_280_RWT())
    D, hub_height = wt.diameter()[0], wt.hub_height()[0]
    if not np.isclose(D, 2 * R):
        warnings.warn(f"Turbine diameter {D} m differs from the LES rotor diameter {2 * R} m")
    if not np.isclose(hub_height, meta["zHub"]):
        warnings.warn(f"Turbine hub height {hub_height} m differs from the LES hub height {meta['zHub']} m")

    x_d = np.sort(np.asarray(args.x_d, dtype=float))
    x_targets = x_d * D
    time_offset = args.time_offset if args.time_offset is not None else (0.0 - meta["x_plane"]) / U0

    motion = particle_motion_model(args, U0, D)
    u_x = U0  # particle x speed for the validity window (exact for --x-speed global)
    if args.x_speed != "global":
        warnings.warn("x speed is not 'global': the validity window assumes particles travel at U0")

    t_run = x_targets.max() / u_x + (N - 1) * dt
    n_steps = int(np.ceil(t_run / dt))
    record_s = (N - 1) * dt
    if record_s < x_targets.max() / u_x:
        print(f"WARNING: the inflow record ({record_s:.0f} s) is shorter than the travel time to "
              f"{x_d.max():g}D ({x_targets.max() / u_x:.0f} s). The model output only covers "
              f"{record_s:.0f} s per distance, and LES overlays will not overlap in time.")

    print(f"Inflow: {args.free.name}, t = {meta['t'][0]:g}-{meta['t'][-1]:g} s, dt = {dt:g} s, "
          f"U0 = {U0} m/s, plane at x = {meta['x_plane']:g} m")
    print(f"Time offset = {time_offset:.1f} s; running {n_steps} steps")

    dt_p = args.d_particle * D / u_x
    recorder = None
    if args.animate:
        # Frames: valid window at the largest distance (as for its wake centre), optionally
        # shortened to --anim-duration, every --anim-stride step. Step k ends at t_sim=(k+1)dt.
        t_sim_all = (np.arange(n_steps) + 1) * dt
        steps = np.where(valid_release(t_sim_all, x_targets.max(), u_x, args.spin_up, dt_p, record_s))[0]
        if args.anim_duration is not None and len(steps):
            steps = steps[t_sim_all[steps] <= t_sim_all[steps[0]] + args.anim_duration + 1e-6]
        steps = steps[::args.anim_stride]
        if len(steps) == 0:
            raise SystemExit("No animation frames in the valid window")
        if record_s < x_targets.max() / u_x:
            print("WARNING: near the rotor the x-y animation shows inflow from the repeated box, "
                  "because the record is shorter than the travel time to the last distance.")
        planes = animation_planes(args, meta, x_d, D, hub_height)
        recorder = FlowRecorder(planes, steps)
        print(f"Animation: {len(steps)} frames of {', '.join(p['name'] for p in planes)}")

    # Mean deficit: DWM u with and without wakes on the y-z planes, summed over the valid window
    deficit = DeficitAccumulator(deficit_planes(args, meta, x_d, D, hub_height), u_x, args.spin_up, dt_p, record_s)
    callbacks = [deficit] + ([recorder] if recorder is not None else [])

    def on_step(fs, k):
        for cb in callbacks:
            cb(fs, k)

    site = build_site(uvw, meta, hub_height, args.fluctuations_only)
    added_turbulence = SynchronizedAutoScalingIsotropicMannTurbulence() if args.added_turbulence == "mann" else None
    deficit_gen = deficit_generator(args.viscosity, args.k1, args.k2)
    print(f"Deficit: Ainslie, {args.viscosity} eddy viscosity "
          f"({deficit_gen.viscosity_model.kwargs}), {type(deficit_gen.boundaryConditionModel).__name__} "
          f"boundary condition; temporal filter {args.temporal_filter}")
    t_sim, yz = run_dwm(site, wt, x_targets, n_steps, dt, motion, args.d_particle, on_step=on_step,
                        added_turbulence=added_turbulence, deficit=deficit_gen)

    # Mask samples interpolated from particles not released during the record (after
    # spin-up); the margin dt_p keeps both neighbouring particles inside the record.
    valid = valid_release(t_sim[:, None], x_targets[None, :], u_x, args.spin_up, dt_p, record_s)
    yc_particle = np.where(valid, yz[:, 0], np.nan)
    zc_particle = np.where(valid, yz[:, 1] - hub_height, np.nan)
    t_les = meta["t"][0] + time_offset + t_sim

    # Wake centre from the DWM u planes with the LES method (sigma_meandering.wake_centre).
    # The planes were recorded at exactly the valid steps of each distance.
    yc, zc = np.full(valid.shape, np.nan), np.full(valid.shape, np.nan)
    for j in range(len(x_d)):
        c = deficit.wake_centres(j, R)
        if len(c) != valid[:, j].sum():
            raise RuntimeError(f"{len(c)} recorded planes but {valid[:, j].sum()} valid steps at {x_d[j]:g}D")
        yc[valid[:, j], j], zc[valid[:, j], j] = c[:, 0] * R, c[:, 1] * R

    out = xr.Dataset(
        {"yc": (("t", "x_D"), yc, {"units": "m", "long_name": "wake centre y (wake_centre method)"}),
         "zc": (("t", "x_D"), zc, {"units": "m", "long_name": "wake centre z relative to hub (wake_centre method)"}),
         "yc_R": (("t", "x_D"), yc / R, {"units": "R"}),
         "zc_R": (("t", "x_D"), zc / R, {"units": "R"}),
         "yc_particle": (("t", "x_D"), yc_particle, {"units": "m", "long_name": "particle path y"}),
         "zc_particle": (("t", "x_D"), zc_particle, {"units": "m", "long_name": "particle path z relative to hub"})},
        coords={"t": ("t", t_les, {"units": "s", "long_name": "LES time"}),
                "x_D": ("x_D", x_d, {"units": "D"}),
                "t_sim": ("t", t_sim, {"units": "s", "long_name": "Dynamiks time"})},
        attrs=dict(inflow=str(args.free), time_offset_s=time_offset, U0=U0, R=R, D=D,
                   x_speed=args.x_speed, temporal_filter=args.temporal_filter,
                   spatial_filter=args.spatial_filter, fluctuations_only=int(args.fluctuations_only),
                   spin_up_s=args.spin_up, d_particle=args.d_particle,
                   added_turbulence=args.added_turbulence,
                   deficit="jDWMAinslieGenerator", viscosity=args.viscosity,
                   viscosity_coefficients=str(deficit_gen.viscosity_model.kwargs),
                   boundary_condition=type(deficit_gen.boundaryConditionModel).__name__,
                   turbine="IEA_22MW_280_RWT",
                   centre_method="sigma_meandering.wake_centre on DWM u, U0(z) = mean DWM u without wakes"))
    nc_path = args.out_dir / "dwm_wake_centre.nc"
    out.to_netcdf(nc_path)
    print(f"Saved {nc_path}")

    les_by_xd = {}
    for j, xd in enumerate(x_d):
        m = valid[:, j]
        les = les_by_xd[xd] = les_centres(args.les_dir, xd, args.free, R)
        mu_y, sd_y = gauss_stats(yc[m, j] / R)
        mu_z, sd_z = gauss_stats(zc[m, j] / R)
        print(f"{xd:g}D  DWM: Yc/R mu={mu_y:.3f} sigma={sd_y:.3f} | Zc/R mu={mu_z:.3f} sigma={sd_z:.3f} "
              f"({m.sum()} samples)")
        if les is not None:
            ly, lz = gauss_stats(les[1]), gauss_stats(les[2])
            print(f"{xd:g}D  LES: Yc/R mu={ly[0]:.3f} sigma={ly[1]:.3f} | Zc/R mu={lz[0]:.3f} sigma={lz[1]:.3f} "
                  f"({len(les[0])} samples)")
        tag = f"{int(round(xd)):02d}D"
        for name, fig in [("timeseries", plot_timeseries(t_les[m], yc[m, j] / R, zc[m, j] / R, les, xd)),
                          ("histogram", plot_histograms(yc[m, j] / R, zc[m, j] / R, les, xd))]:
            fig.savefig(args.out_dir / f"dwm_wake_centre_{name}_{tag}.png", dpi=args.dpi)
            if not args.show:
                plt.close(fig)

        fig, fits = plot_deficit_profiles(deficit.mean_deficit(j), deficit.planes[j]["les"], R, xd)
        for src, f in fits.items():
            print(f"{xd:g}D  {src} mean deficit fit: "
                  + " | ".join(f"{dim}: A={A:.3f} m/s mu={mu:.2f} m sigma={sigma:.2f} m = {sigma / D:.3f}D R2={r2:.3f}"
                               for dim, (A, mu, sigma, r2) in f.items())
                  + (f" ({deficit.n[j]} samples)" if src == "DWM" else ""))
        fig.savefig(args.out_dir / f"dwm_mean_deficit_profiles_{tag}.png", dpi=args.dpi)
        if not args.show:
            plt.close(fig)

        # DWM flow in the LES file layout, and its time-averaged U map
        ds_dwm = deficit.flow_dataset(j, meta["t"][0] + time_offset, meta)
        flow_path = args.out_dir / f"dwm_Flowpos_{tag}.nc"
        ds_dwm.to_netcdf(flow_path)
        print(f"Saved {flow_path} ({ds_dwm.sizes['t']} time steps)")
        if ds_dwm.sizes["t"]:
            fig = plot_plane(ds_dwm["U"].mean("t").squeeze("x"), ds_dwm, R, r"$\overline{U}$ [m/s]",
                             "viridis", "Time-averaged U (DWM)", U_LIM)
            fig.savefig(args.out_dir / f"dwm_U_mean_{tag}.png", dpi=args.dpi, bbox_inches="tight")
            if not args.show:
                plt.close(fig)

    if recorder is not None:
        t_les_frames = meta["t"][0] + time_offset + np.array(recorder.t_sim)
        k = np.array(recorder.k)
        for plane, frames in zip(recorder.planes, recorder.frames):
            centres = None
            if args.anim_centre and plane["kind"] == "yz":
                j = int(np.argmin(np.abs(x_d - plane["x_d"])))
                les = les_by_xd[x_d[j]]
                les_m = None if les is None else (les[0], les[1] * R, les[2] * R)  # [R] -> [m]
                centres = (np.column_stack([yc[k, j], zc[k, j]]), les_m)
            save_comparison_gif(plane, np.array(frames), t_les_frames, dt, R,
                                args.out_dir / f"dwm_vs_les_u_{plane['name']}.gif",
                                args.anim_fps, args.anim_dpi, centres=centres)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
