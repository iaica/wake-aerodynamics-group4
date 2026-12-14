import numpy as np
import xarray as xr
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hipersim import MannTurbulenceField


from scripts.les_data_analysis.sigma_meandering import wake_centre
from scripts.les_data_analysis.sigma_moving_fit import moving_frame_mean, common_grid, wake_centres, load_frames, moving_frame_std
from scripts.les_data_analysis.sigma_fix_fit import load_aligned
from scripts.les_data_analysis.wake_added_turbulence import added_sigma

# root directory of the project
HERE = Path(__file__).resolve().parent     # .../wake-aerodynamics-group4/scripts/les_data_analysis
ROOT = HERE.parents[1]                     # .../wake-aerodynamics-group4

COMPONENTS = {"u": "U", "v": "V", "w": "W"}  # component label -> variable in the files

# Fixed colormap ranges, shared by all components, frames and downstream distances
SIGMA_LIM = (0.0, 2.0)       # sigma_free and sigma_wake [m/s]
SIGMA_ADD_LIM = (0.0, 2.0)   # sigma_add [m/s]

def load_les_data(full_set=False, dist="05"):
    """Load the LES data and return the wake plane and upstream plane as xarray datasets.

    full_set=True  -> full record on the DTU cluster (/work3), only works there
    full_set=False -> short test files in <repo>/data/test_les_data
    dist           -> downstream distance without the 'D', e.g. "05" or "10"
    """

    if full_set:
        DATA = Path("/work3/emlh/IgnacioJoey/flowdata")
    else:
        DATA = ROOT / "data" / "test_les_data"

    # Extract datasets from the LES data files 
    ds_les = xr.open_dataset(DATA / f"Flowpos_{dist}D.nc")     # downstream plane data
    ds_les_up = xr.open_dataset(DATA / f"Flowpos_n2D.nc")      # upstream plane data
    # print(ds_les_up)

    return ds_les, ds_les_up

def create_grid(ds_les, ds_les_up):
    """Create a grid for the LES data and return it as an xarray dataset.

    ds_les    -> downstream plane dataset
    ds_les_up -> upstream plane dataset
    """

    # Extract the grid coordinates from the LES datasets
    x = ds_les["x"].values
    y = ds_les["y"].values
    z = ds_les["z"].values

    # Create a meshgrid for the grid coordinates
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # Create an xarray dataset for the grid
    ds_grid = xr.Dataset(
        {
            "x": (["x", "y", "z"], X),
            "y": (["x", "y", "z"], Y),
            "z": (["x", "y", "z"], Z),
        }
    )

    return ds_grid

def animate_field(U, yc, zc, R, dist, interval=100):
    """Animate a DataArray U(t, z, y) with the rotor outline at (0, 0) and the wake centre.

    U       -> DataArray with dims (t, z, y)
    yc, zc  -> wake centre per time step [m], same length as U.t
    R       -> rotor radius [m]
    """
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

    # fixed rotor outline
    ax.add_patch(Circle((0.0, 0.0), R, fill=False, edgecolor="white",
                        linestyle="--", linewidth=1.5))

    # red cross at the wake centre
    (cross,) = ax.plot(yc[0], zc[0], "rx", markersize=10, markeredgewidth=2)

    def update(i):
        im.set_array(U.isel(t=i).values)
        cross.set_data([yc[i]], [zc[i]])
        ax.set_title(f"Reconstruced U at x = {dist}D, t = {U.t.values[i]:.1f} s")
        return [im, cross]

    ani = FuncAnimation(fig, update, frames=U.sizes["t"], interval=interval)

    return ani

def reconstruct_wake(deficit, U_free, yc, zc):
    """Place the moving-frame mean deficit on the meandering wake centre.

    deficit -> DataArray (z, y) on the relative grid (z_new, y_new) [m, relative to the wake centre]
    U_free  -> DataArray (t, z, y) or (z,) : background flow on the LES grid
    yc, zc  -> wake centre per time step [m], same length as U_free.t
    """
    t = U_free.t 
    yc = xr.DataArray(yc, dims="t", coords={"t": t})
    zc = xr.DataArray(zc, dims="t", coords={"t": t})

    # rename the relative axes so they can't be confused with the fixed LES axes
    d = deficit.rename({"y": "yp", "z": "zp"})

    # relative position of each LES point with respect to the wake centre, per time step
    yp = (U_free.y - yc).clip(float(d.yp.min()), float(d.yp.max()))
    zp = (U_free.z - zc).clip(float(d.zp.min()), float(d.zp.max()))

    # evaluate the deficit there; outside the MFoR domain there is no deficit
    du = d.interp(yp=yp, zp=zp, kwargs={"fill_value": 0.0})   # dims (t, y, z)
    du = du.drop_vars(["yp", "zp"], errors="ignore")

    return (U_free - du).transpose("t", "z", "y").rename("U_rec")

def taper_deficit(deficit, r1, r2):
    """Weight 1 for r < r1, cosine down to 0 between r1 and r2, 0 beyond r2."""
    r = np.sqrt(deficit.y**2 + deficit.z**2)
    w = xr.where(r < r1, 1.0,
         xr.where(r > r2, 0.0, 0.5 * (1 + np.cos(np.pi * (r - r1) / (r2 - r1)))))
    return (deficit * w).fillna(0.0)

from hipersim import MannTurbulenceField

def generate_unit_box(t, y, z, U_c, L, seed=1):
    """Isotropic Mann box (Gamma = 0) on the LES y-z grid, unit variance per component.

    Taylor: one box cell in x per time step, dx = U_c * dt.
    Returns {"u", "v", "w"}: DataArrays with dims (t, z, y) and the LES coordinates.
    """
    dt = float(np.diff(t).mean())
    dy, dz = float(np.diff(y).mean()), float(np.diff(z).mean())
    nx = int(2 ** np.ceil(np.log2(t.size)))          # power of 2 for the FFT, >= number of frames

    mtf = MannTurbulenceField.generate(alphaepsilon=1, L=L, Gamma=0,
                                       Nxyz=(nx, y.size, z.size),
                                       dxyz=(U_c * dt, dy, dz), seed=seed)
    box = {}
    for c, arr in zip("uvw", mtf.uvw):               # arr[x, y, z]
        arr = arr / arr.std()                        # unit variance over the whole box
        box[c] = xr.DataArray(arr[:t.size], dims=("t", "y", "z"),
                              coords={"t": t, "y": y, "z": z}).transpose("t", "z", "y")
    return box

def place_on_centre(field, like, yc, zc):
    """Evaluate a moving-frame field (z', y') at (y - yc(t), z - zc(t)) on the grid of `like` (t, z, y)."""
    t = like.t
    yc = xr.DataArray(yc, dims="t", coords={"t": t})
    zc = xr.DataArray(zc, dims="t", coords={"t": t})
    f = field.rename({"y": "yp", "z": "zp"})
    yp = (like.y - yc).clip(float(f.yp.min()), float(f.yp.max()))
    zp = (like.z - zc).clip(float(f.zp.min()), float(f.zp.max()))
    out = f.interp(yp=yp, zp=zp).drop_vars(["yp", "zp"], errors="ignore")
    return out.transpose("t", "z", "y")


def reconstruct_wake(deficit, U_free, yc, zc):
    return (U_free - place_on_centre(deficit, U_free, yc, zc)).rename("U_rec")

if __name__ == "__main__":
    # Set parameters for the reconstruction
    stride = 1
    dist = "05"
    fps = 10
    full_set = False 

    # Define time interval
    if full_set:
        t_start, t_end = 1000, 4600
    else:
        t_start, t_end = 1000, 1060

    # Load the LES data
    fr_les, fr_les_up = load_les_data(full_set=full_set, dist=dist)

    # Align datasets
    ds_les, ds_les_up = load_aligned(fr_les, fr_les_up, parse=False)

    # load wake and upstream planes
    R = ds_les["R"].item()
    U, U_up = load_frames(ds_les, ds_les_up, t_start, t_end, stride)
    print(f'time is: {U.sizes["t"]}')

    # Compute wake centres
    centres = wake_centres(U, U_up, R)
    valid = np.all(np.isfinite(centres), axis=1)
    U, U_up = U.isel(t=valid), U_up.isel(t=valid)
    centres = centres[valid]
    yc, zc = centres[:, 0] * R, centres[:, 1] * R

    # Create a common grid for moving frame velocity deficit
    y_new, z_new = common_grid(U.y.values, U.z.values, yc, zc)

    # Compute moving frame added turbulence
    ds_sel = ds_les.sel(t=U.t.values)  # for the plot titles (x position, time range)

    sigma_add, sigma_fix_les = {}, {}
    # loop over flow field components (u, v, w)
    for c, var in COMPONENTS.items():
        # Load streamwise velocity component
        if var == "U":
            f_wake, f_free = U, U_up
        # Load the other velocity components
        else:
            f_wake, f_free = load_frames(ds_les, ds_les_up, t_start, t_end,
                                         stride, var=var)
            f_wake, f_free = f_wake.sel(t=U.t.values), f_free.sel(t=U.t.values)

        s_wake = moving_frame_std(f_wake, yc, zc, y_new, z_new)
        s_free = moving_frame_std(f_free, yc, zc, y_new, z_new)

        sigma_add[c] = taper_deficit(added_sigma(s_wake, s_free), r1=2.0 * R, r2=3.0 * R)
        sigma_fix_les[c] = f_wake.std("t")   # for the comparison afterwards

        print(sigma_add["u"].dims, float(sigma_add["u"].max()))
        sigma_add["u"].plot()   # should be 0 at the edges, highest around the shear layer (r ≈ R)


    # Compute moving frame mean
    U_moving_mean = moving_frame_mean(U, yc, zc, y_new, z_new)
    U_moving_mean_free = moving_frame_mean(U_up, yc, zc, y_new, z_new)
    U_moving_deficit = U_moving_mean_free - U_moving_mean

    # Taper the deficit to avoid artifacts at the edges of the moving frame
    U_moving_deficit = taper_deficit(U_moving_deficit, r1=2.0 * R, r2=3.0 * R)

    # Reconstruct the wake on the original LES grid
    U_rec = reconstruct_wake(U_moving_deficit, U_up, yc, zc)

    # Compute the mean velocity in the moving frame
    r = np.sqrt(U_moving_mean.y**2 + U_moving_mean.z**2)
    U_c = float(U_moving_mean.where(r < R).mean())

    # Generate the Isotropic Mann box for the added turbulence
    # L = D/16, the Dynamiks default (AutoScalingIsotropicMannTurbulence)
    box = generate_unit_box(U_rec.t.values, U_rec.y.values, U_rec.z.values, U_c=U_c, L=2 * R / 16)

    # Place the moving-frame std on the meandering wake centre
    env_u = place_on_centre(sigma_add["u"], U_up, yc, zc)
    U_rec, env_u, u_box = xr.align(U_rec, env_u, box["u"], join="exact")  # raises if the grids differ

    # Add the added turbulence to the reconstructed wake
    U_rec_turb = (U_rec + env_u * u_box).rename("U_rec_turb")

    # animate the moving frame mean
    anim = animate_field(U_rec_turb, yc, zc, R, dist)

    # Save the animation
    fn_gif = ROOT / "plots" / "reconstruction" / f"reconstructed_flow_{dist}D_fullset={full_set}.gif"
    anim.save(fn_gif, writer=PillowWriter(fps=fps), dpi=80)

    plt.show()

    # Create the grid for the LES data
    # ds_grid = create_grid(ds_les, ds_les_up)

    # Print the grid dataset
    # print(ds_grid)