from pathlib import Path
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, pathpatch_2d_to_3d


if __name__ == "__main__":
    fn_les = r"..\data\test_les_data\Flowpos_05D.nc"

    ds_les = xr.open_dataset(fn_les)

    t_start = 1000
    t_end = 4600

    U_t = ds_les["U"].sel(t=slice(t_start, t_end), method="nearest").squeeze("x")
    R = ds_les["R"].item()

    profile = U_t.mean(dim="t").mean(dim="y").values

    plt.figure(figsize=(6, 4))
    plt.plot(profile, ds_les["z"].values, label="Inflow velocity profile")
    plt.xlabel("Velocity (m/s)")
    plt.ylabel("Height (m)")
    plt.title("Inflow Velocity Profile")
    plt.legend()
    plt.grid(True)
    plt.show()

