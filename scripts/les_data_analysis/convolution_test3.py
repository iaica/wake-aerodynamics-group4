import numpy as np
import xarray as xr
import sys
from pathlib import Path
from matplotlib import pyplot as plt
from scipy import stats

# --- Paths relative to THIS file, not to the terminal ----------------------------
HERE = Path(__file__).resolve().parent     # .../wake-aerodynamics-group4/scripts/les_data_analysis
ROOT = HERE.parents[1]                     # .../wake-aerodynamics-group4
# DATA = ROOT / "data" / "test_les_data"

sys.path.insert(0, str(ROOT))              # so that "scripts.les_data_analysis..." can be found
from scripts.les_data_analysis.sigma_meandering import wake_centre

# # --- 0. Load the data -------------------------------------------------------
# ds_les = xr.open_dataset(DATA / "Flowpos_10D.nc")
# ds_up  = xr.open_dataset(DATA / "Flowpos_n2D.nc")
# R = ds_les["R"].item() 

# # --- Time interval for the analysis -----------------------------------------
# t_start, t_end = 1000, 1060            # seconds; later: use the full record

# # --- Wake plane: time range, fixed axis order --------------------------------
# U_da = (ds_les["U"]
#         .squeeze("x", drop=True)
#         .sel(t=slice(t_start, t_end))
#         .transpose("t", "z", "y"))      # xarray, shape (nt, nz, ny)

# y = U_da["y"].values                   # (ny,)
# z = U_da["z"].values                   # (nz,)
# t = U_da["t"].values                   # (nt,)

# y_R = y / R      # lateral coordinate in R, relative to the hub
# z_R = z / R      # vertical coordinate in R, relative to the hub

# U_up = ds_up["U"].squeeze("x", drop=True)

# # Time-averaged, laterally averaged vertical profile U0(z)
# U0_z = U_up.mean(dim=("t", "y"))

# # Put it on exactly the same z-points as the wake plane
# U0_z = U0_z.interp(z=U_da.z)

# # Shape (nz, 1) so it broadcasts over y in wake_centre
# U0_prof = U0_z.values[:, None]

# # --- Wake centres, frame by frame -------------------------------------------------
# # Create meshgrid for y and z coordinates
# yg, zg = np.meshgrid(y, U0_z.z)
# centres = np.array([wake_centre(yg, zg, U_da.isel(t=i).values, U0_prof, R=R, half_width_y=5.0) for i in range(U_da.sizes["t"])])
# Yc, Zc = centres[:, 0], centres[:, 1]

# # --- To numpy ---------------------------------------------------------------------
# U  = U_da.values                       # (nt, nz, ny)
# U0 = U0_z.values                       # (nz,)

# # --- 1a. Hub-height row ------------------------------------------------------------
# iz_hub = np.argmin(np.abs(z - 0.0))    # change 0.0 if z is measured from the ground
# U_hub  = U[:, iz_hub, :]               # (nt, ny)
# U0_hub = U0[iz_hub]                    # one number

# # --- 1b. Deficit -------------------------------------------------------------------
# dU = U0_hub - U_hub                    # (nt, ny)
# print("dU:", dU.shape, "  Yc:", Yc.shape, "  Zc:", Zc.shape)

# # --- 1c. Keep only frames with a valid centre ----------------------------------------
# ok = np.isfinite(Yc)
# dU = dU[ok]
# Yc = Yc[ok]
# Zc = Zc[ok]

# print("y_R range:", y_R.min(), y_R.max())
# print("peak of mean deficit at y_R =", y_R[np.argmax(dU.mean(axis=0))])

# # --- Checks ---------------------------------------------------------------------------
# print(dU.shape, Yc.shape)
# print(ok.sum(), "of", len(ok), "frames kept")
# print("y :", y.min(), y.max())
# print("Yc:", np.nanmin(Yc), np.nanmax(Yc))
# print("z at hub:", z[iz_hub], "  U0 at hub:", U0_hub)

# # --- Time-averaged deficit ------------------------------------------------------------
# dU_fix = dU.mean(axis=0)        # average over time -> shape (ny,)
# print("dU_fix:", dU_fix.shape, "  max deficit:", dU_fix.max(), "m/s")

# # --- Plot the time-averaged deficit ---------------------------------------------------
# fig, ax = plt.subplots(figsize=(7, 4))
# for i in [0, 20, 40]:                                   # three instantaneous profiles
#     ax.plot(y_R, dU[i], color="0.7", lw=1)
# ax.plot(y_R, dU_fix, color="k", lw=2, label="fixed-frame mean")                 # time-averaged profile
# ax.set(xlabel="y / R", ylabel="ΔU [m/s]", title="Step 2: fixed-frame wake (hub height)")
# ax.legend()
# plt.show()

# # --- 3. Re-centre ONE profile ---------------------------------------------------
# i = 20                                   # pick any frame

# dU_i_mov = np.interp(y_R + Yc[i],        # where we look in the original profile
#                      y_R,                # original grid
#                      dU[i],              # original profile of frame i
#                      left=np.nan, right=np.nan)   # outside the grid: unknown -> NaN

# print("Yc of this frame:", Yc[i], "R")

# fig, ax = plt.subplots(figsize=(7, 4))
# ax.plot(y_R, dU[i],     color="0.5", lw=1.5, label=f"original (fixed frame), Yc = {Yc[i]:.2f}R")
# ax.plot(y_R, dU_i_mov,  color="C0",  lw=2,   label="re-centred (moving frame)")
# ax.axvline(Yc[i], color="0.5", ls=":")
# ax.axvline(0,     color="C0",  ls=":")
# ax.set(xlabel="y / R   (moving frame: y' / R)", ylabel="ΔU [m/s]", title=f"Step 3: re-centring frame {i}")
# ax.legend()
# plt.show()

# # --- 4. Moving-frame mean wake ------------------------------------------------
# N = len(Yc)
# dU_mov_all = np.empty_like(dU)              # (N, ny), one re-centred profile per frame

# for i in range(N):
#     dU_mov_all[i] = np.interp(y_R + Yc[i], y_R, dU[i],
#                               left=np.nan, right=np.nan)

# dU_mov = np.nanmean(dU_mov_all, axis=0)     # average over frames -> (ny,)

# # --- Plot the moving-frame mean wake ------------------------------------------------
# fig, ax = plt.subplots(figsize=(7, 4))
# ax.plot(y_R, dU_fix, color="k",  lw=2, label="fixed frame (step 2)")
# ax.plot(y_R, dU_mov, color="C0", lw=2, label="moving frame (step 4)")
# ax.set(xlabel="y / R   (moving frame: y' / R)", ylabel="ΔU [m/s]",
#        title="Step 4: fixed vs moving frame")
# ax.legend()
# plt.show()

# print("peak deficit  fixed :", np.nanmax(dU_fix), "m/s")
# print("peak deficit  moving:", np.nanmax(dU_mov), "m/s")


# dy = y_R[1] - y_R[0]
# print("dy =", dy, "R   variation in spacing:", np.ptp(np.diff(y_R)))

# # --- 5. Probability distribution of the wake centre --------------------------
# n = int(np.ceil(np.max(np.abs(Yc)) / dy)) + 1     # how many bins needed on each side
# eta = np.arange(-n, n + 1) * dy                   # bin centres: ..., -dy, 0, dy, ...
# edges = np.append(eta - dy / 2, eta[-1] + dy / 2) # bin edges, halfway between centres

# counts, _ = np.histogram(Yc, bins=edges)          # how many frames fall in each bin
# p_eta = counts / (counts.sum() * dy)              # normalise -> probability density

# print("number of bins:", len(eta))
# print("integral of p :", np.sum(p_eta) * dy)      # must be 1
# print("mean  of Yc   :", Yc.mean(), "R")
# print("std   of Yc   :", Yc.std(), "R")

# fig, ax = plt.subplots(figsize=(7, 4))
# ax.bar(eta, p_eta, width=dy, color="0.75", edgecolor="white", label="histogram of Yc")
# x = np.linspace(eta.min(), eta.max(), 200)
# ax.plot(x, stats.norm.pdf(x, Yc.mean(), Yc.std()), "k", lw=2, label="Gaussian, same mean & std")
# ax.set(xlabel="η / R", ylabel="p(η)  [1/R]", title=f"Step 5: wake-centre distribution (N = {len(Yc)})")
# ax.legend()
# plt.show()

# # --- 6a. Convolution with the histogram ---------------------------------------
# dU_mov_filled = np.nan_to_num(dU_mov, nan=0.0)   # convolve can't handle NaN
# weights = p_eta * dy                             # = fraction of frames per bin, sums to 1

# dU_pred = np.convolve(dU_mov_filled, weights, mode="same")   # (ny,)
# print("sum of weights:", weights.sum())          # must be 1

# # --- 6b. Convolution without bins -----------------------------------------------
# dU_pred_b = np.zeros_like(y_R)
# for i in range(N):
#     dU_pred_b += np.interp(y_R - Yc[i], y_R, dU_mov_filled)   # minus: shift back
# dU_pred_b /= N

# print("max difference 6a vs 6b:", np.max(np.abs(dU_pred - dU_pred_b)), "m/s")

# fig, ax = plt.subplots(figsize=(7, 4))
# ax.plot(y_R, dU_mov,    color="C0", lw=2,           label="moving frame (step 4)")
# ax.plot(y_R, dU_fix,    color="k",  lw=2,           label="fixed frame, LES (step 2)")
# ax.plot(y_R, dU_pred_b, color="C1", lw=2, ls="--",  label="prediction = moving * p(η)")
# ax.set(xlabel="y / R", ylabel="ΔU [m/s]", title="Step 6: predicted vs actual fixed-frame wake")
# ax.legend()
# plt.show()

def load_data(full_set=False, dist="10D"):
    """Load the LES data and return the wake plane and upstream plane as xarray datasets."""
    HERE = Path(__file__).resolve().parent  
    ROOT = HERE.parents[1]
    if full_set:
        DATA = f"/work3/emlh/IgnacioJoey/flowdata/Flowpos_{dist}D.nc"
        ds_les = xr.open_dataset(DATA)
    else:
        DATA = ROOT / "data" / "test_les_data"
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
    """Compute the wake deficit in the fixed frame in the horizontal plane at hub height."""
    # Find the wake velocity at hub height (z=0)
    iz_hub = np.argmin(np.abs(U_da.z.values - 0.0))
    U_hub = U_da.values[:, iz_hub, :]           # (nt, ny)
    # Get the inflow velocity at hub height
    U0_hub = U0_prof[iz_hub]                    # (single value)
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
    dU_mov = np.nanmean(dU_mov_all, axis=0)     # average over frames -> (ny,)
    return dU_mov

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

def save_statistics_to_csv():
    """Save the statistics of the wake centre distribution to a CSV file."""
    # This function would implement the logic to save the statistics to a CSV file.
    pass

if __name__ == "__main__":

    full_set = False
    dist = "10"

    # -------------- LOAD DATA -----------------------------------------------------------------
    ds_les, ds_up = load_data(full_set=False, dist=dist)

    # -------------- WAKE PLANE -----------------------------------------------------------------
    if full_set:
        t_start, t_end = 1000, 4600            # seconds; later: use the full record
    else:
        t_start, t_end = 1000, 1060            # seconds; later
    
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
    centres = np.array([wake_centre(yg, zg, U_da.isel(t=i).values, U0_prof, R=R, half_width_y=5.0) for i in range(U_da.sizes["t"])])
    Yc, Zc = centres[:, 0], centres[:, 1]

    # -------------- WAKE DEFICIT - FIXED FRAME ---------------------------------------------------
    # Compute the wake deficit in the fixed frame at hub height
    dU_fix, Yc_fix = wake_deficit_fixed_frame(U_da, U0_prof, Yc)

    # Time-averaged deficit
    dU_fix_avg = dU_fix.mean(axis=0)        # average over time -> shape (ny,)

    # -------------- WAKE DEFICIT - MOVING FRAME ---------------------------------------------------
    dU_mov = wake_deficit_moving_frame(dU_fix, Yc, y_R)

    # -------------- PROBABILITY DISTRIBUTION OF WAKE CENTRES ---------------------------------------------------
    eta, p_eta, dy = probability_distribution_of_wake_centres(Yc, y_R)

    # ------------- CONVOLUTION ---------------------------------------------------
    dU_pred = Convolution_with_histogram(dU_mov, p_eta, dy)






