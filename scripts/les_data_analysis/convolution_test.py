"""
convolution_test.py
===================
Direct (non-Gaussian) test of the DWM passive-tracer assumption
(SpecialCourse_DeconstructedDWM, section 4).

Passive tracer:   D_i(y, z) = D_mov(y - Yc_i, z - Zc_i)        for every frame i
Fixed-frame mean: D_fix     = mean_i D_i
Prediction:       D_pred    = D_mov * p(eta)
                            = mean_j D_mov(y - Yc_j, z - Zc_j)   (empirical p, no binning/KDE)

Convolving with the empirical PDF of the N detected centres is the same as
averaging the moving-frame mean shifted by every detected displacement.
That avoids bin-width or KDE choices and automatically uses the *joint*
p(eta_y, eta_z), not p(eta_y) * p(eta_z).

Conventions
-----------
* D has shape (nt, nz, ny), the same as U.transpose("t", "z", "y").
* y, z are 1-D, strictly ascending, and in the SAME units and origin as Yc, Zc
  (e.g. relative to the hub, in R).
* Yc, Zc are the wake centres from wake_centre(); NaN = failed detection.
* Use the deficit (not U) and do not clip it: in sheared inflow, re-centring U
  in z would shift the shear profile along with the wake.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def deficit(U, U0_z, normalised=True):
    """Deficit from U (nt, nz, ny) and the undisturbed profile U0_z (nz,)."""
    U0 = np.asarray(U0_z)[None, :, None]
    return 1.0 - U / U0 if normalised else U0 - U


class _Shifter:
    """Evaluate a field on (z, y) at shifted points (z + dz, y + dy); NaN outside the grid."""

    def __init__(self, y, z):
        self.y, self.z = np.asarray(y), np.asarray(z)
        Z, Y = np.meshgrid(self.z, self.y, indexing="ij")
        self.Z, self.Y = Z, Y

    def __call__(self, field, dy, dz):
        f = RegularGridInterpolator((self.z, self.y), field, method="linear",
                                    bounds_error=False, fill_value=np.nan)
        pts = np.column_stack([(self.Z + dz).ravel(), (self.Y + dy).ravel()])
        return f(pts).reshape(field.shape)


def moving_frame_mean(D, y, z, Yc, Zc):
    """Re-centre every frame on its wake centre and average.

    Returns mean, std (spread of the re-centred frames = non-uniqueness of the
    moving-frame wake) and count (number of frames valid at each point).
    """
    sh = _Shifter(y, z)
    s = np.zeros(D.shape[1:]); s2 = np.zeros_like(s); n = np.zeros_like(s)
    for Di, yc, zc in zip(D, Yc, Zc):
        Dm = sh(Di, yc, zc)                      # D_mov,i(y', z') = D_i(y' + Yc, z' + Zc)
        ok = np.isfinite(Dm)
        s[ok] += Dm[ok]; s2[ok] += Dm[ok] ** 2; n[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
    return mean, std, n


def predict_fixed(D_mov, y, z, Yc, Zc):
    """Convolution D_mov * p_LES, with p_LES the empirical PDF of (Yc, Zc)."""
    sh = _Shifter(y, z)
    s = np.zeros_like(D_mov); n = np.zeros_like(D_mov)
    for yc, zc in zip(Yc, Zc):
        Dp = sh(D_mov, -yc, -zc)                 # D_mov(y - Yc_j, z - Zc_j)
        ok = np.isfinite(Dp)
        s[ok] += Dp[ok]; n[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / n, n


def roundtrip_fixed(D, y, z, Yc, Zc):
    """Method noise floor: re-centre each frame, shift it back by its OWN centre, average.

    Analytically this equals D_fix; any difference is interpolation/edge error.
    The convolution-test error should be compared against this floor.
    """
    sh = _Shifter(y, z)
    s = np.zeros(D.shape[1:]); n = np.zeros_like(s)
    for Di, yc, zc in zip(D, Yc, Zc):
        Dr = sh(sh(Di, yc, zc), -yc, -zc)
        ok = np.isfinite(Dr)
        s[ok] += Dr[ok]; n[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / n, n


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------
def _rms(a, mask):
    return np.sqrt(np.mean(a[mask] ** 2))


def compare(D_fix, D_pred, D_mov, D_rt, mask, y, z):
    """Error metrics on the common valid region `mask`.

    eps = RMS(pred - fix) / RMS(mov - fix)
        0 -> convolution reproduces the fixed-frame wake perfectly
        1 -> convolution is no better than ignoring meandering entirely
    """
    iz0, iy0 = np.argmin(np.abs(z)), np.argmin(np.abs(y))   # hub-height row / centre column
    err = D_pred - D_fix
    out = {
        "eps": _rms(err, mask) / _rms(D_mov - D_fix, mask),
        "eps_floor": _rms(D_rt - D_fix, mask) / _rms(D_mov - D_fix, mask),
        "rmse_over_peak": _rms(err, mask) / np.nanmax(np.where(mask, D_fix, np.nan)),
        "peak_fix": np.nanmax(np.where(mask, D_fix, np.nan)),
        "peak_pred": np.nanmax(np.where(mask, D_pred, np.nan)),
        "peak_mov": np.nanmax(np.where(mask, D_mov, np.nan)),
        # 1-D profiles for plotting
        "y_profile": {k: v[iz0, :] for k, v in
                      dict(fix=D_fix, pred=D_pred, mov=D_mov).items()},
        "z_profile": {k: v[:, iy0] for k, v in
                      dict(fix=D_fix, pred=D_pred, mov=D_mov).items()},
    }
    return out


# ----------------------------------------------------------------------------
# Full test
# ----------------------------------------------------------------------------
def run_convolution_test(D, y, z, Yc, Zc, box=None, min_frac=1.0):
    """Run the whole test.

    D        : (nt, nz, ny) deficit
    Yc, Zc   : (nt,) wake centres, NaN for failed detections
    box      : (ymin, ymax, zmin, zmax) comparison region; None = whole grid
    min_frac : a point is valid if at least this fraction of frames covered it
               (1.0 = strict; avoids biased means at edges / near the ground)
    """
    D, y, z = np.asarray(D), np.asarray(y), np.asarray(z)
    Yc, Zc = np.asarray(Yc), np.asarray(Zc)

    # Same frames for EVERYTHING: fixed mean, moving mean and p(eta)
    keep = np.isfinite(Yc) & np.isfinite(Zc)
    D, Yc, Zc = D[keep], Yc[keep], Zc[keep]
    N = keep.sum()

    D_fix = D.mean(axis=0)
    D_mov, D_mov_std, n_mov = moving_frame_mean(D, y, z, Yc, Zc)
    D_mov = np.where(n_mov >= min_frac * N, D_mov, np.nan)   # don't convolve biased edges
    D_pred, n_pred = predict_fixed(D_mov, y, z, Yc, Zc)
    D_rt, n_rt = roundtrip_fixed(D, y, z, Yc, Zc)

    mask = (n_pred >= min_frac * N) & (n_rt >= min_frac * N) & np.isfinite(D_mov)
    if box is not None:
        Z, Y = np.meshgrid(z, y, indexing="ij")
        mask &= (Y >= box[0]) & (Y <= box[1]) & (Z >= box[2]) & (Z <= box[3])

    res = compare(D_fix, D_pred, D_mov, D_rt, mask, y, z)
    res.update(N=N, n_dropped=(~keep).sum(), mask=mask,
               D_fix=D_fix, D_mov=D_mov, D_mov_std=D_mov_std, D_pred=D_pred, D_rt=D_rt)
    return res


def plot_result(res, y, z, title=""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, ls in [("fix", "-k"), ("pred", "--r"), ("mov", ":b")]:
        ax[0].plot(y, res["y_profile"][k], ls, label=k)
        ax[1].plot(res["z_profile"][k], z, ls, label=k)
    ax[0].set(xlabel="y", ylabel="deficit", title="hub-height row")
    ax[1].set(xlabel="deficit", ylabel="z", title="centre column")
    ax[0].legend()
    err = np.where(res["mask"], res["D_pred"] - res["D_fix"], np.nan)
    v = np.nanmax(np.abs(err))
    pc = ax[2].pcolormesh(y, z, err, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
    fig.colorbar(pc, ax=ax[2], label="pred - fix")
    ax[2].set(xlabel="y", ylabel="z", aspect="equal",
              title=f"eps = {res['eps']:.3f}  (floor {res['eps_floor']:.3f})")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Synthetic check: passive tracer -> eps ~ floor; shape linked to position -> eps >> floor
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = np.linspace(-4, 4, 161); z = np.linspace(-2, 2, 81)       # in R, relative to hub
    Z, Y = np.meshgrid(z, y, indexing="ij")
    nt = 2000

    def ar1(n, sig, a=0.98):                                        # slow, correlated meandering
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = a * x[i - 1] + np.sqrt(1 - a**2) * sig * rng.standard_normal()
        return x
    Yc, Zc = ar1(nt, 0.4), ar1(nt, 0.2)

    def gauss(yc, zc, s, A=0.4):
        return A * np.exp(-((Y - yc) ** 2 + (Z - zc) ** 2) / (2 * s ** 2))

    cases = {
        # unique profile, translated -> passive tracer holds
        "passive tracer": np.stack([gauss(a, b, 0.6) for a, b in zip(Yc, Zc)]),
        # random width, independent of position -> NOT unique, but independent
        "random shape (indep.)": np.stack([gauss(a, b, 0.6 * (1 + 0.3 * rng.standard_normal()))
                                           for a, b in zip(Yc, Zc)]),
        # width grows with displacement -> shape linked to position
        "shape linked to eta": np.stack([gauss(a, b, 0.6 * (1 + 0.8 * abs(a)))
                                         for a, b in zip(Yc, Zc)]),
    }
    for name, D in cases.items():
        Ycn = Yc.copy(); Ycn[rng.random(nt) < 0.03] = np.nan         # failed detections
        r = run_convolution_test(D, y, z, Ycn, Zc, box=(-3, 3, -1.5, 1.5))
        print(f"{name:24s} eps = {r['eps']:.4f}  floor = {r['eps_floor']:.4f}  "
              f"peak fix/pred/mov = {r['peak_fix']:.3f}/{r['peak_pred']:.3f}/{r['peak_mov']:.3f}  "
              f"max std_mov = {np.nanmax(r['D_mov_std']):.3f}  N = {r['N']}")