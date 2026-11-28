"""Physics layer: 3x3 covariance assembly, encounter-plane projection, 2D Gaussian Pc.

All computations are labeled approximate because Kelvins provides target and chaser
covariances in RTN coordinates without inertial-to-RTN rotation matrices, so combining
them assumes aligned RTN frames at TCA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

APPROXIMATION_NOTE = (
    "Approximate: chaser RTN covariance is rotated into target RTN using circular target "
    "velocity from t_j2k_sma and shared radial direction (full inertial attitude matrices are "
    "not in the Kelvins CDM schema)."
)
_EARTH_MU_M3_S2 = 3.986004418e14


@dataclass
class EncounterPlaneResult:
    pc: float
    log10_pc: float
    hard_body_radius_m: float
    miss_2d_m: tuple[float, float]
    miss_plane_norm_m: float
    cov_combined_2d: list[list[float]]
    target_ellipse: dict[str, float]
    chaser_ellipse: dict[str, float]
    combined_ellipse: dict[str, float]
    valid: bool
    approximation_note: str = APPROXIMATION_NOTE


def build_position_covariance_3x3(
    sigma_r: float,
    sigma_t: float,
    sigma_n: float,
    ct_r: float,
    cn_r: float,
    cn_t: float,
) -> NDArray[np.float64]:
    """Assemble 3x3 RTN position covariance matrix and ensure positive semi-definiteness."""
    vals = np.array([sigma_r, sigma_t, sigma_n, ct_r, cn_r, cn_t], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        return np.full((3, 3), np.nan, dtype=np.float64)

    sr = max(float(sigma_r), 1e-6)
    st = max(float(sigma_t), 1e-6)
    sn = max(float(sigma_n), 1e-6)
    r_tr = float(np.clip(ct_r, -0.999999, 0.999999))
    r_nr = float(np.clip(cn_r, -0.999999, 0.999999))
    r_nt = float(np.clip(cn_t, -0.999999, 0.999999))

    cov = np.array(
        [
            [sr * sr, r_tr * sr * st, r_nr * sr * sn],
            [r_tr * sr * st, st * st, r_nt * st * sn],
            [r_nr * sr * sn, r_nt * st * sn, sn * sn],
        ],
        dtype=np.float64,
    )
    # Symmetrize & clip any tiny negative eigenvalue from floating-point correlation rounding
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    return (eigvecs * eigvals) @ eigvecs.T


def encounter_plane_basis(v_rel: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 2x3 orthonormal projection matrix onto the plane perpendicular to v_rel."""
    v_norm = float(np.linalg.norm(v_rel))
    if v_norm < 1e-9 or not np.all(np.isfinite(v_rel)):
        # Degenerate zero velocity fallback: R-N plane
        return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    k = v_rel / v_norm
    # Pick reference vector not parallel to k
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(k, ref)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(k, u1)
    u2 /= np.linalg.norm(u2)
    return np.vstack([u1, u2])


def ellipse_params_2d(cov_2d: NDArray[np.float64], n_sigma: float = 1.0) -> dict[str, float]:
    """Return semi-major, semi-minor, and orientation angle (deg) for a 2x2 covariance."""
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov_2d + cov_2d.T))
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 1e-9)
    eigvecs = eigvecs[:, idx]
    angle_deg = float(math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0])))
    return {
        "semi_major_m": float(n_sigma * math.sqrt(eigvals[0])),
        "semi_minor_m": float(n_sigma * math.sqrt(eigvals[1])),
        "angle_deg": angle_deg,
    }


def integrate_pc_2d(
    miss_2d: NDArray[np.float64],
    cov_2d: NDArray[np.float64],
    hard_body_radius_m: float,
    n_r: int = 40,
    n_theta: int = 72,
) -> float:
    """Integrate the 2D Gaussian PDF over the circular hard-body disk of radius R.

    Uses polar Gauss-Legendre / midpoint quadrature over r in [0, R], theta in [0, 2*pi).
    Fast, vectorized, and stable even when R << sigma.
    """
    if hard_body_radius_m <= 0 or not np.all(np.isfinite(cov_2d)) or not np.all(np.isfinite(miss_2d)):
        return float("nan")

    cov_2d = 0.5 * (cov_2d + cov_2d.T)
    det = float(np.linalg.det(cov_2d))
    if det <= 0:
        return 0.0
    inv_cov = np.linalg.inv(cov_2d)
    norm_const = 1.0 / (2.0 * math.pi * math.sqrt(det))

    # Polar midpoint grid inside disk of radius R
    dr = hard_body_radius_m / n_r
    dtheta = (2.0 * math.pi) / n_theta
    r_pts = (np.arange(n_r, dtype=np.float64) + 0.5) * dr
    theta_pts = (np.arange(n_theta, dtype=np.float64) + 0.5) * dtheta

    rr, tt = np.meshgrid(r_pts, theta_pts, indexing="ij")
    dx = rr * np.cos(tt) - miss_2d[0]
    dy = rr * np.sin(tt) - miss_2d[1]

    q = (
        inv_cov[0, 0] * dx * dx
        + 2.0 * inv_cov[0, 1] * dx * dy
        + inv_cov[1, 1] * dy * dy
    )
    integrand = norm_const * np.exp(-0.5 * q) * rr
    pc = float(np.sum(integrand) * dr * dtheta)
    return float(np.clip(pc, 1e-30, 1.0))


def monte_carlo_pc_2d(
    miss_2d: NDArray[np.float64],
    cov_2d: NDArray[np.float64],
    hard_body_radius_m: float,
    n_samples: int = 200_000,
    seed: int = 42,
) -> float:
    """Monte Carlo cross-check of 2D Gaussian collision probability."""
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(mean=miss_2d, cov=cov_2d, size=n_samples)
    dists = np.linalg.norm(samples, axis=1)
    return float(np.mean(dists <= hard_body_radius_m))


def compute_cdm_physics(row: dict[str, Any] | Any) -> EncounterPlaneResult:
    """Compute encounter-plane geometry, ellipses, and 2D Pc for one CDM row."""
    c_t = build_position_covariance_3x3(
        row["t_sigma_r"], row["t_sigma_t"], row["t_sigma_n"],
        row["t_ct_r"], row["t_cn_r"], row["t_cn_t"],
    )
    c_c = build_position_covariance_3x3(
        row["c_sigma_r"], row["c_sigma_t"], row["c_sigma_n"],
        row["c_ct_r"], row["c_cn_r"], row["c_cn_t"],
    )
    if np.isnan(c_t).any() or np.isnan(c_c).any():
        return EncounterPlaneResult(
            pc=float("nan"),
            log10_pc=float("nan"),
            hard_body_radius_m=float("nan"),
            miss_2d_m=(float("nan"), float("nan")),
            miss_plane_norm_m=float("nan"),
            cov_combined_2d=[[float("nan"), float("nan")], [float("nan"), float("nan")]],
            target_ellipse={},
            chaser_ellipse={},
            combined_ellipse={},
            valid=False,
        )

    r_rel = np.array(
        [row["relative_position_r"], row["relative_position_t"], row["relative_position_n"]],
        dtype=np.float64,
    )
    v_rel = np.array(
        [row["relative_velocity_r"], row["relative_velocity_t"], row["relative_velocity_n"]],
        dtype=np.float64,
    )
    # Rotate chaser RTN covariance into target RTN assuming R_c ~ R_t at TCA and v_c = v_t + v_rel
    sma_km = row.get("t_j2k_sma") if isinstance(row, dict) else None
    if sma_km is not None and np.isfinite(sma_km) and float(sma_km) > 6371.0:
        v_t = math.sqrt(_EARTH_MU_M3_S2 / (float(sma_km) * 1000.0))
    else:
        v_t = 7500.0
    r_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v_c = np.array([0.0, v_t, 0.0], dtype=np.float64) + v_rel
    n_hat = np.cross(r_hat, v_c)
    n_norm = float(np.linalg.norm(n_hat))
    if n_norm > 1e-6:
        n_hat /= n_norm
        t_hat = np.cross(n_hat, r_hat)
        t_hat /= np.linalg.norm(t_hat)
        r_c2t = np.column_stack([r_hat, t_hat, n_hat])
        c_c = r_c2t @ c_c @ r_c2t.T

    proj = encounter_plane_basis(v_rel)
    c_t_2d = proj @ c_t @ proj.T
    c_c_2d = proj @ c_c @ proj.T
    c_comb_2d = c_t_2d + c_c_2d
    miss_2d = proj @ r_rel

    # Official Kelvins doc: x_span is diameter [m]
    t_span = float(row["t_span"]) if np.isfinite(row["t_span"]) else 2.0
    c_span = float(row["c_span"]) if np.isfinite(row["c_span"]) else 2.0
    hbr = max(0.5 * (t_span + c_span), 0.1)

    pc = integrate_pc_2d(miss_2d, c_comb_2d, hbr)
    log10_pc = float(math.log10(max(pc, 1e-30)))

    return EncounterPlaneResult(
        pc=pc,
        log10_pc=log10_pc,
        hard_body_radius_m=hbr,
        miss_2d_m=(float(miss_2d[0]), float(miss_2d[1])),
        miss_plane_norm_m=float(np.linalg.norm(miss_2d)),
        cov_combined_2d=c_comb_2d.tolist(),
        target_ellipse=ellipse_params_2d(c_t_2d),
        chaser_ellipse=ellipse_params_2d(c_c_2d),
        combined_ellipse=ellipse_params_2d(c_comb_2d),
        valid=True,
    )


def compute_cdm_physics_batch(df: Any) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized batch computation of 2D Gaussian log10(Pc) for a CDM DataFrame."""
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=bool)

    req = [
        "t_sigma_r", "t_sigma_t", "t_sigma_n", "t_ct_r", "t_cn_r", "t_cn_t",
        "c_sigma_r", "c_sigma_t", "c_sigma_n", "c_ct_r", "c_cn_r", "c_cn_t",
        "relative_position_r", "relative_position_t", "relative_position_n",
        "relative_velocity_r", "relative_velocity_t", "relative_velocity_n",
        "t_span", "c_span", "t_j2k_sma",
    ]
    a = df[req].to_numpy(dtype=np.float64)

    # Validity mask (everything except t_j2k_sma/t_span/c_span which have safe defaults)
    valid = np.all(np.isfinite(a[:, :18]), axis=1)
    out_log_pc = np.full(n, np.nan, dtype=np.float64)
    if not valid.any():
        return out_log_pc, valid

    v = a[valid]
    m = len(v)

    def _build_cov_batch(idx0: int) -> NDArray[np.float64]:
        sr = np.maximum(v[:, idx0], 1e-6)
        st = np.maximum(v[:, idx0 + 1], 1e-6)
        sn = np.maximum(v[:, idx0 + 2], 1e-6)
        r_tr = np.clip(v[:, idx0 + 3], -0.999999, 0.999999)
        r_nr = np.clip(v[:, idx0 + 4], -0.999999, 0.999999)
        r_nt = np.clip(v[:, idx0 + 5], -0.999999, 0.999999)
        cov = np.zeros((m, 3, 3), dtype=np.float64)
        cov[:, 0, 0] = sr * sr
        cov[:, 1, 1] = st * st
        cov[:, 2, 2] = sn * sn
        cov[:, 0, 1] = cov[:, 1, 0] = r_tr * sr * st
        cov[:, 0, 2] = cov[:, 2, 0] = r_nr * sr * sn
        cov[:, 1, 2] = cov[:, 2, 1] = r_nt * st * sn
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-6)
        return np.einsum("mij,mj,mkj->mik", eigvecs, eigvals, eigvecs)

    c_t = _build_cov_batch(0)
    c_c = _build_cov_batch(6)

    # Rotate chaser RTN -> target RTN
    sma_km = np.where(np.isfinite(v[:, 20]) & (v[:, 20] > 6371.0), v[:, 20], 7000.0)
    v_t = np.sqrt(_EARTH_MU_M3_S2 / (sma_km * 1000.0))
    v_rel = v[:, 15:18]
    v_c = v_rel.copy()
    v_c[:, 1] += v_t

    # r_hat = [1, 0, 0] -> n_hat = r_hat x v_c = [0, -v_c_z, v_c_y]
    n_hat = np.column_stack([np.zeros(m), -v_c[:, 2], v_c[:, 1]])
    n_norm = np.linalg.norm(n_hat, axis=1, keepdims=True)
    deg = n_norm[:, 0] <= 1e-6
    n_hat = np.where(deg[:, None], np.array([[0.0, 0.0, 1.0]]), n_hat / np.maximum(n_norm, 1e-12))
    # t_hat = n_hat x r_hat = [0, n_z, -n_y]
    t_hat = np.column_stack([np.zeros(m), n_hat[:, 2], -n_hat[:, 1]])
    t_norm = np.linalg.norm(t_hat, axis=1, keepdims=True)
    t_hat = t_hat / np.maximum(t_norm, 1e-12)
    r_hat = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (m, 3))

    r_c2t = np.stack([r_hat, t_hat, n_hat], axis=2)  # (m, 3, 3)
    c_c_rot = np.einsum("mij,mjk,mlk->mil", r_c2t, c_c, r_c2t)
    c_comb = c_t + c_c_rot

    # Encounter-plane orthonormal basis (m, 2, 3)
    v_norm = np.linalg.norm(v_rel, axis=1, keepdims=True)
    k = np.where(v_norm > 1e-9, v_rel / np.maximum(v_norm, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    use_y = np.abs(k[:, 0]) >= 0.9
    ref = np.where(use_y[:, None], np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    u1 = np.cross(k, ref)
    u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-12)
    u2 = np.cross(k, u1)
    u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-12)
    proj = np.stack([u1, u2], axis=1)  # (m, 2, 3)

    c_2d = np.einsum("mai,mij,mbj->mab", proj, c_comb, proj)
    c_2d = 0.5 * (c_2d + np.swapaxes(c_2d, 1, 2))
    r_rel = v[:, 12:15]
    miss_2d = np.einsum("mai,mi->ma", proj, r_rel)

    t_span = np.where(np.isfinite(v[:, 18]), v[:, 18], 2.0)
    c_span = np.where(np.isfinite(v[:, 19]), v[:, 19], 2.0)
    hbr = np.maximum(0.5 * (t_span + c_span), 0.1)

    det = c_2d[:, 0, 0] * c_2d[:, 1, 1] - c_2d[:, 0, 1] * c_2d[:, 1, 0]
    good = det > 1e-12
    inv00 = np.where(good, c_2d[:, 1, 1] / np.maximum(det, 1e-12), 0.0)
    inv11 = np.where(good, c_2d[:, 0, 0] / np.maximum(det, 1e-12), 0.0)
    inv01 = np.where(good, -c_2d[:, 0, 1] / np.maximum(det, 1e-12), 0.0)
    norm_c = np.where(good, 1.0 / (2.0 * math.pi * np.sqrt(np.maximum(det, 1e-12))), 0.0)

    # Vectorized polar quadrature (n_r=24, n_theta=36 -> 864 pts)
    n_r, n_theta = 24, 36
    dr = hbr / n_r  # (m,)
    dtheta = (2.0 * math.pi) / n_theta
    r_unit = (np.arange(n_r, dtype=np.float64) + 0.5)  # (n_r,)
    th_pts = (np.arange(n_theta, dtype=np.float64) + 0.5) * dtheta
    cos_t = np.cos(th_pts)[None, None, :]  # (1, 1, n_theta)
    sin_t = np.sin(th_pts)[None, None, :]

    rr = dr[:, None] * r_unit[None, :]  # (m, n_r)
    dx = rr[:, :, None] * cos_t - miss_2d[:, 0:1, None]
    dy = rr[:, :, None] * sin_t - miss_2d[:, 1:2, None]
    q = (
        inv00[:, None, None] * dx * dx
        + 2.0 * inv01[:, None, None] * dx * dy
        + inv11[:, None, None] * dy * dy
    )
    integrand = np.exp(-0.5 * q) * rr[:, :, None]
    pc = np.where(good, norm_c * np.sum(integrand, axis=(1, 2)) * dr * dtheta, 0.0)
    pc = np.clip(pc, 1e-30, 1.0)

    out_log_pc[valid] = np.log10(pc)
    return out_log_pc, valid
