"""Tests for 2D Gaussian physics Pc and encounter-plane projection."""

import numpy as np

from aegis.physics import compute_cdm_physics, integrate_pc_2d, monte_carlo_pc_2d


def test_integrate_pc_matches_monte_carlo():
    miss_2d = np.array([15.0, -8.0])
    cov_2d = np.array([[400.0, 60.0], [60.0, 225.0]])
    hbr = 10.0

    quad_pc = integrate_pc_2d(miss_2d, cov_2d, hbr, n_r=50, n_theta=90)
    mc_pc = monte_carlo_pc_2d(miss_2d, cov_2d, hbr, n_samples=250_000, seed=123)
    assert abs(quad_pc - mc_pc) < 0.005, f"quad={quad_pc}, mc={mc_pc}"


def test_compute_cdm_physics_returns_valid_ellipses():
    row = {
        "t_sigma_r": 25.0,
        "t_sigma_t": 120.0,
        "t_sigma_n": 30.0,
        "t_ct_r": -0.2,
        "t_cn_r": 0.1,
        "t_cn_t": 0.05,
        "c_sigma_r": 45.0,
        "c_sigma_t": 200.0,
        "c_sigma_n": 50.0,
        "c_ct_r": -0.3,
        "c_cn_r": 0.15,
        "c_cn_t": -0.1,
        "relative_position_r": 18.0,
        "relative_position_t": 40.0,
        "relative_position_n": -12.0,
        "relative_velocity_r": 100.0,
        "relative_velocity_t": 12000.0,
        "relative_velocity_n": 1500.0,
        "t_span": 8.0,
        "c_span": 2.0,
    }
    res = compute_cdm_physics(row)
    assert res.valid
    assert res.hard_body_radius_m == 5.0
    assert -30.0 <= res.log10_pc <= 0.0
    assert res.combined_ellipse["semi_major_m"] >= res.combined_ellipse["semi_minor_m"]
