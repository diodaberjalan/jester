"""Physics regression tests for scalar-tensor ADM and Jordan-frame transformations."""

import jax
import jax.numpy as jnp
import numpy as np

from jesterTOV import utils
from jesterTOV.eos.metamodel import MetaModel_EOS_model
from jesterTOV.tov import scalar_tensor as st


def _sample_eos():
    eos = MetaModel_EOS_model(crust_name="DH")
    return eos.construct_eos(
        {
            "E_sat": -16.0,
            "K_sat": 230.0,
            "Q_sat": 0.0,
            "Z_sat": 0.0,
            "E_sym": 32.0,
            "L_sym": 60.0,
            "K_sym": 0.0,
            "Q_sym": 0.0,
            "Z_sym": 0.0,
        }
    )


def test_einstein_adm_and_jordan_gr_limit():
    jax.config.update("jax_enable_x64", True)
    R_s = 12000.0
    M_s = 1.4 * utils.solar_mass_in_meter
    M_adm, M_J, R_J, q = st._compute_einstein_adm_and_jordan(
        R_s, M_s, 0.0, 0.0, 0.0, 0.0
    )
    np.testing.assert_allclose(float(M_adm), M_s, rtol=1e-12)
    np.testing.assert_allclose(float(M_J), M_s, rtol=1e-12)
    np.testing.assert_allclose(float(R_J), R_s, rtol=1e-12)
    np.testing.assert_allclose(float(q), 0.0, atol=1e-12)


def test_creci_adm_halo_and_exact_jordan_denominator():
    jax.config.update("jax_enable_x64", True)
    R_s = 14000.0
    M_s = 2.0 * utils.solar_mass_in_meter
    # Negative psi_s gives scalarized q ~ -0.5; use large alpha_0 = -0.05 to verify 1/(1+alpha_0^2).
    nu_p_approx = 2.0 * M_s / (R_s * (R_s - 2.0 * M_s))
    psi_s = -0.25 * nu_p_approx
    phi_s = 0.25
    beta_ST = -6.0
    phi_inf_target = 0.05 / 6.0

    M_adm, M_J, R_J, q = st._compute_einstein_adm_and_jordan(
        R_s, M_s, psi_s, phi_s, beta_ST, phi_inf_target
    )

    assert float(q) < -0.4
    # Exterior scalar field carries positive energy so ADM mass exceeds surface enclosed mass.
    assert float(M_adm) > M_s

    # Leading asymptotic scalar-halo shift: M_ADM - M_s ~ M^2 q^2 / (2R) + M^3 q^2 / (2R^2).
    expected_leading = (
        0.5 * (float(M_adm) ** 2) * (float(q) ** 2) / R_s
        + 0.5 * (float(M_adm) ** 3) * (float(q) ** 2) / (R_s**2)
    )
    np.testing.assert_allclose(
        float(M_adm) - M_s, expected_leading, rtol=0.1
    )

    # Exact Creci Eq. (C9) differs from Eq. (C10) by 1 / (1 + alpha_inf^2).
    alpha_inf = beta_ST * phi_inf_target
    A_inf = float(jnp.exp(0.5 * beta_ST * phi_inf_target**2))
    A_s = float(jnp.exp(0.5 * beta_ST * phi_s**2))
    m_j_c10 = float(M_adm) * (1.0 - float(q) * alpha_inf) / A_inf
    np.testing.assert_allclose(
        float(M_J), m_j_c10 / (1.0 + alpha_inf**2), rtol=1e-12
    )
    np.testing.assert_allclose(float(R_J), A_s * R_s, rtol=1e-12)


def test_end_to_end_scalarized_star_adm_jordan_and_parity():
    jax.config.update("jax_enable_x64", True)
    eos_data = _sample_eos()
    pc = float(
        utils.interp_in_logspace(
            3.5 * 0.16 * utils.fm_inv3_to_geometric, eos_data.ns, eos_data.ps
        )
    )
    beta_ST = -6.0
    phi_inf_tgt = 1e-3

    solver_bg = st.ScalarTensorTOVSolver(calculate_tidal=False, shooting_tol=1e-7)
    solver_td = st.ScalarTensorTOVSolver(calculate_tidal=True, shooting_tol=1e-7)

    sol_bg = solver_bg.solve(
        eos_data, pc, {"beta_ST": beta_ST, "phi_inf_tgt": phi_inf_tgt, "phi_c": 1.0}
    )
    sol_td = solver_td.solve(
        eos_data, pc, {"beta_ST": beta_ST, "phi_inf_tgt": phi_inf_tgt, "phi_c": 1.0}
    )

    # Independent surface integration to read M_s vs exact Creci Eqs. (B21) & (C9).
    phi0 = float(sol_bg.extra["_central_phi"])
    _, h0, dh, r0, m0, nu0, psi0, *_rest, eos_dict = st._compute_star_initial_data(
        pc,
        beta_ST,
        phi_inf_tgt,
        eos_data.ns,
        eos_data.ps,
        eos_data.hs,
        eos_data.es,
        eos_data.dloge_dlogps,
        phi0,
    )
    bg = st._integrate_surface(
        (r0, m0, nu0, psi0, phi0),
        h0,
        dh,
        eos_dict,
        False,
        20.0 * utils.solar_mass_in_meter,
        "no_tidal",
    )
    R_s = float(bg.state[0])
    M_s = float(bg.state[1])
    M_adm_ref, M_J_ref, R_J_ref, q_ref = st._compute_einstein_adm_and_jordan(
        R_s, M_s, float(bg.state[3]), float(bg.state[4]), beta_ST, phi_inf_tgt
    )

    # M_ADM > M_s by > 2% on this strongly scalarized configuration.
    assert float(M_adm_ref) > 1.02 * M_s
    np.testing.assert_allclose(float(sol_bg.M), float(M_J_ref), rtol=1e-6)
    np.testing.assert_allclose(float(sol_bg.R), float(R_J_ref), rtol=1e-6)
    np.testing.assert_allclose(float(sol_bg.extra["q"]), float(q_ref), rtol=1e-6)

    # Tidal and non-tidal paths agree consistently.
    np.testing.assert_allclose(float(sol_td.M), float(sol_bg.M), rtol=1e-4)
    np.testing.assert_allclose(float(sol_td.R), float(sol_bg.R), rtol=1e-4)
    np.testing.assert_allclose(
        float(sol_td.extra["q"]), float(sol_bg.extra["q"]), rtol=1e-4
    )

    # Mixed scalar-tensor deformability symmetry: Lambda_ST1 == Lambda_ST2.
    st1 = float(sol_td.extra["lambda_ST1"])
    st2 = float(sol_td.extra["lambda_ST2"])
    assert abs(st1 - st2) / abs(st1) < 1e-2

    # Z2 parity with signed alpha_0_tgt: M, R, k2, tidal deformabilities invariant; q flips sign.
    solver_a0 = st.ScalarTensorTOVSolver(
        calculate_tidal=True, shooting_tol=1e-7, target_param="alpha_0_tgt"
    )
    sol_neg = solver_a0.solve(
        eos_data, pc, {"beta_ST": beta_ST, "alpha_0_tgt": -6e-3, "phi_c": 1.0}
    )
    sol_pos = solver_a0.solve(
        eos_data, pc, {"beta_ST": beta_ST, "alpha_0_tgt": +6e-3, "phi_c": 1.0}
    )
    np.testing.assert_allclose(float(sol_pos.M), float(sol_neg.M), rtol=1e-10)
    np.testing.assert_allclose(float(sol_pos.R), float(sol_neg.R), rtol=1e-10)
    np.testing.assert_allclose(float(sol_pos.k2), float(sol_neg.k2), rtol=1e-10)
    np.testing.assert_allclose(
        float(sol_pos.extra["lambda_S"]), float(sol_neg.extra["lambda_S"]), rtol=1e-10
    )
    np.testing.assert_allclose(
        float(sol_pos.extra["lambda_ST1"]),
        float(sol_neg.extra["lambda_ST1"]),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        float(sol_pos.extra["q"]), -float(sol_neg.extra["q"]), rtol=1e-10
    )
