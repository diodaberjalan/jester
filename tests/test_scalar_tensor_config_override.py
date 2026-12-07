"""Scalar-tensor target precedence, alpha_0 sampling, and shooting tolerance regression tests."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError

from jesterTOV import utils
from jesterTOV.eos.metamodel import MetaModel_EOS_model
from jesterTOV.inference.base import CombinePrior, UniformPrior
from jesterTOV.inference.base.prior import Fixed
from jesterTOV.inference.config.schema import MetamodelEOSConfig
from jesterTOV.inference.config.schemas.tov import ScalarTensorTOVConfig
from jesterTOV.inference.priors.parser import parse_prior_file
from jesterTOV.inference.result import InferenceResult
from jesterTOV.inference.run_inference import _resolve_scalar_target, setup_transform
from jesterTOV.inference.transforms.transform import JesterTransform
from jesterTOV.tov.scalar_tensor import ScalarTensorTOVSolver
from jesterTOV.tov.scalar_tensor_utils import _recover_background


@pytest.mark.parametrize("fixed", [{}, {"phi_inf_tgt": 1e-3}])
def test_target_override(fixed):
    config = SimpleNamespace(tov=ScalarTensorTOVConfig(phi_inf_tgt=1e-5))
    _resolve_scalar_target(config, SimpleNamespace(parameter_names=[]), fixed)
    assert fixed["phi_inf_tgt"] == 1e-5


def test_target_omitted_and_sampled_conflict():
    fixed = {"phi_inf_tgt": 1e-3}
    prior = SimpleNamespace(parameter_names=[])
    _resolve_scalar_target(SimpleNamespace(tov=ScalarTensorTOVConfig()), prior, fixed)
    assert fixed == {"phi_inf_tgt": 1e-3}
    prior.parameter_names = ["phi_inf_tgt"]
    with pytest.raises(ValueError, match="conflicts"):
        _resolve_scalar_target(
            SimpleNamespace(tov=ScalarTensorTOVConfig(phi_inf_tgt=1e-5)), prior, fixed
        )


@pytest.mark.parametrize("tol", [0, -1e-5, 0.1])
def test_tolerance_validation(tol):
    with pytest.raises(ValidationError):
        ScalarTensorTOVConfig(shooting_tol=tol)


def test_factory_forwards_tolerance():
    solver = JesterTransform._create_tov_solver(
        ScalarTensorTOVConfig(shooting_tol=1e-7)
    )
    assert solver.shooting_tol == 1e-7
    assert ScalarTensorTOVConfig().shooting_tol == 1e-5


def test_recovery_honors_tight_tolerance_and_small_target():
    root = 3.14159e-8

    def forward(x):
        return jnp.array([x[0] - root]), (12000.0, 2000.0), jnp.isfinite(x[0])

    result = jax.jit(
        lambda: _recover_background(forward, True, tol=1e-10, phi_inf_target=1e-7)
    )()
    assert bool(result[-1])
    assert abs(float(result[3])) < 1e-10


def test_result_records_effective_target_and_tolerance(tmp_path):
    tov = ScalarTensorTOVConfig(phi_inf_tgt=1e-5, shooting_tol=1e-7)
    config = SimpleNamespace(
        tov=tov,
        sampler=SimpleNamespace(type="test"),
        seed=42,
        model_dump=lambda: {"tov": tov.model_dump()},
    )
    sampler = SimpleNamespace(
        parameter_names=[],
        get_sampler_output=lambda: SimpleNamespace(
            samples={}, log_prob=[0.0], metadata={}
        ),
        get_n_samples=lambda: 1,
    )
    fixed = {"phi_inf_tgt": 1e-3}
    _resolve_scalar_target(config, None, fixed)
    result = InferenceResult.from_sampler(sampler, config, 0.0, fixed)
    path = tmp_path / "results.h5"
    result.save(path)
    loaded = InferenceResult.load(path)
    assert loaded.fixed_params["phi_inf_tgt"] == 1e-5
    assert loaded.config_dict["tov"]["shooting_tol"] == 1e-7


@pytest.mark.parametrize("alpha_0_tgt", [-1e-4, 1e-4, -3.4e-3])
def test_alpha0_config_validation_valid(alpha_0_tgt):
    cfg = ScalarTensorTOVConfig(alpha_0_tgt=alpha_0_tgt)
    assert cfg.alpha_0_tgt == alpha_0_tgt
    assert cfg.phi_inf_tgt is None


@pytest.mark.parametrize("alpha_0_tgt", [0.0, float("nan"), float("inf"), float("-inf")])
def test_alpha0_config_validation_invalid(alpha_0_tgt):
    with pytest.raises(ValidationError):
        ScalarTensorTOVConfig(alpha_0_tgt=alpha_0_tgt)


def test_alpha0_and_phi_inf_mutually_exclusive_in_config():
    with pytest.raises(ValidationError, match="Cannot specify both"):
        ScalarTensorTOVConfig(phi_inf_tgt=1e-5, alpha_0_tgt=-1e-4)


@pytest.mark.parametrize(
    "fixed_in",
    [{}, {"phi_inf_tgt": 1e-3}, {"alpha_0_tgt": -1e-3}, {"log10_abs_alpha0": -3.0}],
)
def test_alpha0_override_replaces_any_fixed_target(fixed_in):
    fixed = dict(fixed_in)
    config = SimpleNamespace(tov=ScalarTensorTOVConfig(alpha_0_tgt=-1e-4))
    _resolve_scalar_target(config, SimpleNamespace(parameter_names=[]), fixed)
    assert fixed == {"alpha_0_tgt": -1e-4}


def test_phi_inf_override_replaces_fixed_alpha0():
    fixed = {"alpha_0_tgt": -1e-4}
    config = SimpleNamespace(tov=ScalarTensorTOVConfig(phi_inf_tgt=1e-5))
    _resolve_scalar_target(config, SimpleNamespace(parameter_names=[]), fixed)
    assert fixed == {"phi_inf_tgt": 1e-5}


@pytest.mark.parametrize(
    "sampled_name", ["phi_inf_tgt", "alpha_0_tgt", "log10_abs_alpha0"]
)
def test_config_target_conflicts_with_any_sampled_target(sampled_name):
    prior = SimpleNamespace(parameter_names=[sampled_name])
    with pytest.raises(ValueError, match="conflicts"):
        _resolve_scalar_target(
            SimpleNamespace(tov=ScalarTensorTOVConfig(alpha_0_tgt=-1e-4)), prior, {}
        )
    with pytest.raises(ValueError, match="conflicts"):
        _resolve_scalar_target(
            SimpleNamespace(tov=ScalarTensorTOVConfig(phi_inf_tgt=1e-5)), prior, {}
        )


def test_multiple_targets_in_prior_rejected():
    prior = SimpleNamespace(parameter_names=["alpha_0_tgt", "log10_abs_alpha0"])
    with pytest.raises(ValueError, match="Multiple"):
        _resolve_scalar_target(SimpleNamespace(tov=ScalarTensorTOVConfig()), prior, {})
    prior_single = SimpleNamespace(parameter_names=["alpha_0_tgt"])
    with pytest.raises(ValueError, match="conflicts"):
        _resolve_scalar_target(
            SimpleNamespace(tov=ScalarTensorTOVConfig()),
            prior_single,
            {"phi_inf_tgt": 1e-3},
        )


@pytest.mark.parametrize("target_param", ["phi_inf_tgt", "alpha_0_tgt", "log10_abs_alpha0"])
def test_transform_tracks_sampled_and_fixed_target_param(target_param):
    eos_cfg = MetamodelEOSConfig()
    # Build transform with sampled target parameter in prior
    tov_cfg = ScalarTensorTOVConfig(calculate_tidal=False)
    prior_names = [
        "E_sat",
        "K_sat",
        "Q_sat",
        "Z_sat",
        "E_sym",
        "L_sym",
        "K_sym",
        "Q_sym",
        "Z_sym",
        "beta_ST",
        target_param,
        "phi_c",
    ]
    tf_sampled = JesterTransform.from_config(
        eos_cfg, tov_cfg, fixed_params={}, prior_param_names=prior_names
    )
    assert tf_sampled.tov_solver.target_param == target_param
    assert target_param in tf_sampled.get_parameter_names()

    # Build transform with fixed alpha_0_tgt from config
    tov_fixed_cfg = ScalarTensorTOVConfig(alpha_0_tgt=-1e-4, calculate_tidal=False)
    tf_fixed = JesterTransform.from_config(
        eos_cfg, tov_fixed_cfg, fixed_params={"alpha_0_tgt": -1e-4}
    )
    assert tf_fixed.tov_solver.target_param == "alpha_0_tgt"
    assert "alpha_0_tgt" not in tf_fixed.get_parameter_names()
    assert tf_fixed.fixed_params["alpha_0_tgt"] == -1e-4


def test_prior_with_alpha0_and_log10_abs_alpha0():
    p_alpha0 = CombinePrior(
        [
            UniformPrior(-4.8, -4.0, parameter_names=["beta_ST"]),
            UniformPrior(-3e-3, -1e-5, parameter_names=["alpha_0_tgt"]),
            Fixed(1.0, parameter_names=["phi_c"]),
        ]
    )
    assert "alpha_0_tgt" in p_alpha0.parameter_names

    p_log = CombinePrior(
        [
            UniformPrior(-4.8, -4.0, parameter_names=["beta_ST"]),
            UniformPrior(-5.3, -2.5, parameter_names=["log10_abs_alpha0"]),
            Fixed(1.0, parameter_names=["phi_c"]),
        ]
    )
    assert "log10_abs_alpha0" in p_log.parameter_names


def test_alpha0_and_log10_abs_alpha0_match_phi_inf_tgt_physics():
    jax.config.update("jax_enable_x64", True)
    eos = MetaModel_EOS_model(crust_name="DH")
    eos_data = eos.construct_eos(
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
    pc = float(utils.interp_in_logspace(2.0 * 0.16 * utils.fm_inv3_to_geometric, eos_data.ns, eos_data.ps))

    # beta_ST = -4.0, alpha_0_tgt = -1e-4 <=> phi_inf_tgt = 2.5e-5, log10_abs_alpha0 = -4.0
    s_phi = ScalarTensorTOVSolver(calculate_tidal=False, shooting_tol=1e-8, target_param="phi_inf_tgt")
    s_a0 = ScalarTensorTOVSolver(calculate_tidal=False, shooting_tol=1e-8, target_param="alpha_0_tgt")
    s_log = ScalarTensorTOVSolver(calculate_tidal=False, shooting_tol=1e-8, target_param="log10_abs_alpha0")

    sol_phi = s_phi.solve(eos_data, pc, {"beta_ST": -4.0, "phi_inf_tgt": 2.5e-5, "phi_c": 1.0})
    sol_neg = s_a0.solve(eos_data, pc, {"beta_ST": -4.0, "alpha_0_tgt": -1e-4, "phi_c": 1.0})
    sol_log = s_log.solve(eos_data, pc, {"beta_ST": -4.0, "log10_abs_alpha0": -4.0, "phi_c": 1.0})
    sol_pos = s_a0.solve(eos_data, pc, {"beta_ST": -4.0, "alpha_0_tgt": +1e-4, "phi_c": 1.0})

    np.testing.assert_allclose(float(sol_neg.M), float(sol_phi.M), rtol=1e-12)
    np.testing.assert_allclose(float(sol_neg.R), float(sol_phi.R), rtol=1e-12)
    np.testing.assert_allclose(float(sol_neg.extra["q"]), float(sol_phi.extra["q"]), rtol=1e-12)

    np.testing.assert_allclose(float(sol_log.M), float(sol_phi.M), rtol=1e-12)
    np.testing.assert_allclose(float(sol_log.R), float(sol_phi.R), rtol=1e-12)
    np.testing.assert_allclose(float(sol_log.extra["q"]), float(sol_phi.extra["q"]), rtol=1e-12)

    # Opposite sign of alpha_0_tgt flips q while keeping M and R invariant by Z2 parity
    np.testing.assert_allclose(float(sol_pos.M), float(sol_neg.M), rtol=1e-12)
    np.testing.assert_allclose(float(sol_pos.R), float(sol_neg.R), rtol=1e-12)
    np.testing.assert_allclose(float(sol_pos.extra["q"]), -float(sol_neg.extra["q"]), rtol=1e-12)

    # Zero beta_ST with nonzero alpha_0_tgt yields NaN cleanly instead of Inf/crash
    sol_zero_beta = s_a0.solve(eos_data, pc, {"beta_ST": 0.0, "alpha_0_tgt": -1e-4, "phi_c": 1.0})
    assert jnp.isnan(sol_zero_beta.M)
    assert jnp.isnan(sol_zero_beta.extra["q"])


def test_result_records_alpha0_target(tmp_path):
    tov = ScalarTensorTOVConfig(alpha_0_tgt=-1e-4, shooting_tol=1e-7)
    config = SimpleNamespace(
        tov=tov,
        sampler=SimpleNamespace(type="test"),
        seed=42,
        model_dump=lambda: {"tov": tov.model_dump()},
    )
    sampler = SimpleNamespace(
        parameter_names=[],
        get_sampler_output=lambda: SimpleNamespace(
            samples={}, log_prob=[0.0], metadata={}
        ),
        get_n_samples=lambda: 1,
    )
    fixed = {"phi_inf_tgt": 1e-3}
    _resolve_scalar_target(config, None, fixed)
    result = InferenceResult.from_sampler(sampler, config, 0.0, fixed)
    path = tmp_path / "results.h5"
    result.save(path)
    loaded = InferenceResult.load(path)
    assert loaded.fixed_params == {"alpha_0_tgt": -1e-4}
    assert loaded.config_dict["tov"]["alpha_0_tgt"] == -1e-4
    assert loaded.config_dict["tov"]["phi_inf_tgt"] is None


@pytest.mark.parametrize(
    ("target_line", "expected_name"),
    [
        ('log10_abs_alpha0 = UniformPrior(-5.3, -2.5, parameter_names=["log10_abs_alpha0"])', "log10_abs_alpha0"),
        ('alpha_0_tgt = UniformPrior(-3e-3, -1e-5, parameter_names=["alpha_0_tgt"])', "alpha_0_tgt"),
    ],
)
def test_parse_prior_and_setup_transform_for_sampled_alpha0(
    tmp_path, target_line, expected_name
):
    prior_file = tmp_path / "test.prior"
    prior_file.write_text(
        "\n".join(
            [
                'E_sat = Fixed(-16.0, parameter_names=["E_sat"])',
                'K_sat = UniformPrior(150.0, 300.0, parameter_names=["K_sat"])',
                'Q_sat = Fixed(0.0, parameter_names=["Q_sat"])',
                'Z_sat = Fixed(0.0, parameter_names=["Z_sat"])',
                'E_sym = Fixed(32.0, parameter_names=["E_sym"])',
                'L_sym = UniformPrior(20.0, 100.0, parameter_names=["L_sym"])',
                'K_sym = Fixed(0.0, parameter_names=["K_sym"])',
                'Q_sym = Fixed(0.0, parameter_names=["Q_sym"])',
                'Z_sym = Fixed(0.0, parameter_names=["Z_sym"])',
                'beta_ST = UniformPrior(-4.8, -4.0, parameter_names=["beta_ST"])',
                target_line,
                'phi_c = Fixed(1.0, parameter_names=["phi_c"])',
            ]
        )
    )
    parsed = parse_prior_file(prior_file)
    config = SimpleNamespace(
        eos=MetamodelEOSConfig(),
        tov=ScalarTensorTOVConfig(calculate_tidal=False),
    )
    transform = setup_transform(
        config, parsed.prior, fixed_params=dict(parsed.fixed_params)
    )
    assert expected_name in parsed.prior.parameter_names
    assert transform.tov_solver.target_param == expected_name
    assert expected_name in transform.get_parameter_names()
