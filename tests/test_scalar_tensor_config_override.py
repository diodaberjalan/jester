"""Scalar-tensor target precedence and shooting tolerance regression tests."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from pydantic import ValidationError

from jesterTOV.inference.config.schemas.tov import ScalarTensorTOVConfig
from jesterTOV.inference.run_inference import _resolve_scalar_target
from jesterTOV.inference.result import InferenceResult
from jesterTOV.inference.transforms.transform import JesterTransform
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
