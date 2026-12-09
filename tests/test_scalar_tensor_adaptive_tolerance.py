"""Small scalar targets use a dynamically chosen shooting tolerance."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jesterTOV.tov import scalar_tensor as st
from jesterTOV.tov.data_classes import TOVSolution


def test_tolerance_is_dynamic_and_jittable():
    targets = jnp.array([1e-6, 9.9e-5, 1e-4, 2e-4])
    actual = jax.jit(jax.vmap(lambda x: st._effective_shooting_tol(x, 2e-7)))(targets)
    np.testing.assert_allclose(actual, [5e-8, 4.95e-6, 2e-7, 2e-7], rtol=1e-7)


@pytest.mark.parametrize(
    "params,target",
    [
        ({"beta_ST": -5.0, "phi_inf_tgt": 1e-5}, 1e-5),
        ({"beta_ST": -5.0, "alpha_0_tgt": -5e-5}, 1e-5),
        ({"beta_ST": -5.0, "log10_abs_alpha0": np.log10(5e-5)}, 1e-5),
    ],
)
def test_resolved_targets_feed_solve_and_repair(monkeypatch, params, target):
    seen = []

    def fake_solve(*args, **kwargs):
        seen.append(kwargs["tol"])
        return (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    def fake_repair(active, eos, pcs, tov_params, solutions, tol):
        seen.append(tol)
        return solutions

    monkeypatch.setattr(st, "_compiled_tov_solve", fake_solve)
    monkeypatch.setattr(st, "_repair_multiroot_background", fake_repair)
    solver = st.ScalarTensorTOVSolver(calculate_tidal=False, shooting_tol=1e-8)
    eos = SimpleNamespace(ns=1.0, ps=1.0, hs=1.0, es=1.0, dloge_dlogps=1.0)
    solver.solve(eos, 1.0, params)
    family = TOVSolution(
        M=jnp.array([1.0, 1.0]),
        R=1.0,
        k2=1.0,
        extra={"_central_phi": jnp.array([1.0, 1.0])},
    )
    solver._repair_family_solutions(eos, jnp.ones(2), params, family)
    np.testing.assert_allclose(seen, [0.05 * target, 0.05 * target], rtol=1e-7)
