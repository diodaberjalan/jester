"""Tests for the native scalar dipole likelihood."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pathlib import Path
from scipy.special import ndtr

from jesterTOV.inference.config.schema import PulsarDipoleLikelihoodConfig
from jesterTOV.inference.likelihoods.factory import create_likelihood
from jesterTOV.inference.likelihoods.pulsar_dipole import PulsarDipoleLikelihood
from jesterTOV.inference.config.parser import load_config


def test_example_config_and_retained_sampled_targets():
    pytest.importorskip("blackjax.ns")
    from jesterTOV.inference.run_inference import determine_keep_names, setup_prior

    example = Path(__file__).parents[3] / "examples/inference/pulsar_dipole"
    config = load_config(example / "config.yaml")
    config.prior.specification_file = str(example / "prior.prior")
    prior, fixed = setup_prior(config)
    names = determine_keep_names(config, prior, fixed)
    assert names is not None
    assert {"beta_ST", "log10_abs_alpha0"}.issubset(names)
    assert isinstance(create_likelihood(config.likelihoods[1]), PulsarDipoleLikelihood)


def test_fixed_alpha_configuration_and_conflict(tmp_path):
    pytest.importorskip("blackjax.ns")
    from jesterTOV.inference.run_inference import (
        determine_keep_names,
        setup_prior,
        setup_transform,
    )

    example = Path(__file__).parents[3] / "examples/inference/pulsar_dipole"
    config = load_config(example / "config.yaml")
    config.tov.alpha_0_tgt = -1e-4
    original = (example / "prior.prior").read_text()
    prior_path = tmp_path / "prior.prior"
    prior_path.write_text(original)
    config.prior.specification_file = str(prior_path)
    prior, fixed = setup_prior(config)
    with pytest.raises(ValueError, match="conflicts with sampled"):
        setup_transform(
            config, prior, determine_keep_names(config, prior, fixed), fixed
        )

    prior_path.write_text(
        "\n".join(
            line
            for line in original.splitlines()
            if not line.startswith("log10_abs_alpha0")
        )
    )
    prior, fixed = setup_prior(config)
    transform = setup_transform(
        config, prior, determine_keep_names(config, prior, fixed), fixed
    )
    assert transform.fixed_params["alpha_0_tgt"] == -1e-4


def test_factory_and_six_selected_pulsars():
    lk = create_likelihood(PulsarDipoleLikelihoodConfig())
    assert set(lk.data) == {
        "J1012+5307",
        "J1738+0333",
        "J1909-3744",
        "J2222-0137",
        "J1913+1102",
        "J0737-3039A",
    }


def test_zero_dipole_analytic_and_jit():
    lk = PulsarDipoleLikelihood()
    mass = jnp.linspace(0.1, 2.4, 101)
    params = {
        "masses_EOS": mass,
        "q": jnp.zeros_like(mass),
        "beta_ST": jnp.array(-5.0),
        "alpha_0_tgt": jnp.array(1e-100),
    }
    actual = jax.jit(lk.evaluate)(params)
    expected = 0.0
    for (mp, sp, mc, sc, _, _, excess, error), wd in lk.data.values():
        lo, hi = (0.0, 1.5) if wd else (0.2, 2.4)
        gp = (ndtr((2.4 - mp) / sp) - ndtr((0.2 - mp) / sp)) / 2.2
        gc = (ndtr((hi - mc) / sc) - ndtr((lo - mc) / sc)) / (hi - lo)
        expected += (
            np.log(gp * gc)
            - 0.5 * (excess / error) ** 2
            - np.log(error * 1e-15 * np.sqrt(2 * np.pi))
        )
    assert float(actual) == pytest.approx(expected, abs=1e-6)


def test_target_forms_and_invalid_curve():
    lk = PulsarDipoleLikelihood()
    mass = jnp.linspace(0.1, 2.4, 101)
    base = {"masses_EOS": mass, "q": 0.001 + 0.002 * mass, "beta_ST": jnp.array(-5.0)}
    a = lk.evaluate({**base, "log10_abs_alpha0": jnp.array(-4.0)})
    b = lk.evaluate({**base, "alpha_0_tgt": jnp.array(-1e-4)})
    c = lk.evaluate({**base, "phi_inf_tgt": jnp.array(2e-5)})
    np.testing.assert_allclose([a, b], [c, c], rtol=1e-12)
    invalid = lk.evaluate(
        {
            **base,
            "masses_EOS": mass.at[20].set(jnp.nan),
            "alpha_0_tgt": jnp.array(-1e-4),
        }
    )
    assert float(invalid) == -600000.0
