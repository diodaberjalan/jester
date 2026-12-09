"""Mass-marginalized pulsar dipole likelihood for scalar-tensor gravity."""

import jax.numpy as jnp
from jaxtyping import Array, Float

from jesterTOV.inference.base.likelihood import LikelihoodBase
from ._pulsar_dipole_core import PulsarDipoleLikelihood as _DipoleCore


def _prepare_curve(m: Array, q: Array) -> tuple[Array, Array, Array]:
    """Retain the same stable-branch knots as the sandbox calculation."""
    low = 0.2
    positions = jnp.arange(m.size)
    last = jnp.argmax(m)
    first = jnp.maximum(jnp.argmax(m >= low) - 1, 0)
    active = (positions[:-1] >= first) & (positions[:-1] < last)
    valid = (
        jnp.all(jnp.isfinite(m) & jnp.isfinite(q))
        & (first < last)
        & (m[first] <= low)
        & (low < m[last])
        & jnp.all(jnp.where(active, jnp.diff(m) > 0, True))
    )
    shifted = positions - (m.size - 1 - last)
    index = jnp.maximum(first, shifted)
    mass = jnp.where(shifted >= first, m[index], m[first] + (shifted - first) * 0.001)
    return mass, q[index], valid


class PulsarDipoleLikelihood(LikelihoodBase):
    r"""Six pulsar constraints using the sandbox mass integration model.

    The binary parameters and references for the adopted values are in the
    adjacent ``pulsar_dipole_data.csv``. The neutron-star mass prior is
    uniform from 0.2 solar masses to the maximum supported family mass;
    white-dwarf masses use a uniform prior from 0 to 1.5 solar masses.
    """

    def __init__(self) -> None:
        self._core = _DipoleCore(ns_min=0.2, wd_bounds=(0.0, 1.5))
        self._data = self._core.systems
        self._model = {"nodes": 65, "sigma_cut": 8.0}

    def evaluate(self, params: dict[str, Float]) -> Float:
        """Evaluate the summed log likelihood on a scalar-tensor family."""
        mass, charge, valid = _prepare_curve(params["masses_EOS"], params["q"])
        beta = jnp.asarray(params["beta_ST"])
        if "log10_abs_alpha0" in params:
            alpha = jnp.where(beta < 0, -1.0, 1.0) * 10.0 ** params["log10_abs_alpha0"]
        elif "alpha_0_tgt" in params:
            alpha = jnp.asarray(params["alpha_0_tgt"])
        else:
            alpha = beta * jnp.asarray(params.get("phi_inf_tgt", 1e-3))
        value = self._core.evaluate(mass, charge, alpha)
        return jnp.where(
            valid, value, self._core.penalty_value * len(self._core.systems)
        )
