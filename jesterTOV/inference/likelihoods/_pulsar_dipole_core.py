"""JAX reference for the mass-marginalized pulsar dipole likelihood."""

import csv
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm


DATA = Path(__file__).with_name("pulsar_dipole_data.csv")
T_SUN_SECONDS = 4.925490947e-6  # G_N M_sun / c^3
COMPANION_IDS = {
    "J0737-3039A": "J0737-3039B",
    "J1913+1102": "J1913+1102COMPANION",
}


@lru_cache(maxsize=1)
def _load_rows() -> tuple[dict[str, str], ...]:
    with DATA.open(newline="") as stream:
        return tuple(csv.DictReader(stream))


def _object_id(name: str) -> str:
    return "".join(name.upper().replace("−", "-").split()).removeprefix("PSR")


def _mass_grid(
    observation: jax.Array,
    lower: float | jax.Array,
    upper: float | jax.Array,
    grid: jax.Array,
    log_weights: jax.Array,
    sigma_cut: float,
) -> tuple[jax.Array, jax.Array]:
    mean, sigma = observation
    start = jnp.maximum(lower, mean - sigma_cut * sigma)
    stop = jnp.minimum(upper, mean + sigma_cut * sigma)
    overlap = stop > start
    start = jnp.where(overlap, start, lower)
    stop = jnp.where(overlap, stop, upper)
    mass = start + (stop - start) * grid
    log_dm = jnp.log((stop - start) / (grid.size - 1))
    return mass, log_weights + log_dm + norm.logpdf(mass, mean, sigma) - jnp.log(
        upper - lower
    )


class PulsarDipoleLikelihood:
    """Evaluate the CSV likelihood on a supplied physical stable-branch curve."""

    def __init__(
        self,
        *,
        ns_min: float,
        wd_bounds: tuple[float, float],
        radio_objects: tuple[str, ...] = (),
        nodes: int = 65,
        sigma_cut: float = 8.0,
        penalty_value: float = -1e5,
    ) -> None:
        if not (0 < ns_min < float("inf")):
            raise ValueError("ns_min must be a positive finite mass")
        wd_min, wd_max = wd_bounds
        if not (0 <= wd_min < wd_max < float("inf")):
            raise ValueError("wd_bounds must be ordered finite nonnegative masses")
        if not isinstance(nodes, int) or nodes < 2:
            raise ValueError("nodes must be an integer >= 2")
        if not (0 < sigma_cut < float("inf")):
            raise ValueError("sigma_cut must be positive and finite")

        self.ns_min = ns_min
        self.wd_bounds = wd_bounds
        self.sigma_cut = sigma_cut
        self.penalty_value = penalty_value
        self.grid = jnp.linspace(0.0, 1.0, nodes)
        self.log_weights = jnp.zeros_like(self.grid).at[0].set(-jnp.log(2.0))
        self.log_weights = self.log_weights.at[-1].set(-jnp.log(2.0))
        self.systems: dict[str, tuple[tuple[float, ...], bool]] = {}
        self.skipped: list[str] = []
        radio_ids = {_object_id(name) for name in radio_objects}
        for row in _load_rows():
            name = row["pulsar"]
            if name in radio_ids or COMPANION_IDS.get(name) in radio_ids:
                self.skipped.append(name)
                continue
            observations = (
                float(row["mp_msun"]),
                float(row["mp_sigma_msun"]),
                float(row["mc_msun"]),
                float(row["mc_sigma_msun"]),
                float(row["pb_days"]),
                float(row["eccentricity"]),
                float(row["pbdot_excess_fs_per_s"]),
                float(row["pbdot_excess_sigma_fs_per_s"]),
            )
            self.systems[name] = (observations, row["companion_type"] == "WD")
        if self.systems:
            obs, is_wd = zip(*self.systems.values())
            obs = jnp.asarray(obs)
            e_squared = obs[:, 5] ** 2
            coefficient = (
                4
                * jnp.pi**2
                * T_SUN_SECONDS
                / (86400 * obs[:, 4])
                * (1 + e_squared / 2)
                / (1 - e_squared) ** 2.5
            )
            wd_mass, wd_weight = jax.vmap(
                lambda measurement: self._grid(measurement, wd_min, wd_max)
            )(obs[:, 2:4])
            self._data = (
                obs[:, :2],
                obs[:, 2:4],
                obs[:, 6:] * 1e-15,
                coefficient,
                jnp.asarray(is_wd),
                wd_mass,
                wd_weight,
            )

    def _grid(
        self, observation: jax.Array, lower: float | jax.Array, upper: float | jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return _mass_grid(
            observation, lower, upper, self.grid, self.log_weights, self.sigma_cut
        )

    def log_likelihoods(
        self, mass_curve: jax.Array, coupling_curve: jax.Array, alpha0: float | jax.Array
    ) -> jax.Array:
        """Return log likelihoods in CSV order, with static shape under JIT."""
        if not self.systems:
            return jnp.zeros(0)
        if (
            mass_curve.ndim != 1
            or mass_curve.size < 2
            or coupling_curve.shape != mass_curve.shape
        ):
            raise ValueError("Expected matching, one-dimensional stellar curves")
        dtype = jnp.result_type(mass_curve, coupling_curve, alpha0, self.grid)
        masses = jnp.asarray(mass_curve, dtype=dtype)
        charge = jnp.asarray(coupling_curve, dtype=dtype)
        valid = (
            jnp.all(jnp.isfinite(masses) & jnp.isfinite(charge))
            & jnp.all(jnp.diff(masses) > 0)
            & (masses[0] <= self.ns_min)
            & (self.ns_min < masses[-1])
            & jnp.isfinite(alpha0)
        )
        safe_masses = jnp.linspace(
            self.ns_min, self.ns_min + 1, masses.size, dtype=dtype
        )
        masses = jnp.where(valid, masses, safe_masses)
        charge = jnp.where(valid, charge, 0)
        alpha0 = jnp.where(valid, alpha0, 0)

        def one_binary(_, observation):
            p_obs, c_obs, decay_obs, coefficient, is_wd, wd_mass, wd_weight = (
                observation
            )
            mp, log_wp = self._grid(p_obs, self.ns_min, masses[-1])
            ap = jnp.interp(mp, masses, charge)

            def white_dwarf(_):
                return (
                    wd_mass.astype(dtype),
                    wd_weight.astype(dtype),
                    jnp.full_like(mp, alpha0),
                )

            def neutron_star(_):
                mc, log_wc = self._grid(c_obs, self.ns_min, masses[-1])
                return mc, log_wc, jnp.interp(mc, masses, charge)

            mc, log_wc, ac = jax.lax.cond(is_wd, white_dwarf, neutron_star, None)
            reduced_mass = mp[:, None] * mc / (mp[:, None] + mc)
            prediction = (
                -coefficient * reduced_mass * (ap[:, None] - ac) ** 2 / (1 + alpha0**2)
            )
            observed, sigma = decay_obs
            value = logsumexp(
                log_wp[:, None] + log_wc + norm.logpdf(observed, prediction, sigma)
            )
            return None, jnp.where(valid, value, self.penalty_value)

        _, values = jax.lax.scan(one_binary, None, self._data)
        return values

    def per_binary(
        self, mass_curve: jax.Array, coupling_curve: jax.Array, alpha0: float | jax.Array
    ) -> dict[str, jax.Array]:
        values = self.log_likelihoods(
            jnp.asarray(mass_curve), jnp.asarray(coupling_curve), alpha0
        )
        return dict(zip(self.systems, values))

    def evaluate(
        self, mass_curve: jax.Array, coupling_curve: jax.Array, alpha0: float | jax.Array
    ) -> jax.Array:
        """Return one scalar suitable for JIT and outer particle batching."""
        return jnp.sum(self.log_likelihoods(mass_curve, coupling_curve, alpha0))
