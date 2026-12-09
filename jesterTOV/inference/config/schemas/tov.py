"""Pydantic models for TOV solver configuration."""

import math
from typing import Annotated, Literal, Union
from pydantic import ConfigDict, Discriminator, Field, model_validator

from ._base import JesterBaseModel


class BaseTOVConfig(JesterBaseModel):
    """Base configuration shared by all TOV solvers.

    Attributes
    ----------
    type : str
        TOV solver type identifier (discriminator field)
    min_nsat_TOV : float
        Minimum central density for TOV integration (units of nsat, default: 0.75)
    ndat_TOV : int
        Number of data points for TOV integration (default: 100)
    nb_masses : int
        Number of masses to sample (default: 100)
    stability_branch : Literal["default", "first"]
        Existing bounded branch selection (default) or only the first stable region.
    """

    model_config = ConfigDict(extra="forbid")

    type: str
    min_nsat_TOV: float = Field(
        default=0.75,
        gt=0.0,
        description="Minimum central density for TOV integration in units of nsat",
    )
    ndat_TOV: int = Field(
        default=100,
        gt=0,
        description="Number of data points for TOV integration",
    )
    nb_masses: int = Field(
        default=100,
        gt=0,
        description="Number of masses to sample when constructing the M-R-Λ family",
    )
    stability_branch: Literal["default", "first"] = Field(
        default="default",
        description="Preserve existing bounded stable-branch selection (default), "
        "or retain only the first stable region through its maximum mass (first).",
    )


class GRTOVConfig(BaseTOVConfig):
    """Configuration for the standard General Relativity TOV solver.

    This is the default solver. No additional parameters beyond those
    in BaseTOVConfig are required.

    Attributes
    ----------
    type : Literal["gr"]
        TOV solver type identifier
    """

    type: Literal["gr"] = "gr"  # type: ignore[override]  # Literal["gr"] ⊂ str


class ScalarTensorTOVConfig(BaseTOVConfig):
    """Configuration for the Scalar-Tensor TOV solver.

    Attributes
    ----------
    type : Literal["scalar_tensor"]
        TOV solver type identifier
    beta_ST : float
        Scalar-tensor coupling parameter (default: 0.0)
    phi_inf_tgt : float | None
        Optional override for the asymptotic scalar field target.
    alpha_0_tgt : float | None
        Optional override for the weak-field scalar coupling target
        (``alpha_0 = beta_ST * phi_inf_tgt``, mutually exclusive with
        ``phi_inf_tgt``).
    phi_c : float
        Central scalar field value (default: 1.0)
    calculate_tidal : bool
        Whether to compute tidal deformability (k2 and related quantities).
        Set to False to save computational resources when tidal calculations
        are not needed (e.g., for M-R constraints only). (default: True)
    """

    type: Literal["scalar_tensor"] = "scalar_tensor"  # type: ignore[override]

    beta_ST: float = Field(
        default=0.0, description="Scalar-tensor coupling parameter beta_ST"
    )
    phi_inf_tgt: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional target asymptotic scalar field override",
    )
    alpha_0_tgt: float | None = Field(
        default=None,
        description="Optional target weak-field scalar coupling alpha_0 = beta_ST * phi_inf_tgt (mutually exclusive with phi_inf_tgt)",
    )
    shooting_tol: float = Field(
        default=1e-5,
        gt=0.0,
        le=1e-2,
        description="Residual tolerance across shooting, recovery, and repair; for target fields below 1e-4, five percent of the target is used instead.",
    )
    phi_c: float = Field(default=1.0, description="Central scalar field value")
    calculate_tidal: bool = Field(
        default=True,
        description="Whether to compute tidal deformability (k2 and related quantities). "
        "Set to False to save computational resources when tidal calculations "
        "are not needed (e.g., for M-R constraints only).",
    )

    @model_validator(mode="after")
    def validate_scalar_target(self) -> "ScalarTensorTOVConfig":
        """Validate that at most one finite, nonzero scalar target is set."""
        if self.alpha_0_tgt is not None and (
            not math.isfinite(self.alpha_0_tgt) or self.alpha_0_tgt == 0.0
        ):
            raise ValueError("alpha_0_tgt must be finite and nonzero")
        if self.phi_inf_tgt is not None and self.alpha_0_tgt is not None:
            raise ValueError(
                "Cannot specify both phi_inf_tgt and alpha_0_tgt in tov configuration"
            )
        return self


class AnisotropyTOVConfig(BaseTOVConfig):
    """Configuration for the post-TOV solver with beyond-GR corrections.

    The six theory parameters (``lambda_BL``, ``lambda_DY``, ``lambda_HB``,
    ``gamma``, ``alpha``, ``beta``) are specified in the prior file, not here.
    Any subset of them may be sampled; the rest default to the GR limit.

    Attributes
    ----------
    type : Literal["anisotropy"]
        TOV solver type identifier
    """

    type: Literal["anisotropy"] = "anisotropy"  # type: ignore[override]  # Literal["anisotropy"] ⊂ str


TOVConfig = Annotated[
    Union[GRTOVConfig, AnisotropyTOVConfig, ScalarTensorTOVConfig],
    Discriminator("type"),
]
