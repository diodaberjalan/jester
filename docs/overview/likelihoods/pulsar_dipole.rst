Pulsar dipole radiation
=======================

The ``pulsar_dipole`` likelihood constrains scalar-tensor models using six
binary pulsars. The adjacent package CSV gives the numerical inputs and links
to their sources. Five systems use the values reported by
`Zhao et al. (2022) <https://arxiv.org/abs/2201.03771>`_; J1913+1102 uses
the updated timing of `Miao et al. (2026) <https://arxiv.org/abs/2606.19276>`_.
Some table values are derived rather than directly measured. In particular,
the J1012+5307 and J1738+0333 pulsar masses are derived from mass ratios and
white-dwarf models, and some other masses assume GR. J1913+1102's excess is
the difference of the intrinsic and GR-predicted decay in the NE2001 column;
its 6.02 uncertainty is the sandbox's symmetrized quadrature estimate.

The model integrates independent Gaussian mass measurements against uniform
mass priors, then evaluates a Gaussian likelihood for the excess orbital
decay. It uses 65 trapezoid nodes per mass, an eight-sigma integration window,
neutron-star masses from 0.2 solar masses to the family maximum and white
dwarf masses from 0 to 1.5 solar masses. The predicted dipole term is

.. math::

   \dot P_b^{\rm dip} = -\frac{4\pi^2 T_\odot}{P_b(1+\alpha_0^2)}
       \frac{1+e^2/2}{(1-e^2)^{5/2}}\frac{m_p m_c}{m_p+m_c}
       (\alpha_p-\alpha_c)^2.

For white dwarfs the companion coupling is approximated by :math:`\alpha_0`.
The neutron-star charges are interpolated on the scalar-tensor family.
The sampled ``log10_abs_alpha0`` uses the sign of ``beta_ST`` as in the
solver. A fixed ``tov.alpha_0_tgt`` instead supplies its signed value.

The individual Gaussian mass approximations ignore correlations, including
those induced by shared timing data. Do not separately count the same
measurements in another radio likelihood without accounting for overlap.
The six values and quadrature choices reproduce the sandbox model and are
not a full timing likelihood.
