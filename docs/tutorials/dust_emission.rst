Dust Emission
=============

GalSyn can re-emit the light absorbed by dust in the infrared with the Draine & Li (2007) models. Dust emission is off by
default; with it off the outputs are the same as without the module. It was validated with the FSPS backend.

How it works
------------

For every pixel of the working grid:

1. The absorbed luminosity is summed over the stars (birth clouds and diffuse ISM separately) and, if the AGN module is on,
   the AGN light absorbed by the dust of the galaxy.
2. The dust mass is ``dtm`` times the metal mass of the cold gas in the pixel (the same cold gas as used for the attenuation).
3. The mean radiation field :math:`\langle U \rangle = L_{\rm abs} / (P_0 M_{\rm dust})` and the birth-cloud share of the absorbed
   light set the Draine & Li (2007) parameters :math:`U_{\rm min}` and :math:`\gamma`. :math:`q_{\rm PAH}` follows the metallicity
   of the cold gas.
4. A dust-heating law calibrated against SKIRT radiative transfer (keys ``k0``, ``heat_kernel_kpc``, ``bc_hot_fraction``, ``u_bc``)
   spreads the absorbed energy over nearby dust and splits the birth-cloud energy between hot and cold dust.
5. Heating by the CMB and the contrast against the CMB are included (da Cunha et al. 2013).

The emission is drawn from a pre-computed grid (``galsyn/data/dl07_dust_emission_grid.npz``), so the extra run time is small.

SSP grid
--------

The SSP grid must cover the infrared. Generate it with a wavelength range that extends to the far-infrared
(e.g. 500 Å to 1 cm; see :doc:`ssp_grids`) and include the infrared filters in ``filters``.

Usage
-----

.. code-block:: python

    from galsyn import GalaxySynthesizer

    gs = GalaxySynthesizer(sim_file, z=z, filters=filters, filter_transmission_path=filter_transmission_path)
    gs.ssp_filepath = ssp_filepath_full_range

    gs.add_dust_emission = True
    gs.dust_emission_params = {}         # optional; missing keys take the defaults below

    gs.run_synthesis()

.. list-table:: Keys of ``dust_emission_params``
   :header-rows: 1
   :widths: 25 20 55

   * - Key
     - Default
     - Meaning
   * - ``dtm``
     - 0.3
     - Dust-to-metal mass ratio.
   * - ``qpah``
     - ``'draine07'``
     - :math:`q_{\rm PAH}(Z)` relation, a constant [%], or ``{'zsol': [...], 'qpah': [...]}``.
   * - ``cold_gas_logT``
     - 3.9
     - Cold gas: star-forming, or log T below this value.
   * - ``borrow_radius_kpc``
     - None
     - Pixels with absorbed light but no cold gas use the dust of the nearest pixels with cold gas: None = any distance, a number = largest radius [kpc], 0 = off.
   * - ``cmb_heating``, ``cmb_contrast``
     - True
     - Heating by the CMB and observed contrast against it.
   * - ``agn_ir_attenuation``
     - True
     - Infrared extinction law for the AGN beyond 2.2 µm.
   * - ``dl07_extended``
     - True
     - :math:`U_{\rm min}` grid extended to 0.01-1e4 (False: 0.1-25 of the original tables).
   * - ``ir_rest_wave_max``, ``ir_dex_step``
     - 1e7 Å, 1/250
     - IFU mode: the output wavelength grid is extended, log-spaced, to this rest-frame wavelength.
   * - ``k0``
     - 0.644
     - Dust-heating law: the diffuse dust is heated by ``k0`` :math:`\langle U \rangle`.
   * - ``heat_kernel_kpc``
     - 0.5
     - Width (sigma) of the kernel that spreads the absorbed energy [kpc]; 0 = off.
   * - ``bc_hot_fraction``
     - 0.767
     - Share of the birth-cloud absorbed light that goes to the hot (power-law) dust component.
   * - ``u_bc``
     - 0.265
     - Radiation field of the cold birth-cloud dust.

Outputs
-------

With dust emission on, the dust-attenuated images ``DUST_<filter>`` and spectra ``OBS_SPEC_DUST`` include the dust emission.
In addition the FITS file holds:

* ``DUSTEM_<filter>``: images of the dust emission only.
* Maps ``DUSTEM_L_ABS_DIFFUSE``, ``DUSTEM_L_ABS_BC``, ``DUSTEM_L_ABS_AGN``, ``DUSTEM_L_IR`` [:math:`L_\odot`],
  ``DUSTEM_M_DUST`` [:math:`M_\odot`], ``DUSTEM_UMIN``, ``DUSTEM_GAMMA``, ``DUSTEM_QPAH`` and ``DUSTEM_U_MEAN``.
* Keywords ``DUSTEM`` and ``DE_*`` in the primary header with the settings and the energy budget.

In IFU mode the wavelength grid is no longer linear beyond ``rest_wave_max``; read it from the ``WAVELENGTH_GRID`` extension.
