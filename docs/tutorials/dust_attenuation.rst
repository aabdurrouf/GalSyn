Calibrated Dust Attenuation
===========================

Since version 0.2.0 the default diffuse-dust recipe of ``GalaxySynthesizer`` is ``dust_method = 'los_physical'``:
a line-of-sight method whose per-star attenuation law was calibrated against SKIRT radiative transfer of TNG50 galaxies.
The two earlier methods remain available.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``dust_method``
     - Description
   * - ``'los_physical'``
     - (Default) Line-of-sight column of cold gas in front of each star, converted to an attenuation curve with a physical
       law (dust grain table, mixed star-dust geometry, viewing-angle term). It does not use ``dust_law``, ``dust_index`` or
       ``scale_dust_redshift``.
   * - ``'los'``
     - Line-of-sight column with the analytical attenuation curves set by ``dust_law`` (see :doc:`run_synthesis`).
   * - ``'sfr_AV'``
     - :math:`A_V` of a pixel from its SFR surface density. Without ``av_sfrden_relation`` the built-in relation that emerges
       from ``'los_physical'`` is used.

Birth clouds are set by ``bc_method``: ``'covering'`` (default; a covering screen calibrated against SKIRT with MAPPINGS-III
star-forming regions, covering fraction ``bc_fcov = 0.26``) or ``'power_law'`` (the earlier recipe with ``dust_eta`` and
``dust_index_bc``).

.. code-block:: python

    from galsyn import GalaxySynthesizer

    gs = GalaxySynthesizer(sim_file, z=z, filters=filters, filter_transmission_path=filter_transmission_path)
    gs.ssp_filepath = ssp_filepath

    gs.dust_method = 'los_physical'      # default
    gs.bc_method = 'covering'            # default
    gs.bc_fcov = 0.26                    # default

    # optional: other dust grains (table file in galsyn/data or a path), or no viewing-angle term
    # gs.physical_dust_params = {'grain': 'grain_wd01_smc.txt'}
    # gs.physical_dust_params = {'inclination_term': False}

    gs.run_synthesis()

To reproduce cubes made with earlier versions, set the earlier recipe explicitly:

.. code-block:: python

    gs.dust_method = 'los'
    gs.bc_method = 'power_law'

The calibration was made with ``smoothing_length = 0.15`` kpc; a warning is printed for other values.

.. note::

   ``GalaxySynthesizer`` now always reads the SSP spectra from a pre-computed grid (``ssp_filepath`` is required, see
   :doc:`ssp_grids`). The IMF is set when the grid is generated, so the IMF properties of ``GalaxySynthesizer`` and
   ``use_precomputed_ssp`` were removed. The default IGM absorption model is Inoue et al. (2014) (``igm_type = 1``).
