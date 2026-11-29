AGN Emission
============

GalSyn can add the emission of active galactic nuclei (AGN) from the black hole particles of the simulation: the accretion
disk (rest-frame UV to near-infrared) and the dusty torus. The AGN module is off by default. It was validated with the FSPS backend.

Black hole particles
--------------------

The simulation file needs a ``bh`` group. For IllustrisTNG, request the black hole particles when downloading the cutout;
``make_sim_file_from_tng_data`` then stores them:

.. code-block:: python

    from galsyn.simutils_tng import download_cutout_subhalo_hdf5, make_sim_file_from_tng_data

    download_cutout_subhalo_hdf5(snap_number, subhalo_id, api_key=api_key, sim='TNG50-1', name=cutout_name, include_bh=True)
    make_sim_file_from_tng_data(cutout_name, z, output_hdf5=sim_file, sim='TNG50-1')

For a simulation file that was made without black holes, ``append_tng_particles(sim_file, snap_number, subhalo_id, z)``
adds them. The ``bh`` group holds ``mass`` [:math:`M_\odot`], ``mdot`` and ``mdot_edd`` [:math:`M_\odot` yr\ :sup:`-1`],
``coords`` [kpc], ``vel`` [km/s] and ``hsml`` [kpc], and the attribute ``radiative_efficiency`` (0.2 for TNG). For other
simulations, pass these arrays to ``galsyn.utils.create_hdf5_file(..., bh=..., bh_attrs=...)``.

Model
-----

1. **Luminosity.** :math:`\lambda = \dot{M}/\dot{M}_{\rm Edd}`. :math:`L_{\rm bol} = \epsilon_r \dot{M} c^2` for
   :math:`\lambda \geq \lambda_{\rm crit} = 0.1` (thin disk), scaled by :math:`\lambda/\lambda_{\rm crit}` below (radiatively
   inefficient flow). Black holes fainter than ``lbol_min`` are inactive.
2. **Accretion disk.** Empirical quasar template (Temple, Hewett & Banerji 2021) with emission lines, normalised from
   :math:`L_{\rm bol}` with the Netzer (2019) bolometric correction. No emission below 912 Å.
3. **Placement.** Every active black hole is a point source on the working grid, with the same projection as the stars; in IFU
   mode its spectrum is Doppler shifted. The PSF is applied later by the ``observe`` module.
4. **Dust of the galaxy.** The AGN is attenuated by the cold gas column in front of it, with the same ``dust_method`` as the
   stars. Above an Eddington ratio (``host_clearing``) the column is capped, to mimic the clearing of nuclear gas by feedback.
5. **Torus.** A clumpy torus (Nenkova et al. 2008) with a random axis per black hole hides the disk on type-2 sight lines.
   The covering factor depends on the Eddington ratio (``torus_cover``). A fraction ``f_scatt`` of the disk light is scattered
   around the torus. The infrared emission of the torus is added only when dust emission is on (:doc:`dust_emission`).

The defaults of ``torus_cover``, ``host_clearing`` and ``f_scatt`` were calibrated against observed obscured fractions of AGN.

Usage
-----

.. code-block:: python

    from galsyn import GalaxySynthesizer

    gs = GalaxySynthesizer(sim_file, z=z, filters=filters, filter_transmission_path=filter_transmission_path)
    gs.ssp_filepath = ssp_filepath

    gs.include_agn = True
    gs.agn_params = {}                   # optional; missing keys take the defaults below
    gs.add_dust_emission = True          # optional; also switches on the torus emission

    gs.run_synthesis()

.. list-table:: Main keys of ``agn_params``
   :header-rows: 1
   :widths: 25 30 45

   * - Key
     - Default
     - Meaning
   * - ``eps_r``
     - from the simulation file (0.1 if absent)
     - Radiative efficiency.
   * - ``lambda_crit``, ``adaf``
     - 0.1, True
     - Transition between thin disk and radiatively inefficient flow.
   * - ``lbol_min``
     - 1e40 erg/s
     - Black holes below this luminosity are inactive.
   * - ``emission_lines``
     - True
     - Emission lines of the quasar template.
   * - ``attenuation``
     - ``'slab'``
     - Attenuation by the dust of the galaxy: ``'slab'`` (as for the stars) or ``'screen'``.
   * - ``torus_obscuration``
     - True
     - The torus hides the disk on type-2 sight lines.
   * - ``torus_cover``
     - ``'ricci17'``
     - Covering factor: calibrated step in Eddington ratio (0.85 below and 0.25 above log :math:`\lambda` = -1.25), ``'ricci17_orig'`` (Ricci et al. 2017), or a number.
   * - ``host_clearing``
     - ``{'log_edd': -2.0, 'av_max': 0.1}``
     - Above this log Eddington ratio the :math:`A_V` of the galaxy toward the black hole is at most ``av_max``; None = off.
   * - ``f_scatt``
     - 0.01
     - Scattered fraction of the disk light for type-2 black holes; 0 = off.
   * - ``torus_axis``, ``torus_seed``
     - ``'random'``, 0
     - Torus axis: ``'random'``, ``'gas_spin'`` or a vector.
   * - ``torus_norm``
     - ``'empirical'``
     - Torus infrared luminosity from the observed 6 µm to bolometric relation, or ``'covering'`` (all absorbed light re-emitted).

See ``galsyn.agn`` in the API reference for all keys.

Outputs
-------

* ``NODUST_<filter>``, ``DUST_<filter>`` and the spectra include the AGN.
* ``AGN_NODUST_<filter>`` and ``AGN_DUST_<filter>``: images of the AGN only (intrinsic, and behind the torus and the dust of the galaxy).
* ``AGN_L_ABS``: AGN luminosity absorbed by the dust of the galaxy [erg/s].
* ``AGN_TABLE``: one row per black hole (mass, accretion rate, Eddington ratio, :math:`L_{\rm bol}`, pixel position, :math:`A_V`,
  torus covering factor and type).
