# GalSyn

<div align="center">
  <img src="galsyn_logo.png" width="300">
</div>

<div align="center">
  <img src="docs/figures/idealized_images1.png" width="800">
</div>


**GalSyn** is a modular Python package designed for generating realistic synthetic spectrophotometric 
observations of galaxies from hydrodynamical simulation data. By employing particle-by-particle spectral modeling to 
3D data from hydrodynamical simulation such as IllustrisTNG and EAGLE, GalSyn enables the generation of realistic 
synthetic spectrophotometric data cubes, including broadband imaging and Integral Field Unit (IFU) spectroscopy. 
Beyond light synthesis, the tool produces comprehensive 2D physical property maps of the stellar populations, gas, 
and dust, as well as the decoupled kinematics of both stellar and gaseous components. 

A core philosophy of GalSyn is providing extensive flexibility over the physical ingredients involved in the 
synthesis procedure. This includes highly flexible control over the stellar population synthesis (SPS) modeling, 
and customize underlying components such as Initial Mass Functions (IMFs), stellar isochrones (e.g., MIST, Padova, BaSTI), 
stellar spectral libraries (e.g., MILES, BaSeL), and binary stellar evolution (BPASS). Furthermore, GalSyn implements 
highly flexible analytical dust attenuation models, allowing users to choose between fixed empirical laws or dynamic 
prescriptions with variable UV bump strengths and power-law slopes.

While traditional radiative transfer codes offer high physical rigor, they are often computationally intensive and 
offer limited flexibility regarding stellar population choices. GalSyn is built for computational efficiency and 
highly flexible user control, allowing for large-scale population studies and systematic exploration of how different 
physical assumptions (like IMF or dust laws) impact emergent galaxy light.

For more detailed information about the physical ingredients and algorithms, please see [Abdurro'uf et al. (2026)](https://ui.adsabs.harvard.edu/abs/2026arXiv260323986A/abstract).


## Installation

### Installing stable version

GalSyn is available as a package on PyPI and can be installed by executing the following command:

```
pip install galsyn
```

### Installing development version

If you want to install the most recent version of GalSyn, you can clone it from its GitHub repository and install:

```
git clone https://github.com/aabdurrouf/GalSyn.git
cd GalSyn
python -m pip install .
```

### Additional (optional) packages

GalSyn requires Python 3.9 or newer. The core dependencies (NumPy, SciPy, Astropy, h5py, joblib, tqdm, tqdm_joblib, and requests) are installed automatically. The packages below are not installed by default because they are only needed for specific tasks:

- **SPS engine** (needed to generate SSP grid files, or to run the synthesis with on-the-fly SPS calls when no precomputed SSP grid file is provided). Install at least one of them:
  - [python-fsps](https://dfm.io/python-fsps/current/) for the FSPS engine: `pip install fsps`
  - [Bagpipes](https://bagpipes.readthedocs.io/en/latest/) for the Bagpipes engine: `pip install bagpipes`
- **Matplotlib** (plotting in the example notebooks and tutorials): `pip install matplotlib`
- **Pandeia engine** (only for the JWST NIRSpec IFU sensitivity estimate in the IFU observation example)
- **illustris_python** (only for the galaxy sample selection example)

## Citation
If you use this code for your research, please reference [Abdurro'uf et al. (2026)](https://ui.adsabs.harvard.edu/abs/2026arXiv260323986A/abstract):

```
@ARTICLE{2026arXiv260323986A,
       author = {{Abdurro'uf} and {Ferguson}, Henry C. and {Salim}, Samir and {Iyer}, Kartheik G. and {Bradley}, Larry D. and {Coe}, Dan and {Saputra Haryana}, Novan and {Hassan}, Sultan and {Jung}, Intae and {Khullar}, Gourav and {Morishita}, Takahiro and {Mowla}, Lamiya},
        title = "{GalSyn I: A Forward-Modeling Framework for Synthetic Galaxy Observations from Hydrodynamical Simulations and First Data Release from IllustrisTNG}",
      journal = {arXiv e-prints},
     keywords = {Astrophysics of Galaxies},
         year = 2026,
        month = mar,
          eid = {arXiv:2603.23986},
        pages = {arXiv:2603.23986},
archivePrefix = {arXiv},
       eprint = {2603.23986},
 primaryClass = {astro-ph.GA},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2026arXiv260323986A},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
``` 

## Updates 

### 2026-11-29 (v0.2.0)
- **AGN emission (new, off by default).** `gs.include_agn = True` adds the accretion-disk emission (empirical quasar template) and the dusty-torus obscuration of the black hole particles in the simulation file (`bh` group; for TNG use `include_bh=True` when downloading the cutout). Outputs: `AGN_NODUST_<filter>`, `AGN_DUST_<filter>`, `AGN_L_ABS` and the `AGN_TABLE` extension. Validated with the FSPS backend. See the *AGN Emission* tutorial.
- **Dust emission (new, off by default).** `gs.add_dust_emission = True` re-emits the light absorbed by dust with the Draine & Li (2007) models, with a dust-heating law calibrated against SKIRT. It also switches on the infrared emission of the AGN torus. It needs an SSP grid that extends to the far-infrared. Outputs: `DUSTEM_<filter>` and `DUSTEM_*` maps. Validated with the FSPS backend. See the *Dust Emission* tutorial.
- **Calibrated dust attenuation (new default).** `dust_method = 'los_physical'` (line-of-sight attenuation with a physical law calibrated against SKIRT radiative transfer) and `bc_method = 'covering'` (birth clouds as a covering screen, `bc_fcov = 0.26`) are now the defaults. The earlier recipes remain: set `gs.dust_method = 'los'` (or `'sfr_AV'`) and `gs.bc_method = 'power_law'` to reproduce earlier cubes.
- **Flux-conserving rebinning.** Rebinning from the working grid to the output pixels, and in `observe`, now uses exact area overlap, which conserves the flux of point sources.
- **Faster synthesis.** Band fluxes through pre-computed filter weights, vectorised processing of the stars of a pixel, and a persistent cache of the SSP grid.
- **Black hole data.** `make_sim_file_from_tng_data` stores black holes in a `bh` group and unwraps galaxies that straddle the periodic box edge. `append_tng_particles` now writes black holes in the same layout (`mass`, `mdot` and `mdot_edd` in Msun/yr, `hsml`, `id`); `bh` groups appended with v0.1.9 are still read.
- **Removed.** On-the-fly SSP generation: `ssp_filepath` is now required, and `use_precomputed_ssp` and the IMF properties of `GalaxySynthesizer` (`imf_type`, `imf_upper_limit`, `imf_lower_limit`, `imf1`, `imf2`, `imf3`, `vdmc`, `mdave`) are gone, as are the IMF entries of `config.py`. The IMF is set when the SSP grid is generated.
- **IGM default.** `igm_type` now defaults to 1 (Inoue et al. 2014).

### 2026-10-18 (v0.1.9)
- **Appending particles to existing files.** New functions in `simutils_tng`: `append_particles_to_cutout` fetches extra particle types or fields for a TNG cutout that was already downloaded, `append_particles_to_sim_file` adds them to an existing standardized simulation file without rebuilding it, and `append_tng_particles` does both in one call (by default it adds the black hole particles).

### 2026-10-09 (v0.1.8)
- **Lighter installation.** The list of required dependencies was trimmed, Python 3.9 or later is now required, and the installation guide explains how to install the optional packages (FSPS, Bagpipes).
- **Documentation.** Fixed the build of the API reference.

### 2026-10-08 (v0.1.7)
- **Line-of-sight (LOS) convention.** The LOS depth and LOS velocity are now measured along the axis pointing *away* from the observer (w = −z′ in the projection frame of Fig. 2). The projection frame itself, the viewing angles (polar, azimuth), and the image orientation are unchanged. The particle closest to the observer has LOS distance 0, with distances increasing away from the observer, as described in the paper, and the dust-attenuation step uses this definition to identify the gas in front of each star. LOS velocities are positive for receding material, consistent with `doppler_shift_spectrum`. Outputs generated with earlier versions may differ in resolved dust-attenuation maps and in the sign of the LOS-velocity maps. In our tests the impact on integrated attenuation was small.
- **New dust-attenuation maps** (FSPS and Bagpipes backends):
  - `EFF_A_REST_V`: effective rest-frame V-band attenuation, A = −2.5 log10(ΣL_dust / ΣL_no-dust), summed over all stars in a pixel (unattenuated stars count as A = 0), using the total spectrum (stellar continuum + nebular emission).
  - `EFF_A_REST_V_CONT`: the same quantity for the stellar continuum only.
  - `DUST_MEAN_AV_ALLSTARS`: mean diffuse-dust A_V over all star particles in a pixel (unattenuated stars count as 0).
  - Luminosities are summed before the ratio is taken when maps are rebinned.
- **V-band filter.** The effective-attenuation maps use the Johnson–Cousins V transmission curve (`galsyn/data/johnson_cousins_V.txt`) with photon-counting weighting.
- **Removed maps.** `DUST_MEAN_AV` and `DUST_MEAN_TAUV` are no longer written; `EFF_A_REST_V` and `DUST_MEAN_AV_ALLSTARS` replace them. The `analyze_props` tutorial and Example 8 were updated accordingly.
- **Bagpipes backend.** Fixed an `UnboundLocalError` that occurred when a pixel in the working grid contained no star particles.
