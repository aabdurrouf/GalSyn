"""Light checks of the AGN and dust emission modules and of the black hole data layout (no SSP grid or simulation data needed)."""
import importlib.resources

import h5py
import numpy as np
import pytest

import galsyn
from galsyn import agn, simutils_tng
from galsyn.utils import create_hdf5_file

DATA_FILES = ['agn_disk_qsogen_thb21.hdf5', 'agn_torus_nenkova08_fsps.dat', 'dl07_dust_emission_grid.npz',
              'mappings3_bc_transmission.npz', 'sfr_av_los_physical.npz', 'grain_zubko04_bare_gr_s.txt']


@pytest.mark.parametrize('name', DATA_FILES)
def test_data_files_are_packaged(name):
    assert importlib.resources.files('galsyn').joinpath('data', name).is_file()


def test_default_settings():
    gs = galsyn.GalaxySynthesizer.__new__(galsyn.GalaxySynthesizer)
    for method in ('los', 'sfr_AV', 'los_physical'):
        gs.dust_method = method
    with pytest.raises(ValueError):
        gs.dust_method = 'unknown'


def test_agn_bolometric_luminosity():
    m_bh, eps_r = np.array([1e8, 1e8]), 0.2
    mdot_edd = agn.eddington_accretion_rate(m_bh, eps_r)
    mdot = mdot_edd * np.array([0.1, 1e-4])
    lam = agn.eddington_ratio(mdot, m_bh=m_bh, eps_r=eps_r)
    assert np.allclose(lam, [0.1, 1e-4])
    lbol, thin = agn.agn_bolometric_luminosity(mdot, lam, eps_r=eps_r)
    assert thin[0] and not thin[1]
    assert np.isclose(lbol[0], 0.1 * agn.eddington_luminosity(m_bh[0]))
    assert lbol[1] < 1e-4 * agn.eddington_luminosity(m_bh[1])


def _tiny_cutout(path, h=0.6774):
    with h5py.File(path, 'w') as f:
        g = f.create_group('PartType5')
        g['BH_Mass'] = np.array([1e-3, 2e-3])
        g['BH_Mdot'] = np.array([1e-4, 0.0])
        g['BH_MdotEddington'] = np.array([1e-3, 2e-3])
        g['BH_Hsml'] = np.array([1.0, 2.0])
        g['Coordinates'] = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        g['Velocities'] = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
        g['ParticleIDs'] = np.array([7, 8])


def _sim_file(path, bh=None, bh_attrs=None):
    one, vec = np.ones(1), np.zeros((1, 3))
    create_hdf5_file(str(path), one, one, one, one, vec, vec, one, one, one, one, vec, vec, one, bh=bh, bh_attrs=bh_attrs)


def test_appended_bh_matches_sim_file_layout(tmp_path):
    z, h = 1.0, 0.6774
    cutout, direct, appended = tmp_path / 'cutout.hdf5', tmp_path / 'direct.hdf5', tmp_path / 'appended.hdf5'
    _tiny_cutout(cutout)
    with h5py.File(cutout, 'r') as f:
        bh = simutils_tng.read_tng_bh_particles(f, z, cosmo_h=h)
    _sim_file(direct, bh=bh, bh_attrs={'radiative_efficiency': simutils_tng.TNG_BH_RADIATIVE_EFFICIENCY, 'source_sim': 'TNG'})
    _sim_file(appended)
    params = {'bhs': 'Coordinates,Velocities,BH_Mass,BH_Mdot,BH_MdotEddington,BH_Hsml,ParticleIDs'}
    simutils_tng.append_particles_to_sim_file(str(cutout), z, str(appended), params, cosmo_h=h)
    a, b = agn.load_bh_particles(str(direct)), agn.load_bh_particles(str(appended))
    assert set(a) == set(b)
    for key in a:
        if key != 'attrs':
            assert np.allclose(a[key], b[key]), key
    assert a['attrs']['radiative_efficiency'] == b['attrs']['radiative_efficiency']
    assert np.allclose(agn.compute_agn_properties(a)['L_bol'], agn.compute_agn_properties(b)['L_bol'])


def test_bh_group_of_version_0_1_9_is_read(tmp_path):
    path = tmp_path / 'old.hdf5'
    _sim_file(path)
    with h5py.File(path, 'a') as f:
        g = f.create_group('bh')
        g['bh_mass'] = np.array([1e8])
        g.create_dataset('bh_mdot', data=np.array([2e9])).attrs['units'] = 'Msun/Gyr'
        g.create_dataset('bh_mdot_edd', data=np.array([4e9])).attrs['units'] = 'Msun/Gyr'
        g['bh_hsml'] = np.array([0.5])
        g['coords'] = np.zeros((1, 3))
    bh = agn.load_bh_particles(str(path))
    assert np.allclose(bh['mass'], 1e8) and np.allclose(bh['mdot'], 2.0) and np.allclose(bh['mdot_edd'], 4.0)
    assert 'hsml' in bh and 'bh_mass' not in bh
