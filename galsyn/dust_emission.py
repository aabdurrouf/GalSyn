"""
Dust emission (thermal re-radiation of the absorbed stellar/nebular light) with the Draine & Li (2007) models, as used by FSPS.

The DL07 tables shipped with FSPS ($SPS_HOME/dust/dustem/DL07_MW3.1_{00..60}.dat; Milky-Way grain size distribution, 7 PAH mass
fractions q_PAH) give, for each of 22 values of U_min, two emission spectra per hydrogen nucleon (Jy cm^2 sr^-1 H^-1, 1 um - 1 cm):
    j_delta(U_min) : all dust heated by a single radiation field U = U_min (delta function),
    j_pl(U_min)    : dust heated by a power-law distribution dM/dU ~ U^-2 between U_min and U_max = 1e6.
FSPS (add_dust.f90) mixes them by dust MASS, j = (1 - gamma) j_delta + gamma j_pl, and normalizes the mixture to the absorbed
luminosity (energy balance). This module stores both components per unit dust mass, so that

    L_nu(lambda) = L_abs * [(1 - gamma) j_delta + gamma j_pl] / int[(1 - gamma) j_delta + gamma j_pl] dnu

reproduces FSPS (with linear interpolation in U_min; FSPS also re-attenuates the dust emission by the diffuse curve), and, because the components are per unit dust mass, the dust mass that
re-emits L_abs is  M_dust = L_abs / [(1 - gamma) L_delta + gamma L_pl]  (L_delta, L_pl in Lsun per Msun of dust).

Linking to the particle data (GalSyn): the mean radiation field heating the dust of a spaxel follows from energy balance,
    <U> = L_abs / (P0 M_dust),     P0 = absorbed (= emitted) power per unit dust mass at U = 1 (from the tables themselves),
and the power-law share of the dust LUMINOSITY is identified with the birth-cloud share of the absorbed luminosity,
    f_pl = L_abs,BC / L_abs.
`solve_umin_gamma` inverts (<U>, f_pl) -> (U_min, gamma) for the DL07 P(U); see its docstring.

The tables are per H nucleon; the conversion to dust mass uses M_dust/M_H = 0.01 for all q_PAH (the value FSPS assumes for the
MW3.1 models; DL07_MD_MH below).
"""
import os
import numpy as np

DL07_QPAH = np.array([0.47, 1.12, 1.77, 2.50, 3.19, 3.90, 4.58])      # PAH mass fraction [%] of the DL07_MW3.1_{00..60} files
DL07_UMIN = np.array([0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0,
                      2.5, 3.0, 4.0, 5.0, 7.0, 8.0, 12.0, 15.0, 20.0, 25.0])
DL07_UMAX = 1.0e6
DL07_MD_MH = 0.01                     # dust-to-hydrogen mass ratio of the MW3.1 models (FSPS convention, add_dust.f90)

_C_ANG = 2.99792458e18                # speed of light [A/s]
_M_H = 1.6735575e-24                  # mass of a hydrogen atom [g]
_MSUN = 1.98847e33                    # [g]
_LSUN = 3.828e33                      # [erg/s] (IAU 2015 nominal; FSPS uses 3.839e33, a 0.3% difference)

GRID_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'dl07_dust_emission_grid.npz')


def _lnu_integral(wave_ang, lnu, axis=-1):
    """int L_nu dnu over a wavelength grid [A] (positive)."""
    nu = _C_ANG / np.asarray(wave_ang, dtype=float)
    return -np.trapezoid(lnu, nu, axis=axis)


def build_dl07_grid(sps_home=None, out_file=GRID_FILE, md_mh=DL07_MD_MH, ext_umax=1.0e4, ext_per_dex=8, ext_correction='tapered', ext_umin=1.0e-2):
    """Read the DL07 tables shipped with FSPS, extend them beyond U_min = 25 (see `_extend_dl07`) and save the grid (.npz).

    Stored arrays (q = q_PAH index, u = U_min index; U_min[i_native : i_native + n_native] are the 22 DL07 tables, the rest the extensions
    below (`_extend_dl07_low`, down to ext_umin) and above (`_extend_dl07`, up to ext_umax)):
        wave_ang (n_w,)           wavelength [A], 1e4 - 1e8
        qpah (7,), umin (n_u,), i_native, n_native, umax, md_mh, ext_correction
        j_delta, j_pl (7, n_u, n_w) L_nu per unit dust mass [Lsun Hz^-1 Msun^-1]
        L_delta, L_pl (7, n_u)      int j dnu [Lsun Msun^-1]
        P0 (7,)                    L_delta / U_min averaged over the DL07 U_min [Lsun Msun^-1] (power per unit dust mass at U = 1)
    ext_umax = None or <= 25 (ext_umin = None or >= 0.1) skips the upper (lower) extension.
    """
    sps_home = sps_home or os.environ.get('SPS_HOME')
    if sps_home is None:
        raise RuntimeError('SPS_HOME is not set; pass sps_home=')
    # Jy cm^2 sr^-1 H^-1  ->  Lsun Hz^-1 per Msun of dust
    conv = 4.0 * np.pi * 1e-23 / _LSUN / (_M_H * md_mh / _MSUN)
    j_d, j_p = [], []
    for k in range(len(DL07_QPAH)):
        d = np.loadtxt(os.path.join(sps_home, 'dust', 'dustem', 'DL07_MW3.1_%d0.dat' % k), comments='#')
        if d.shape[1] != 1 + 2 * len(DL07_UMIN):
            raise ValueError('unexpected DL07 table layout: %s' % (d.shape,))
        wave = d[:, 0] * 1e4
        j_d.append(d[:, 1::2].T * conv); j_p.append(d[:, 2::2].T * conv)
    j_d, j_p = np.array(j_d), np.array(j_p)
    L_d, L_p = _lnu_integral(wave, j_d), _lnu_integral(wave, j_p)
    P0 = np.mean(L_d / DL07_UMIN[None, :], axis=1)
    umin = DL07_UMIN
    if ext_umax is not None and ext_umax > DL07_UMIN[-1]:
        u_ext, jd_e, jp_e = _extend_dl07(wave, j_d, j_p, P0, ext_umax, ext_per_dex, ext_correction)
        umin, j_d, j_p = np.concatenate([DL07_UMIN, u_ext]), np.concatenate([j_d, jd_e], axis=1), np.concatenate([j_p, jp_e], axis=1)
        L_d, L_p = _lnu_integral(wave, j_d), _lnu_integral(wave, j_p)
    i_native = 0
    if ext_umin is not None and ext_umin < DL07_UMIN[0]:
        u_lo, jd_l, jp_l = _extend_dl07_low(wave, j_d[:, :len(DL07_UMIN)], j_p[:, :len(DL07_UMIN)], P0, ext_umin, ext_per_dex)
        umin, j_d, j_p, i_native = np.concatenate([u_lo, umin]), np.concatenate([jd_l, j_d], axis=1), np.concatenate([jp_l, j_p], axis=1), len(u_lo)
        L_d, L_p = _lnu_integral(wave, j_d), _lnu_integral(wave, j_p)
    np.savez_compressed(out_file, wave_ang=wave, qpah=DL07_QPAH, umin=umin, i_native=i_native, n_native=len(DL07_UMIN), umax=DL07_UMAX, md_mh=md_mh,
                        ext_correction=str(ext_correction), j_delta=j_d.astype(np.float32), j_pl=j_p.astype(np.float32),
                        L_delta=L_d, L_pl=L_p, P0=P0)
    return out_file


EXT_BLEND_UM = (20.0, 60.0)      # blend between the PAH/stochastic regime (fixed shape) and the big-grain regime (shifted), in um
EXT_EXPONENT = 1.0 / 6.0         # big grains in equilibrium, beta = 2: T ~ U^(1/(4+beta))
EXT_CAL_PAIR = (2.5, 25.0)       # in-grid pair used for the residual correction (U ratio 10)
EXT_TAPER = (10.0, 40.0)         # 'tapered' correction: full up to U/25 = 10 (validated range), faded to zero at U/25 = 40, plain scaling beyond


def _scale_delta(lnu, wave, u0, u):
    """L_nu (per unit dust mass) of the delta component at U from the one at U0: the luminosity scales as U/U0;
    below EXT_BLEND_UM[0] the shape is kept, above EXT_BLEND_UM[1] the spectrum is shifted to shorter wavelength by
    s = (U/U0)^EXT_EXPONENT (nu L_nu(lambda; U) = (U/U0) nu L_nu(lambda s; U0)), linear blend in log lambda in between."""
    lw = np.log(wave)
    la, lb = np.log(EXT_BLEND_UM[0] * 1e4), np.log(EXT_BLEND_UM[1] * 1e4)
    wgt = np.clip((lb - lw) / (lb - la), 0.0, 1.0)
    y = lnu * (_C_ANG / wave)                                            # nu L_nu
    ys = np.interp(lw + EXT_EXPONENT * np.log(u / u0), lw, y * (1.0 - wgt), left=0.0, right=0.0)
    return (u / u0) * (y * wgt + ys) / (_C_ANG / wave)


def _extend_dl07(wave, j_d, j_p, P0, ext_umax, ext_per_dex, correction='tapered'):
    """Extension of the DL07 grid to U_min = 25 ... ext_umax (ext_per_dex nodes per dex), validated inside the grid in notebook dust_03.
    delta component: `_scale_delta` from the U_min = 25 table; correction 'tapered' (default) multiplies by (U/25)^(c(lambda) t), where
    c(lambda) = ln[true / scaled] / ln 10 for the in-grid pair 2.5 -> 25 (same q_PAH) and t = 1 up to U/25 = 10, falling linearly in log U to 0
    at U/25 = 40 (the correction pattern is tied to the position of the U = 25 peak, so it is not carried to much larger U);
    'none' = plain scaling. Each spectrum is then normalized to L = P0 U (emission linear in U, as in the tables).
    power law (dM/dU ~ U^-2 from U_min to U_max): exact recursion from the U_min = 25 table,
        N(U1) j_pl(U1) = N(25) j_pl(25) - int_25^U1 U^-2 j_delta(U) dU,   N(U) = 1/U - 1/U_max,
    with j_delta from the extension on a fine U grid (negative values from round-off are set to 0)."""
    if correction not in ('tapered', 'none'):
        raise ValueError("ext_correction must be 'tapered' or 'none'")
    u25 = DL07_UMIN[-1]; i25 = len(DL07_UMIN) - 1; ical = int(np.argmin(np.abs(DL07_UMIN - EXT_CAL_PAIR[0])))
    n = int(round(np.log10(ext_umax / u25) * ext_per_dex))
    u_ext = u25 * (ext_umax / u25) ** (np.arange(1, n + 1) / n)
    rcal = EXT_CAL_PAIR[1] / EXT_CAL_PAIR[0]

    def delta(q, u):
        p = _scale_delta(j_d[q, i25], wave, u25, u)
        if correction == 'tapered':
            pc, tc = _scale_delta(j_d[q, ical], wave, DL07_UMIN[ical], u25), j_d[q, i25]
            with np.errstate(divide='ignore', invalid='ignore'):
                c = np.where((pc > 0) & (tc > 0), np.log(tc / pc) / np.log(rcal), 0.0)
            r = u / u25
            t = np.clip(1.0 - np.log(r / EXT_TAPER[0]) / np.log(EXT_TAPER[1] / EXT_TAPER[0]), 0.0, 1.0)
            p = p * r ** (c * t)
        return p * P0[q] * u / _lnu_integral(wave, p)

    N = lambda u: 1.0 / u - 1.0 / DL07_UMAX
    nq = j_d.shape[0]
    jd_e, jp_e = np.zeros((nq, n, wave.size)), np.zeros((nq, n, wave.size))
    for q in range(nq):
        for k, u in enumerate(u_ext):
            jd_e[q, k] = delta(q, u)
            us = np.logspace(np.log10(u25), np.log10(u), max(50, int(200 * np.log10(u / u25)) + 2))
            jd_fine = np.array([delta(q, x) for x in us])
            integ = np.trapezoid(jd_fine / us[:, None], np.log(us), axis=0)        # int U^-2 j dU = int U^-1 j dlnU
            jp_e[q, k] = np.clip((N(u25) * j_p[q, i25] - integ) / N(u), 0.0, None)
    return u_ext, jd_e, jp_e


def _extend_dl07_low(wave, j_d, j_p, P0, ext_umin, ext_per_dex):
    """Extension of the DL07 grid below U_min = 0.1 down to ext_umin (ext_per_dex nodes per dex), validated inside the grid in notebook dust_07.
    delta component: `_scale_delta` from the U_min = 0.1 table (luminosity ~ U, big-grain spectrum shifted to longer wavelength by (U/0.1)^(1/6),
    PAH/stochastic part kept); plain scaling (the residual correction did not improve the downward in-grid tests); normalized to L = P0 U.
    power law: exact recursion from the U_min = 0.1 table, N(U1) j_pl(U1) = N(0.1) j_pl(0.1) + int_U1^0.1 U^-2 j_delta(U) dU.
    Returns the nodes in increasing U."""
    u01 = DL07_UMIN[0]
    n = int(round(np.log10(u01 / ext_umin) * ext_per_dex))
    u_lo = (u01 * (ext_umin / u01) ** (np.arange(1, n + 1) / n))[::-1]
    N = lambda u: 1.0 / u - 1.0 / DL07_UMAX
    delta = lambda q, u: (lambda p: p * P0[q] * u / _lnu_integral(wave, p))(_scale_delta(j_d[q, 0], wave, u01, u))
    nq = j_d.shape[0]
    jd_l, jp_l = np.zeros((nq, n, wave.size)), np.zeros((nq, n, wave.size))
    for q in range(nq):
        for k, u in enumerate(u_lo):
            jd_l[q, k] = delta(q, u)
            us = np.logspace(np.log10(u), np.log10(u01), max(50, int(200 * np.log10(u01 / u)) + 2))
            integ = np.trapezoid(np.array([delta(q, x) for x in us]) / us[:, None], np.log(us), axis=0)
            jp_l[q, k] = (N(u01) * j_p[q, 0] + integ) / N(u)
    return u_lo, jd_l, jp_l


def mean_U(umin, gamma, umax=DL07_UMAX):
    """Dust-mass-weighted mean radiation field of the DL07 P(U): (1-gamma) U_min + gamma U_min ln(U_max/U_min)/(1 - U_min/U_max)."""
    umin = np.asarray(umin, dtype=float)
    return umin * ((1.0 - gamma) + gamma * _g(umin, umax))


def _g(umin, umax=DL07_UMAX):
    """<U>/U_min of the power-law component (= L_pl/L_delta per unit dust mass for emission linear in U)."""
    return np.log(umax / umin) / (1.0 - umin / umax)


def solve_umin_gamma(U_mean, f_pl, umin_range=(DL07_UMIN[0], DL07_UMIN[-1]), umax=DL07_UMAX, n_iter=60):
    """(U_min, gamma) of the DL07 P(U) given the mean radiation field <U> and the power-law share f_pl of the dust luminosity.

    With emission linear in U, per unit dust mass the delta component emits P0 U_min and the power law P0 U_min g(U_min),
    g = ln(U_max/U_min)/(1 - U_min/U_max). Requiring <U> = mean_U(U_min, gamma) and f_pl = gamma g / [(1 - gamma) + gamma g] gives
        g(U_min) [U_min - (1 - f_pl) <U>] = f_pl <U>,          gamma = f_pl / [f_pl + (1 - f_pl) g(U_min)],
    whose left side increases monotonically with U_min on ((1 - f_pl)<U>, <U>]; it is solved by vectorized bisection in log U_min.
    f_pl = 0 gives U_min = <U>, gamma = 0. U_min is then clipped to the DL07 grid (`umin_range`) and gamma recomputed at the clipped
    U_min so that f_pl is preserved (the SED normalization always comes from L_abs; only the implied <U> / M_dust change).

    Returns (umin, gamma, clipped) arrays (scalars broadcast); clipped = True where U_min hit the grid edge.
    """
    U = np.atleast_1d(np.asarray(U_mean, dtype=float))
    f = np.clip(np.atleast_1d(np.asarray(f_pl, dtype=float)), 0.0, 1.0)
    U, f = np.broadcast_arrays(U, f)
    lo = np.log(np.maximum((1.0 - f) * U, U * 1e-12))
    hi = np.log(U)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi); u = np.exp(mid)
        big = _g(u, umax) * (u - (1.0 - f) * U) > f * U
        hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
    umin = np.exp(0.5 * (lo + hi))
    umin = np.where(f == 0.0, U, umin)
    uc = np.clip(umin, *umin_range)
    gu = _g(uc, umax)
    gamma = np.where(f >= 1.0, 1.0, f / (f + (1.0 - f) * gu))
    out = (uc, gamma, uc != umin)
    return tuple(o[0] for o in out) if np.ndim(U_mean) == 0 and np.ndim(f_pl) == 0 else out


class DL07Grid:
    """Precomputed DL07 dust-emission grid, optionally resampled onto a target wavelength array.

    grid = DL07Grid(wave_ang=ssp_wave)                  # resample once (linear in L_nu, zero outside 1 um - 1 cm, as FSPS)
    lnu  = grid.sed(L_abs, umin, gamma, qpah)          # (n,) inputs -> (n, n_w) L_nu [Lsun/Hz] with int L_nu dnu = L_abs
    md   = grid.dust_mass(L_abs, umin, gamma, qpah)    # dust mass [Msun] that re-emits L_abs
    um, ga, clip = grid.umin_gamma(L_abs, M_dust, f_pl, qpah)   # energy-balance link to the particle data
    """

    def __init__(self, wave_ang=None, grid_file=GRID_FILE, umin_interp='log', extended=True):
        d = np.load(grid_file)
        i0 = int(d['i_native']) if 'i_native' in d.files else 0
        self.n_native = int(d['n_native'])
        sl = slice(None) if extended else slice(i0, i0 + self.n_native)      # extended=False: the DL07 tables only (0.1 <= U_min <= 25)
        self.extended = bool(extended) and d['umin'].size > self.n_native
        self.i_native = i0 if self.extended else 0
        self.umin_native = d['umin'][i0:i0 + self.n_native]
        self.qpah, self.umin, self.umax, self.md_mh = d['qpah'], d['umin'][sl], float(d['umax']), float(d['md_mh'])
        self.native_wave = d['wave_ang']
        self.L_delta, self.L_pl, self.P0 = d['L_delta'][:, sl], d['L_pl'][:, sl], d['P0']
        jd, jp = d['j_delta'][:, sl].astype(float), d['j_pl'][:, sl].astype(float)
        if wave_ang is None:
            self.wave = self.native_wave
        else:
            self.wave = np.asarray(wave_ang, dtype=float)
            rs = lambda j: np.apply_along_axis(lambda y: np.interp(self.wave, self.native_wave, y, left=0.0, right=0.0), -1, j)
            jd, jp = rs(jd), rs(jp)
        self.j_delta, self.j_pl = jd, jp
        # integrals on the target grid: the SED is normalized on it (as FSPS does on its spec_lambda) so int L_nu dnu = L_abs there
        self._Lw_delta, self._Lw_pl = _lnu_integral(self.wave, jd), _lnu_integral(self.wave, jp)
        if umin_interp not in ('log', 'linear'):
            raise ValueError("umin_interp must be 'log' or 'linear' (FSPS)")
        self._ux = np.log(self.umin) if umin_interp == 'log' else self.umin
        self._ulog = umin_interp == 'log'

    def _weights(self, umin, qpah):
        """Bilinear indices/weights in (q_PAH, U_min), clipped to the grid (no extrapolation, as FSPS)."""
        q = np.clip(np.atleast_1d(np.asarray(qpah, dtype=float)), self.qpah[0], self.qpah[-1])
        u = np.clip(np.atleast_1d(np.asarray(umin, dtype=float)), self.umin[0], self.umin[-1])
        q, u = np.broadcast_arrays(q, u)
        ux = np.log(u) if self._ulog else u
        iq = np.clip(np.searchsorted(self.qpah, q) - 1, 0, len(self.qpah) - 2)
        iu = np.clip(np.searchsorted(self._ux, ux) - 1, 0, len(self.umin) - 2)
        tq = (q - self.qpah[iq]) / (self.qpah[iq + 1] - self.qpah[iq])
        tu = (ux - self._ux[iu]) / (self._ux[iu + 1] - self._ux[iu])
        return iq, iu, tq, tu

    def _interp(self, arr, iq, iu, tq, tu):
        tq, tu = (tq[:, None], tu[:, None]) if arr.ndim == 3 else (tq, tu)
        return ((1 - tq) * (1 - tu) * arr[iq, iu] + tq * (1 - tu) * arr[iq + 1, iu]
                + (1 - tq) * tu * arr[iq, iu + 1] + tq * tu * arr[iq + 1, iu + 1])

    def components(self, umin, qpah):
        """Per-dust-mass j_delta, j_pl (n, n_w) [Lsun Hz^-1 Msun^-1] and L_delta, L_pl (n,) [Lsun Msun^-1] at (U_min, q_PAH)."""
        w = self._weights(umin, qpah)
        return (self._interp(self.j_delta, *w), self._interp(self.j_pl, *w), *self._lum(umin, qpah))

    def specific_luminosity(self, umin, gamma, qpah):
        """Dust luminosity per unit dust mass [Lsun/Msun] of the (U_min, gamma, q_PAH) model (from the native-grid integrals)."""
        ld, lp = self._lum(umin, qpah)
        g = np.clip(np.atleast_1d(np.asarray(gamma, dtype=float)), 0.0, 1.0)
        return (1 - g) * ld + g * lp

    def _lum(self, umin, qpah):
        # interpolate L/U_min (nearly constant: emission is linear in U) and multiply back, so that the implied <U> stays exact
        # between U_min nodes; identical to the tables at the nodes
        w = self._weights(umin, qpah)
        u = np.clip(np.atleast_1d(np.asarray(umin, dtype=float)), self.umin[0], self.umin[-1])
        return u * self._interp(self.L_delta / self.umin, *w), u * self._interp(self.L_pl / self.umin, *w)

    def sed(self, L_abs, umin, gamma, qpah):
        """Dust-emission L_nu [Lsun/Hz] on self.wave normalized so that int L_nu dnu = L_abs [Lsun] on self.wave (as FSPS does).
        Inputs broadcast to (n,); returns (n, n_w) (or (n_w,) if all inputs are scalars)."""
        scalar = all(np.ndim(x) == 0 for x in (L_abs, umin, gamma, qpah))
        w = self._weights(umin, qpah)
        jd, jp = self._interp(self.j_delta, *w), self._interp(self.j_pl, *w)
        ld, lp = self._interp(self._Lw_delta, *w), self._interp(self._Lw_pl, *w)
        g = np.clip(np.atleast_1d(np.asarray(gamma, dtype=float)), 0.0, 1.0)
        L = np.atleast_1d(np.asarray(L_abs, dtype=float))
        n = max(len(jd), len(g), len(L))
        g, L = np.broadcast_to(g, (n,)), np.broadcast_to(L, (n,))
        mix = (1 - g)[:, None] * jd + g[:, None] * jp
        out = mix * (L / ((1 - g) * ld + g * lp))[:, None]
        return out[0] if scalar else out

    def dust_mass(self, L_abs, umin, gamma, qpah):
        """Dust mass [Msun] whose (U_min, gamma, q_PAH) emission equals L_abs [Lsun]."""
        return np.asarray(L_abs, dtype=float) / self.specific_luminosity(umin, gamma, qpah)

    def p0(self, qpah):
        """P0(q_PAH) [Lsun/Msun]: power per unit dust mass at U = 1 (linear in q_PAH)."""
        return np.interp(qpah, self.qpah, self.P0)

    def umin_gamma(self, L_abs, M_dust, f_pl, qpah):
        """Energy-balance link: <U> = L_abs / (P0(q_PAH) M_dust), then `solve_umin_gamma(<U>, f_pl)`. Returns (umin, gamma, clipped)."""
        U = np.asarray(L_abs, dtype=float) / (self.p0(qpah) * np.asarray(M_dust, dtype=float))
        return solve_umin_gamma(U, f_pl, umin_range=(self.umin[0], self.umin[-1]), umax=self.umax)



# ---------------------------------------------------------------------------------------------------------------------
# Link to the particle data (used by galsyn_run_fsps when add_dust_emission=True)
# ---------------------------------------------------------------------------------------------------------------------
QPAH_ZSUN = 0.0142          # solar metallicity of the q_PAH(Z) relation (Asplund+09; 12 + log(O/H) = 8.69)
# default q_PAH(Z): rises linearly in log Z from the lowest DL07 value at 0.2 Zsun (12+log(O/H) ~ 8.0) to the highest at Zsun, following the
# trend of Draine+07 (SINGS: median 1.0% below 12+log(O/H) = 8.1, 3.55% above) and Remy-Ruyer+15 (PAH fraction collapsing below ~0.2-0.3 Zsun)
QPAH_Z_RELATION = {'zsol': [0.2, 1.0], 'qpah': [DL07_QPAH[0], DL07_QPAH[-1]]}

# Coefficients of the dust-heating law, calibrated against SKIRT DustEmission runs with DraineLiDustMix: 27 TNG50 galaxies at z = 0-4.7 spread in sSFR, each with and without
# MAPPINGS-III birth clouds and in 3 views (162 cases); 21 galaxies calibrate, 6 are held out. Hierarchical Bayesian fit (emcee) of the integrated
# dust-only band shapes (rest 8-1000 um, fractions of L(3-1000 um)) with per-galaxy coefficients around a population mean, kernel fixed at 0.5 kpc and
# the GalSyn q_PAH set to SKIRT's 4.58 % during the fit (q_PAH(Z) stays GalSyn physics); values are the population posterior medians
#. Held-out galaxies: integrated band rms 0.073 dex, 4 kpc maps 0.049 dex.
RT_CALIBRATED_COEFFS = dict(k0=0.644, heat_kernel_kpc=0.5, bc_hot_fraction=0.767, u_bc=0.265)


DUST_EMISSION_DEFAULTS = dict(
    dtm=0.3,                    # dust-to-metal mass ratio: M_dust = dtm * sum(Z_gas m_gas) over the cold gas of the spaxel
    qpah='draine07',            # q_PAH prescription: 'draine07' (QPAH_Z_RELATION), a number [%], or {'zsol': [...], 'qpah': [...]} (interp. in log Z)
    qpah_zsun=QPAH_ZSUN,        # Zsun used to express the gas metallicity in the q_PAH relation
    cold_gas_logT=3.9,          # cold gas = star-forming or log T below this (same selection as the line-of-sight attenuation)
    borrow_radius_kpc=None,     # spaxels with absorbed light but no cold gas borrow the dust (and gas Z) of the nearest cold-gas spaxels (`borrow_neighbour_dust`):
                                # None = no distance limit (default), a number = maximum radius [kpc], 0 = off; U_min = 25 (flagged as
                                # clipped) only where nothing is found (finite radius, or no cold gas in the image)
    cmb_heating=True,           # da Cunha+13 dust heating by the CMB: U -> U + U_CMB(z) (`u_cmb`; the extra emitted energy is the CMB's, map L_cmb)
    cmb_contrast=True,          # da Cunha+13 observed emission against the CMB: x [1 - B_nu(T_CMB(z)) / B_nu(T_dust)] (`cmb_contrast`), dusty outputs only
    agn_ir_attenuation=True,    # with include_agn: attenuate the AGN light beyond 2.2 um (incl. the torus IR past 3 um) with `agn_ir_extinction`
    dl07_extended=True,         # use the DL07 grid extended by scaling to U_min = 0.01 - 1e4; False = DL07 tables only (0.1 - 25)
    ir_rest_wave_max=1.0e7,     # IFU mode: the output wavelength grid is extended up to this rest-frame wavelength [A] (1 mm) ...
    ir_dex_step=1.0 / 250.0,    # ... with this log10 step beyond rest_wave_max (250 points per dex, the DL07 table sampling)
    # coefficients of the single dust-heating law (calibrated against SKIRT, RT_CALIBRATED_COEFFS).
    # k0=1, heat_kernel_kpc=0, bc_hot_fraction=1 reproduce the plain DL07 mapping of the absorbed energy (for tests only)
    k0=RT_CALIBRATED_COEFFS['k0'],                  # diffuse dust: DL07 fed with <U> -> k0 <U> (energy conserved; a sub-grid spread of U inside the column)
    heat_kernel_kpc=RT_CALIBRATED_COEFFS['heat_kernel_kpc'],  # Gaussian sigma [kpc] spreading the diffuse (+ AGN) absorbed energy over the dust of nearby spaxels
    bc_hot_fraction=RT_CALIBRATED_COEFFS['bc_hot_fraction'],  # share of the birth-cloud absorbed energy put in the DL07 power law of the spaxel's dust (hot part)
    u_bc=RT_CALIBRATED_COEFFS['u_bc'],              # the rest heats a separate birth-cloud dust component at this U (delta, gamma = 0)
)


def dust_emission_params(user=None):
    """Defaults merged with the user's dict (unknown keys raise)."""
    p = dict(DUST_EMISSION_DEFAULTS)
    for k, v in (user or {}).items():
        if k not in p:
            raise ValueError("unknown dust_emission_params key '%s' (allowed: %s)" % (k, ', '.join(p)))
        p[k] = v
    if not p['k0'] > 0:
        raise ValueError("dust_emission_params k0 must be > 0, got %r" % (p['k0'],))
    if not p['heat_kernel_kpc'] >= 0:
        raise ValueError("dust_emission_params heat_kernel_kpc must be >= 0, got %r" % (p['heat_kernel_kpc'],))
    if not 0 <= p['bc_hot_fraction'] <= 1:
        raise ValueError("dust_emission_params bc_hot_fraction must be in [0, 1], got %r" % (p['bc_hot_fraction'],))
    if not p['u_bc'] > 0:
        raise ValueError("dust_emission_params u_bc must be > 0, got %r" % (p['u_bc'],))
    return p


def qpah_from_metallicity(zgas, prescription='draine07', zsun=QPAH_ZSUN):
    """PAH mass fraction q_PAH [%] of gas with absolute metallicity `zgas` (mass fraction), clipped to the DL07 range 0.47-4.58%.
    prescription: 'draine07' (default, QPAH_Z_RELATION), a constant number, or {'zsol': [...], 'qpah': [...]} interpolated in log Z/Zsun."""
    z = np.asarray(zgas, dtype=float)
    if isinstance(prescription, (int, float)):
        q = np.full(z.shape, float(prescription))
    else:
        rel = QPAH_Z_RELATION if prescription == 'draine07' else prescription
        if not isinstance(rel, dict):
            raise ValueError("qpah must be 'draine07', a number or {'zsol': [...], 'qpah': [...]}")
        with np.errstate(divide='ignore', invalid='ignore'):
            lz = np.log10(np.where(z > 0, z, 1e-30) / zsun)
        q = np.interp(lz, np.log10(rel['zsol']), rel['qpah'])
    return np.clip(q, DL07_QPAH[0], DL07_QPAH[-1])


def ir_wave_grid(rest_wave_min, rest_wave_max, dex_step):
    """Log-spaced rest-frame grid (rest_wave_min, rest_wave_max] [A] used to extend the IFU output grid into the IR."""
    n = int(np.ceil(np.log10(rest_wave_max / rest_wave_min) / dex_step))
    return rest_wave_min * 10.0 ** (dex_step * np.arange(1, n + 1)) if n > 0 else np.array([])


def filter_flux_full(wave, flam, wave_filter, trans_filter):
    """Band-averaged flux <F_lambda> = int F T lambda dlambda / int T lambda dlambda over the FULL filter curve (F = 0 outside `wave`).
    Unlike utils.filtering (normalized over the overlap of spectrum and filter), this is additive, so a component on its own
    wavelength grid (the dust emission) can be added to the stellar band fluxes."""
    wf = np.asarray(wave_filter, dtype=float); tf = np.asarray(trans_filter, dtype=float)
    w = np.linspace(wf.min(), wf.max(), 4000)
    t = np.interp(w, wf, tf, left=0.0, right=0.0)
    f = np.interp(w, wave, flam, left=0.0, right=0.0)
    den = np.trapezoid(t * w, w)
    return float(np.trapezoid(f * t * w, w) / den) if den > 0 else 0.0


# ---------------------------------------------------------------------------------------------------------------------
# Galaxy-dust attenuation of the AGN in the IR (add_dust_emission and include_agn on)
# ---------------------------------------------------------------------------------------------------------------------
IR_EXT_JOIN_A = 22000.0          # [A] join wavelength: the galaxy curves (Calzetti-type) are defined up to 2.2 um
IR_EXT_SLOPE = 1.75              # A_lambda ~ lambda^-1.75 in the near/mid-IR (Rieke & Lebofsky 1985; Draine 1989)
IR_EXT_AV_TAU97 = 18.5           # A_V / tau_9.7 of the diffuse ISM (Roche & Aitken 1984)
IR_EXT_SIL = ((9.7, 0.25, 1.0), (18.0, 0.45, 0.4))   # silicate features: (centre [um], Drude width gamma, peak relative to 9.7 um)


def _drude(wave_um, lam0, gam):
    x = wave_um / lam0 - lam0 / wave_um
    return gam**2 / (x**2 + gam**2)


def agn_ir_extinction(wave_ang, A_join, A_V):
    """A_lambda [mag] beyond IR_EXT_JOIN_A (Draine-type analytic IR extinction): continuum A_join (lambda / 2.2 um)^-1.75, continuous with the
    galaxy curve at 2.2 um (A_join = its value there), plus the 9.7 and 18 um silicate features as Drude profiles with
    tau_9.7 = A_V / 18.5 and tau_18 = 0.4 tau_9.7 (each profile minus its value at 2.2 um, so the join stays continuous)."""
    w = np.asarray(wave_ang, dtype=float) / 1e4
    wj = IR_EXT_JOIN_A / 1e4
    a = A_join * (w / wj) ** (-IR_EXT_SLOPE)
    for lam0, gam, rel in IR_EXT_SIL:
        a = a + (2.5 / np.log(10.0)) * (A_V / IR_EXT_AV_TAU97) * rel * np.clip(_drude(w, lam0, gam) - _drude(wj, lam0, gam), 0.0, None)
    return a


def agn_ir_join(wave_ang, A_lambda, A_V):
    """Galaxy attenuation A_lambda [mag] of an AGN on `wave_ang`, replaced beyond 2.2 um by `agn_ir_extinction` joined at 2.2 um."""
    w = np.asarray(wave_ang, dtype=float)
    out = np.array(A_lambda, dtype=float, copy=True)
    m = w > IR_EXT_JOIN_A
    if m.any() and (~m).any():
        out[m] = agn_ir_extinction(w[m], float(np.interp(IR_EXT_JOIN_A, w, out)), A_V)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CMB effects on the dust emission (da Cunha et al. 2013) and borrowing dust from neighbouring spaxels
# ---------------------------------------------------------------------------------------------------------------------
CMB_T0 = 2.725                   # [K]
DL07_T1 = 19.0                   # [K] big-grain temperature at U = 1: beta = 2 modified-blackbody fits to the DL07 delta spectra at 70-600 um give
                                 # 19.1-19.7 K at U = 1 and T/U^(1/6) = 18-21.8 K over U = 0.1-25


def dust_temperature(U, t1=DL07_T1):
    """Equilibrium big-grain temperature [K] for radiation field U: T = t1 U^(1/6) (beta = 2)."""
    return t1 * np.asarray(U, dtype=float) ** (1.0 / 6.0)


def u_cmb(z, t1=DL07_T1, beta=2.0):
    """CMB heating as an equivalent radiation field: da Cunha+13 eq. 12, T_d(z)^(4+beta) = T_d^(4+beta) + T_CMB0^(4+beta) [(1+z)^(4+beta) - 1],
    with T^(4+beta) ~ U (beta = 2) becomes U(z) = U + U_CMB(z), U_CMB(z) = (T_CMB0/t1)^(4+beta) [(1+z)^(4+beta) - 1] (0 at z = 0)."""
    return (CMB_T0 / t1) ** (4.0 + beta) * ((1.0 + z) ** (4.0 + beta) - 1.0)


def _log_expm1(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 30.0, x, np.log(np.expm1(np.clip(x, 1e-300, 30.0))))


def cmb_contrast(wave_ang, T_dust, z):
    """Fraction of the dust emission observed against the CMB (da Cunha+13 eq. 18): 1 - B_nu(T_CMB(z)) / B_nu(T_dust) at the rest frequency, in [0, 1]."""
    hk = 6.62607015e-27 * 2.99792458e10 / 1.380649e-16 / (np.asarray(wave_ang, dtype=float) * 1e-8)   # h nu / k [K]
    r = np.exp(_log_expm1(hk / T_dust) - _log_expm1(hk / (CMB_T0 * (1.0 + z))))
    return np.clip(1.0 - r, 0.0, 1.0)


def borrow_neighbour_dust(mz_map, m_map, need, r_max):
    """Dust for spaxels without cold gas: for each `need` spaxel, the square neighbourhood grows (r = 1 ... r_max pixels) until it contains spaxels with
    cold gas; the spaxel gets their mean cold-gas metal mass (i.e. the local mean dust surface density times its area) and their mass-weighted Z.
    Returns (borrowed metal mass map [Msun], borrowed Z map, radius map [pixels, 0 = none found])."""
    ny, nx = mz_map.shape
    bmz, bz, br = np.zeros_like(mz_map), np.zeros_like(mz_map), np.zeros(mz_map.shape, dtype=int)
    has = m_map > 0
    for i, j in zip(*np.where(need)):
        for r in range(1, r_max + 1):
            sl = (slice(max(i - r, 0), min(i + r + 1, ny)), slice(max(j - r, 0), min(j + r + 1, nx)))
            h = has[sl]
            if h.any():
                bmz[i, j] = mz_map[sl][h].mean(); bz[i, j] = mz_map[sl][h].sum() / m_map[sl][h].sum(); br[i, j] = r
                break
    return bmz, bz, br


def redistribute_energy(L, M, sigma_pix):
    """Spatial spread of absorbed energy (dust-heating law, heat_kernel_kpc): each spaxel i hands L_i to the dust around it with weights K_ik M_k (Gaussian K of
    sigma_pix working pixels): L_new = M * K*(L / K*M). Total energy and dust masses are conserved; energy of spaxels with no dust within the kernel
    stays where it is; the tiny edge loss of the convolution is removed by a global rescaling."""
    if not sigma_pix or sigma_pix <= 0:
        return L
    from scipy.ndimage import gaussian_filter
    KM = gaussian_filter(M, sigma_pix, mode='constant')
    with np.errstate(invalid='ignore', divide='ignore'):
        src = np.where(KM > 0, L / KM, 0.0)
    Lnew = M * gaussian_filter(src, sigma_pix, mode='constant') + np.where(KM > 0, 0.0, L)
    tot, now = L.sum(), Lnew.sum()
    return Lnew * (tot / now) if now > 0 else L


def borrow_enabled(radius_kpc):
    """True unless borrowing is switched off (radius 0); None = unlimited."""
    return radius_kpc is None or radius_kpc > 0
