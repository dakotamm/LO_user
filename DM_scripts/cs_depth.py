"""
Sample a ROMS rho-point field at tracker2 particle positions.

tracker2's cs is a DEPTH FRACTION, cs = (z - zeta) / (h + zeta)
(LO/tracker2/trackfun.py), -1 at the bed, 0 at the surface. It is NOT the
s-coordinate: with Vtransform 2 rho level k sits at depth fraction
    F_k = (hc * s_rho_k + h * Cs_r_k) / (hc + h)
(z_rho = zeta + (zeta + h) * F_k), which depends on h but not on zeta. So the
field is interpolated linearly in F, i.e. linearly in z. Interpolating at
s_rho = cs (the rule in the pcsrc/pcmap reduces and do_path before 2026-12-02)
samples the wrong level, by up to ~5 mg/L of DO near the bed in Penn Cove.

use:
    import cs_depth
    V = cs_depth.sigma_info(ds)                  # from any history file / box
    val = cs_depth.at_cs(fld, cs, j, i, h, V)    # fld (N, NR, NC), h (NR, NC)
"""
import numpy as np


def sigma_info(ds):
    """(hc, s_rho, Cs_r) from a ROMS file; checks Vtransform 2."""
    if 'Vtransform' in ds and int(ds.Vtransform) != 2:
        raise ValueError('cs_depth assumes Vtransform 2, file has %d' % int(ds.Vtransform))
    return float(ds.hc), np.asarray(ds.s_rho.values, float), np.asarray(ds.Cs_r.values, float)


def level_fraction(hh, V):
    """Depth fraction of every rho level for columns of depth hh: (N, n), ascending."""
    hc, s_rho, Cs_r = V
    hh = np.atleast_1d(np.asarray(hh, float))
    return (hc * s_rho[:, None] + hh[None] * Cs_r[:, None]) / (hc + hh[None])


def at_cs(fld, cs, j, i, h, V):
    """fld (N, NR, NC) at depth fractions cs in columns (j, i); linear in z,
    clipped to the top / bottom rho level."""
    j = np.asarray(j, int); i = np.asarray(i, int)
    cs = np.asarray(cs, float)
    F = level_fraction(h[j, i], V)
    N = F.shape[0]
    c = np.clip(cs, F[0], F[-1])
    k = np.clip((F < c[None]).sum(axis=0), 1, N - 1)
    n = np.arange(len(c))
    w = (c - F[k - 1, n]) / (F[k, n] - F[k - 1, n])
    col = fld[:, j, i]
    return (1 - w) * col[k - 1, n] + w * col[k, n]


def level_index(cs, hh, V):
    """Index of the rho level whose depth fraction is nearest cs."""
    F = level_fraction(hh, V)
    return np.argmin(np.abs(F - np.asarray(cs, float)[None]), axis=0)
