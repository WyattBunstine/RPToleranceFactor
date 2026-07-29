"""Bond valence sums (BVS) from the crystal-graph neighbor lists.

Geometric per-site oxidation measurement to complement (NOT replace) the
composition/charge-balance formal assignment:
  - the formal guess carries the substitutional-doping signal, which BVS cannot
    see on unrelaxed synth_doped geometries (they inherit the parent's bond
    lengths — BVS reads the parent);
  - BVS carries the geometric/local truth on relaxed ordered structures and is
    the literature's cuprate doping proxy (Tallon's planar Cu/O BVS tracks the
    hole count and the Tc dome).
Planned feature channels (schema v4.4): per-site `bvs` (signed) and
`bvs - formal_oxidation` mismatch (lattice-strain / mis-assignment signal);
also the principled corrector for charge-balance overshoots (Tl-cuprate
Cu+3.5 reads ~+2.2 from its actual bond lengths).

Method: O'Keeffe & Brese universal parameters (JACS 1991) exactly as
implemented by pymatgen.analysis.bond_valence.calculate_bv_sum — per-element
(r, c), pair R0 = r1 + r2 - r1 r2 (sqrt(c1)-sqrt(c2))^2 / (c1 r1 + c2 r2),
v_ij = exp((R0 - d)/0.31), sign from electronegativity ordering — HYBRID with
a small per-valence Brown-Altermatt override table (BA_R0, b=0.37) for the
elements where the element-averaged universal fit is badly wrong (Cu2+
foremost). Universal parameters come from pymatgen, so with no valence hint
our numbers match its calculate_bv_sum oracle bit-for-bit.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np
from pymatgen.analysis.bond_valence import BV_PARAMS, ELECTRONEG
from pymatgen.core import Element

_B = 0.31  # pymatgen's universal-scheme decay constant (Angstrom)
_B_BA = 0.37  # Brown-Altermatt decay constant for the override table

# Per-valence Brown-Altermatt R0 overrides (Acta Cryst B41, 244 (1985) /
# B47, 192 (1991) canonical values) for elements where the universal
# element-averaged fit is badly wrong — Cu foremost: universal R0(Cu,O)=1.468
# is Cu(I)-dominated and undercounts Cu2+-O bonds by ~2x (validated against
# the rutile/La-oxide pairs, where universal matches BA to <0.02 A and no
# override is needed). Keyed (cation, valence, anion); lookup falls back to
# the nearest tabulated valence, then to the universal scheme.
BA_R0 = {
    ("Cu", 2, "O"): 1.679, ("Cu", 1, "O"): 1.593, ("Cu", 3, "O"): 1.735,
    ("Ni", 2, "O"): 1.654, ("Fe", 2, "O"): 1.734, ("Fe", 3, "O"): 1.759,
    ("Co", 2, "O"): 1.692, ("Mn", 2, "O"): 1.790, ("Mn", 3, "O"): 1.760,
    ("Mn", 4, "O"): 1.753, ("Cr", 3, "O"): 1.724,
}

# Global distance scale (pymatgen's scale_factor idea): DFT-relaxed MP
# structures carry GGA-stretched bonds, reading BVS systematically low.
# CALIBRATED 2026-07-29 on 12,970 unambiguous MPtrj TM-cation sites (the
# magmom-calibration cache): median BVS/formal = 0.902 -> 1.6% distance
# correction. 3d elements are tight/uniform (median ratios 0.86-0.94: Fe .91,
# Mn .93, Cu .94, Co .90, Ni .86, Cr .86, V .81); 4d/5d are NOISY under the
# universal parameters (Ru .69, Re 1.31, Nb 1.22) — documented, not per-element
# fitted (that would overfit formal-state conventions; the encoder sees Z).
SCALE_FACTOR = 0.984


def pair_r0(sym_a: str, sym_b: str) -> Optional[float]:
    """Universal R0 for an A-B bond; None when parameters are missing."""
    try:
        pa, pb = BV_PARAMS[Element(sym_a)], BV_PARAMS[Element(sym_b)]
    except KeyError:
        return None
    r1, r2, c1, c2 = pa["r"], pb["r"], pa["c"], pb["c"]
    return r1 + r2 - r1 * r2 * (math.sqrt(c1) - math.sqrt(c2)) ** 2 / (c1 * r1 + c2 * r2)


def _ba_lookup(sym_center: str, sym_ligand: str, valence) -> Optional[float]:
    if valence is None:
        return None
    cands = [(abs(v - valence), r) for (c, v, a), r in BA_R0.items()
             if c == sym_center and a == sym_ligand]
    if not cands:
        return None
    return min(cands)[1]


def bond_valence(sym_center: str, sym_ligand: str, dist: float,
                 center_valence=None) -> float:
    """Signed valence contribution of ONE bond to the center's sum.

    pymatgen's convention: counted only when the elements differ and at least
    one is electronegative-listed; positive when the center is the more
    electropositive partner (a cation center accumulates positive valence).
    center_valence (the FORMAL guess, optional) selects a Brown-Altermatt
    override where tabulated (nearest valence); mild circularity, weak
    dependence — universal fallback otherwise.
    """
    if sym_center == sym_ligand:
        return 0.0
    el_c, el_l = Element(sym_center), Element(sym_ligand)
    if el_c not in ELECTRONEG and el_l not in ELECTRONEG:
        return 0.0
    d = dist * SCALE_FACTOR
    r0_ba = _ba_lookup(sym_center, sym_ligand, center_valence)
    if r0_ba is not None:
        vij = math.exp((r0_ba - d) / _B_BA)
    else:
        r0 = pair_r0(sym_center, sym_ligand)
        if r0 is None:
            return 0.0
        vij = math.exp((r0 - d) / _B)
    return vij if el_c.X < el_l.X else -vij


def site_bvs(center_symbol: str, neighbors: Sequence[Dict],
             center_valence=None) -> float:
    """BVS of one (single-species) site over its bonding neighbors.

    neighbors: [{"vec": cartesian bond vector OR "dist": length,
                 "ligand": element symbol}, ...] — the same records the AOM
    gather produces (ECoN weights are deliberately IGNORED: classic BVS sums
    plain exp-decayed bonds; the 0.31 A decay already suppresses far shells).
    """
    total = 0.0
    for nb in neighbors:
        d = nb.get("dist")
        if d is None:
            d = float(np.linalg.norm(np.asarray(nb["vec"], dtype=float)))
        if d < 1e-6:
            continue
        total += bond_valence(center_symbol, nb["ligand"], d,
                              center_valence=center_valence)
    return total


def site_bvs_mixed(species: Sequence[Dict], neighbors: Sequence[Dict],
                   default_oxidation: float = 0.0) -> float:
    """Occupancy-weighted BVS over a (possibly mixed) site's species.

    The geometry (and thus each bond length) is shared by all species on the
    site; the parameters differ per species, so the site value is the
    occupancy-weighted mean of the per-species sums — the same convention as
    site_valence_subshells. Vacancy pseudo-species are skipped; the weight
    normalizes over TOTAL occupancy so partial occupancy dilutes the sum.
    """
    tot, w_tot = 0.0, 0.0
    for sp in species:
        sym = sp.get("symbol")
        w = float(sp.get("occupancy", 1.0))
        if sym is None or sym == "__vac__":
            continue
        w_tot += w
        # per-species oxidation with the node-level fallback (same convention
        # as the CF functions): undecorated species carry oxi_state 0.0, which
        # must not select the wrong BA parameter row (Cu+ vs Cu2+).
        v = sp.get("oxi_state", sp.get("oxidation_state"))
        if not sp.get("has_explicit_oxi") and (v is None or abs(float(v)) < 1e-8):
            v = default_oxidation
        tot += w * site_bvs(sym, neighbors, center_valence=v)
    return tot / w_tot if w_tot > 1e-9 else 0.0
