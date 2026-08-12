"""Angular Overlap Model (AOM) crystal-field features for crystal graphs.

Computes, per d-block site, the ligand-field splitting of the five d levels from
the ACTUAL neighbor geometry (no discrete coordination classification), fills
the levels by minimizing crystal-field energy + spin-pairing energy (so the
high-spin/low-spin state EMERGES from the Delta-vs-P competition), and emits a
rotation-invariant 12-dim feature block:

    cf_levels[5]      sorted level energies, eV, mean-centered (the splitting)
    cf_occ[5]         occupancies of the sorted levels (0..2, fractional under
                      doping/mixed occupancy — a doped cuprate's x2-y2 hole
                      appears as cf_occ[4] = 2 - delta)
    cf_frontier_gap   energy gap directly below the highest partially/fully
                      occupied level, eV
    cf_unpaired       number of unpaired electrons (the AOM-predicted moment,
                      directly comparable to a DFT magmom)

Method: Schaffer & Jorgensen's Angular Overlap Model (Mol. Phys. 9, 401, 1965),
sigma-only. Each ligand at unit direction u contributes
    e_sigma(ligand) * (R0/r)^5 * w_ecn * f(u) f(u)^T
to the 5x5 d-block matrix, where f(u) is the analytic sigma-overlap vector in
the real-d basis (z2, xz, yz, x2-y2, xy). Eigenvalues are frame-invariant;
features are built from SORTED levels only (orbital labels are frame-dependent
and never emitted). Sanity identities reproduced by construction: octahedron
-> e_g at 3 e_sigma, t_2g at 0 (Delta_oct = 3 e_sigma); square-planar ->
lone top level (x2-y2 character) at 3 e_sigma; tetrahedron -> t_2 at 4/3
e_sigma, e at 0.

Spin pairing: Griffith mean pairing energies from Racah B, C (nephelauxetic
beta = 0.75 in solids; 4d x0.66, 5d x0.5), filling chosen by brute-force
minimization over all valid occupation vectors — HS/LS is an outcome, not a
switch. The absolute e_sigma scale is intentionally a single global knob
(E_SIGMA_SCALE) to be calibrated against MPtrj DFT magmoms.

Non-d-block sites (s-p metals, anions, f-block with empty d) emit all zeros:
this feature is deliberately meaningless for e.g. bismuthates.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# CF feature schema version: bump on ANY change to the emitted values (knobs,
# physics, conventions). Stamped into graphs as g["cf_schema"] so re-bakes can
# detect stale blocks (the resume-by-key-presence marker cannot; review
# 2026-07-28). v2 = the 2026-07-28 physics fixes (continuity/clamp/hydride/
# explicit-zero/dilution/bounded d-s mixing). v4 = the 2026-08-11 BVS fixes
# (direction-symmetric BA override selection + role/electronegativity
# conflict gate — bvs/bvs_mismatch change on cuprates and Ir-Te-class rows).
CF_SCHEMA = 4

# --- global calibration knob (MPtrj-magmom calibration adjusts this) ---------
E_SIGMA_SCALE = 1.0

# Reference distance for the tabulated e_sigma values (Angstrom) and the
# point-charge distance exponent (Delta ~ r^-5).
R0 = 2.0
DIST_EXP = 5.0

# e_sigma at R0, eV, sigma-only, ordered by the spectrochemical series.
# Anchors: M-O e_sigma ~ 4000 cm^-1 -> Delta_oct = 3 e_sigma ~ 12000 cm^-1
# ~ 1.5 eV, the right ballpark for 3d oxides. Values are deliberately coarse:
# the ORDERING carries the physics; the absolute scale is calibrated.
E_SIGMA_EV: Dict[str, float] = {
    "C": 0.60, "N": 0.55, "O": 0.50, "F": 0.45,
    "P": 0.35, "S": 0.35, "Cl": 0.33,
    "As": 0.30, "Se": 0.30, "Br": 0.28,
    "Sb": 0.26, "Te": 0.25, "I": 0.24,
    "H": 0.40, "B": 0.45, "Si": 0.35, "Ge": 0.30,
}
# Fallback for unlisted ligands (metal-metal bonds in intermetallics etc.):
# scale the O value by Pauling electronegativity relative to O, floored so
# electropositive neighbors still exert a small field.
_CHI_O = 3.44
E_SIGMA_FLOOR_EV = 0.10

# --- d-block electron bookkeeping --------------------------------------------
# group number g (s+d valence electrons of the neutral atom) per d-block element
_D_GROUP = {
    "Sc": 3, "Ti": 4, "V": 5, "Cr": 6, "Mn": 7, "Fe": 8, "Co": 9, "Ni": 10,
    "Cu": 11, "Zn": 12,
    "Y": 3, "Zr": 4, "Nb": 5, "Mo": 6, "Tc": 7, "Ru": 8, "Rh": 9, "Pd": 10,
    "Ag": 11, "Cd": 12,
    "Lu": 3, "Hf": 4, "Ta": 5, "W": 6, "Re": 7, "Os": 8, "Ir": 9, "Pt": 10,
    "Au": 11, "Hg": 12,
}
# neutral-atom d counts (for the metallic oxi ~ 0 limit); s1 anomalies included
_D_NEUTRAL = {
    "Sc": 1, "Ti": 2, "V": 3, "Cr": 5, "Mn": 5, "Fe": 6, "Co": 7, "Ni": 8,
    "Cu": 10, "Zn": 10,
    "Y": 1, "Zr": 2, "Nb": 4, "Mo": 5, "Tc": 5, "Ru": 7, "Rh": 8, "Pd": 10,
    "Ag": 10, "Cd": 10,
    "Lu": 1, "Hf": 2, "Ta": 3, "W": 4, "Re": 5, "Os": 6, "Ir": 7, "Pt": 9,
    "Au": 10, "Hg": 10,
}
_ROW_4D = {"Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd"}
_ROW_5D = {"Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"}

# Racah B (cm^-1) for common 3d ions by (element, rounded oxi); C ~ 4.2 B.
# Free-ion values; the nephelauxetic BETA scales them in solids.
_RACAH_B = {
    ("Ti", 3): 695, ("V", 2): 755, ("V", 3): 860, ("Cr", 2): 830,
    ("Cr", 3): 918, ("Mn", 2): 860, ("Mn", 3): 950, ("Fe", 2): 917,
    ("Fe", 3): 1015, ("Co", 2): 971, ("Co", 3): 1065, ("Ni", 2): 1041,
    ("Ni", 3): 1115, ("Cu", 2): 1240,
}
_RACAH_B_DEFAULT = 900.0
_C_OVER_B = 4.2
# Nephelauxetic reduction of the free-ion Racah parameters in solids.
# CALIBRATED 2026-07-23 against 5,378 MPtrj DFT site magmoms (1,400 structures,
# anion-gated): the fit pins the Delta/P RATIO (the e_sigma-scale x beta grid
# is ratio-degenerate); folding the best ratio onto the physical absolute
# scale (Delta_oct(M-O @ 2 A) = 3 e_sigma ~ 1.5 eV, E_SIGMA_SCALE = 1) gives
# beta ~ 0.51 — a strong-covalency value, consistent with oxide/pnictide
# solids. Ionic-3d HS/LS accuracy 72.2% vs 61.8% always-HS base rate.
BETA_NEPHELAUXETIC = 0.51
_CM1_TO_EV = 1.239841984e-4

# Griffith mean pairing energies in terms of (B, C) by d-count (the counts
# where HS/LS competition exists); generic default elsewhere.
_PAIR_COEF = {4: (6.0, 5.0), 5: (7.5, 5.0), 6: (2.5, 4.0), 7: (4.0, 4.0)}
_PAIR_COEF_DEFAULT = (5.0, 4.5)

DEGENERACY_TOL_EV = 1e-3

# Metal-row field multiplier: 4d/5d orbitals are more extended, so their
# ligand-field splitting is ~1.5-2x the 3d value for the same ligands
# (standard spectrochemistry: Delta grows ~50% 3d->4d and ~25% 4d->5d).
# Applied per METAL species (eigenvalues scale linearly, so mixed sites
# scale the shared base levels per species). Combined with the row-reduced
# Racah B this is what quenches 4d/5d moments, as the MPtrj magmoms demand.
# Values from the 10k-material HELD-OUT calibration (2026-07-23, 36k sites,
# 30% material-split test): (2.0, 2.5) edges out (1.6, 2.0) on test MAE
# 1.098 vs 1.111 and pushes 4d/5d toward their observed quenched moments
# (Ir pred 0.99 vs true 0.07; Pt 0.44 vs 0.02). beta=0.51 and K_SD=1.0 were
# CONFIRMED unchanged at 7x the original fit; test MAE <= train MAE (no
# knob overfitting).
ROW_ESIGMA_FACTOR = {"3d": 1.0, "4d": 2.0, "5d": 2.5}


def metal_row_factor(symbol: str) -> float:
    if symbol in _ROW_4D:
        return ROW_ESIGMA_FACTOR["4d"]
    if symbol in _ROW_5D:
        return ROW_ESIGMA_FACTOR["5d"]
    return ROW_ESIGMA_FACTOR["3d"]

# d-s mixing strength (dimensionless). The metal (n+1)s orbital mixes into
# whichever d combination has a nonzero TOTAL sigma overlap with the ligand
# set, depressing it (second order). The coupling vector v = sum_lig
# strength * f(u) is exactly zero for octahedra/tetrahedra/cubes by symmetry
# (no effect there) and large for square-planar / linear / JT-elongated
# fields, where it depresses z2-like levels — the standard AOM correction
# that recovers the big square-planar x2-y2 splitting (Smith 1977; Gerloch).
# Third calibration knob alongside E_SIGMA_SCALE and BETA_NEPHELAUXETIC.
K_SD = 1.0


def d_electron_count(symbol: str, oxidation: float) -> Optional[float]:
    """Valence d-electron count for a d-block ion; None for non-d-block.

    Ionic convention for cations (the s/d levels reorder in ions, so ALL
    valence electrons occupy d): n_d = group - q for q >= 1 (Ni+ -> d9,
    Cu2+ -> d9). For the metallic limit q ~ 0 we use the neutral-atom d count
    and interpolate linearly across 0 < q < 1 so fractional (occupancy-
    weighted) oxidation states vary continuously.
    """
    g = _D_GROUP.get(symbol)
    if g is None:
        return None
    q = float(oxidation)
    if q <= 0.0:
        # anions/zero: neutral d count (negative formal states on TMs are rare
        # artifacts; clamp rather than invent d>10 chemistry)
        return float(_D_NEUTRAL[symbol])
    if q < 1.0:
        # interpolation target clamped to 10: group-12 (Zn/Cd/Hg) has g-1 = 11
        # but only 10 d slots — unclamped, Zn(q=0.5) read d10.5 and the q=1
        # boundary jumped by a full electron (review 2026-07-28).
        return (1.0 - q) * _D_NEUTRAL[symbol] + q * min(g - 1.0, 10.0)
    return float(min(max(g - q, 0.0), 10.0))


def valence_subshells(symbol: str, oxidation: float) -> List[float]:
    """[n_s, n_p, n_d, n_f] valence-subshell occupancy of the ion — the
    element-agnostic representation (Cu2+ ~ Ni1+ ~ [0,0,9,0]). Mirrors the
    ML-side valence_node_features convention exactly: d-block cations collapse
    all valence electrons into d; main-group cations strip in (n desc, l desc)
    order; anions fill the outer p then s. Lives HERE (the graph builder) so
    every feature has one home; the ML loader consumes the baked values."""
    from pymatgen.core import Element
    try:
        el = Element(symbol)
    except Exception:  # noqa: BLE001
        return [0.0, 0.0, 0.0, 0.0]
    q = float(oxidation)
    if symbol in _D_GROUP:
        if q >= 1.0:
            return [0.0, 0.0, float(d_electron_count(symbol, q)), 0.0]
        if 0.0 < q < 1.0:
            # CONTINUOUS metallic->ionic crossover for the whole vector, not just
            # the d channel: the old q>0 branch zeroed s discontinuously at q->0+
            # (Fe q=0.001 lost its 2 s-electrons; review 2026-07-28). Interpolate
            # between the neutral table config and the q=1 ionic config.
            d0 = float(_D_NEUTRAL[symbol])
            s0 = float(_D_GROUP[symbol]) - d0
            f0 = 14.0 if symbol in _ROW_5D else 0.0
            d1 = float(min(_D_GROUP[symbol] - 1.0, 10.0))
            # f interpolates to the ionic convention's 0 as well — a constant
            # f0 here left a 14-electron jump at q=1 for 5d ions (gap-sweep
            # 2026-07-28: the continuity fix reintroduced a discontinuity).
            return [round((1.0 - q) * s0, 6), 0.0,
                    round((1.0 - q) * d0 + q * d1, 6),
                    round((1.0 - q) * f0, 6)]
        # metallic/anionic d-block: TABLE-driven neutral configuration. The
        # pymatgen n_max heuristic breaks on exceptional configs (Pd 4d10 5s0
        # has no n=5 shell, so 'valence' picked core 4s/4p); _D_NEUTRAL already
        # encodes every s1/s0 anomaly. 5d-row ions carry the filled 4f14,
        # matching the ML-side convention (Hf -> [2,0,2,14]).
        # DELIBERATE divergence from the legacy load-time fallback on q < 0:
        # extra electrons fill d (to 10) then s — chemically right for TM
        # anions (Au- = 5d10 6s2); the legacy path filled p, which has no TM
        # valence basis. (Negative TM states are mostly oxi-guess artifacts on
        # intermetallics; magnitude is small either way.)
        d = float(_D_NEUTRAL[symbol])
        s = float(_D_GROUP[symbol]) - d
        f = 14.0 if symbol in _ROW_5D else 0.0
        if q < 0:
            extra = -q
            take = min(10.0 - d, extra)
            d += take
            s = min(s + (extra - take), 2.0)
        return [round(s, 6), 0.0, round(d, 6), f]
    # neutral valence occupancy by subshell (electrons outside the noble core)
    is_f_block = getattr(el, "is_lanthanoid", False) or getattr(el, "is_actinoid", False)
    is_d_block = False
    shells = el.full_electronic_structure
    n_max = max(n for n, _l, _o in shells)
    occ = [0.0, 0.0, 0.0, 0.0]  # s, p, d, f
    val_shells = []             # (n, l_index, occ), valence only
    for n, l, o in shells:
        li = {"s": 0, "p": 1, "d": 2, "f": 3}[l]
        if (li == 0 and n == n_max) or (li == 1 and n == n_max) \
                or (li == 2 and n == n_max - 1) or (li == 3 and n == n_max - 2):
            occ[li] += o
            val_shells.append((n, li, o))
    if q > 0:      # cation: strip highest-n first, within n highest-l first
        r = q
        for n, li, _o in sorted(val_shells, key=lambda t: (-t[0], -t[1])):
            if r <= 1e-9:
                break
            take = min(occ[li], r)
            occ[li] -= take
            r -= take
    elif q < 0:    # anion: fill the partially-occupied valence subshell first.
        # p-block anions (O2-, Cl-) fill p then s; s-block anions (H-, Li-)
        # have an EMPTY valence p and fill s first — the old unconditional
        # p-first fill gave hydride H- a phantom open p shell ([1,1,0,0]
        # instead of closed-shell 1s2 [2,0,0,0]; review 2026-07-28 — hydrides
        # are core SC chemistry, LaH10/H3S).
        a = -q
        if occ[1] > 0:
            take = min(6.0 - occ[1], a)
            occ[1] += take
            a -= take
            occ[0] += min(2.0 - occ[0], a)
        else:
            take = min(2.0 - occ[0], a)
            occ[0] += take
            a -= take
            occ[1] += min(6.0, a)
    # Convention (matches the ML-side element-agnostic representation): the d
    # channel belongs to d-block ions ONLY and the f channel to d/f-block —
    # a p-block element's filled (n-1)d10 / (n-2)f14 are core, not valence.
    # Without this, Se2- reads d=10 and aliases with genuine d10 cations
    # (Cu+), corrupting the d9-similarity channel the feature exists for.
    if not is_d_block and not is_f_block:
        occ[2] = 0.0
        occ[3] = 0.0
    return [round(float(x), 6) for x in occ]


def _species_oxidation(sp: Dict, default: float) -> float:
    """Per-species oxidation state with a node-level fallback. Builder species
    dicts ALWAYS carry 'oxi_state' (0.0 when undecorated) plus 'has_explicit_oxi';
    a decorated zero is a real oxidation state (mixed-valence sites: Cu2+/Cu0)
    and must NOT be replaced by the site-average default (review 2026-07-28)."""
    if sp.get("has_explicit_oxi"):
        v = sp.get("oxi_state")
        if v is not None:
            return float(v)
    for key in ("oxi_state", "oxidation_state"):
        v = sp.get(key)
        if v is not None and abs(float(v)) > 1e-8:
            return float(v)
    return float(default)


def site_valence_subshells(species: Sequence[Dict],
                           default_oxidation: float = 0.0) -> List[float]:
    """Occupancy-weighted [n_s,n_p,n_d,n_f] over a (possibly mixed) site."""
    tot = np.zeros(4)
    w_tot = 0.0
    for sp in species:
        sym = sp.get("symbol")
        if sym is None or sym == "__vac__":
            continue
        w = float(sp.get("occupancy", 1.0))
        oxi = _species_oxidation(sp, default_oxidation)
        tot += w * np.array(valence_subshells(sym, oxi))
        w_tot += w
    if w_tot < 1e-9:
        return [0.0, 0.0, 0.0, 0.0]
    return [round(float(x), 6) for x in tot / w_tot]


def _e_sigma(ligand_symbol: str, chi_pauling: Optional[float] = None) -> float:
    e = E_SIGMA_EV.get(ligand_symbol)
    if e is None:
        # NaN survives truthiness (pymatgen Element.X is NaN, not None, for
        # He/Ne/Ar) and would poison the whole AOM matrix via max(NaN, floor).
        chi = (chi_pauling if chi_pauling is not None
               and not math.isnan(chi_pauling) and chi_pauling else 2.0)
        e = max(E_SIGMA_EV["O"] * (chi / _CHI_O), E_SIGMA_FLOOR_EV)
    return e * E_SIGMA_SCALE


def sigma_overlap_vector(u: np.ndarray) -> np.ndarray:
    """Analytic sigma-overlap angular factors for a ligand at unit direction u,
    real-d basis (z2, xz, yz, x2-y2, xy). Sum of squares == 1 for any u."""
    x, y, z = u
    s3 = math.sqrt(3.0)
    return np.array([
        0.5 * (3.0 * z * z - 1.0),
        s3 * x * z,
        s3 * y * z,
        0.5 * s3 * (x * x - y * y),
        s3 * x * y,
    ])


def aom_levels(neighbors: Sequence[Dict]) -> np.ndarray:
    """Sorted (ascending) d-level energies in eV from the neighbor list.

    Each neighbor dict: {"vec": cartesian bond vector (any length units == r),
    "weight": ECoN weight from the center atom's perspective,
    "ligand": element symbol, "chi": optional Pauling EN for the fallback}.
    """
    M = np.zeros((5, 5))
    v = np.zeros(5)
    s_tot = 0.0
    n_gated = 0
    for nb in neighbors:
        vec = np.asarray(nb["vec"], dtype=float)
        r = float(np.linalg.norm(vec))
        if r < 1e-6:
            continue
        f = sigma_overlap_vector(vec / r)
        strength = (_e_sigma(nb["ligand"], nb.get("chi"))
                    * (R0 / r) ** DIST_EXP * float(nb.get("weight", 1.0)))
        M += strength * np.outer(f, f)
        v += strength * f
        s_tot += strength
        n_gated += 1
    if K_SD > 0.0 and s_tot > 1e-12 and n_gated > 1:
        # frame-invariant d-s mixing depression (see K_SD note): rank-1
        # lowering along the net-sigma-overlap direction; identically zero
        # for octahedra/tetrahedra where v vanishes by symmetry. The
        # (1 - 1/n) factor bounds it for LOW coordination: unscaled, K_SD=1
        # cancelled the ENTIRE field of 1-coordinate and collinear sites
        # exactly (M and vv^T are both rank-1 there — terminal M-O units
        # emitted the all-zero block), and K_SD=2 drove the matrix negative-
        # definite (review 2026-07-28). n=1 -> no correction; octahedra
        # unaffected (v=0); calibration insensitive (k_sd grid was ~flat).
        M -= (K_SD * (1.0 - 1.0 / n_gated) / s_tot) * np.outer(v, v)
    levels = np.sort(np.linalg.eigvalsh(M))
    # d-s mixing depresses toward the nonbonding floor, never below it.
    return np.maximum(levels, 0.0) if levels[0] < 0 else levels


def pairing_energy_ev(symbol: str, oxidation: float, n_d: float) -> float:
    B = _RACAH_B.get((symbol, int(round(oxidation))), _RACAH_B_DEFAULT)
    if symbol in _ROW_4D:
        B *= 0.66
    elif symbol in _ROW_5D:
        B *= 0.50
    B *= BETA_NEPHELAUXETIC
    C = _C_OVER_B * B
    cb, cc = _PAIR_COEF.get(int(round(n_d)), _PAIR_COEF_DEFAULT)
    return (cb * B + cc * C) * _CM1_TO_EV


def _best_integer_filling(levels: np.ndarray, n: int, P: float) -> np.ndarray:
    """Minimize sum(occ*e) + P*(number of doubly-occupied levels) over all
    integer occupation vectors with 0 <= occ_i <= 2, sum == n."""
    best, best_e = None, math.inf
    for occ in itertools.product((0, 1, 2), repeat=5):
        if sum(occ) != n:
            continue
        e = float(np.dot(occ, levels)) + P * sum(1 for o in occ if o == 2)
        if e < best_e - 1e-12:
            best_e, best = e, occ
    return np.array(best, dtype=float)


def _average_degenerate(levels: np.ndarray, occ: np.ndarray) -> np.ndarray:
    """Split occupancy equally within numerically degenerate level groups so
    the feature is continuous and invariant to eigenvalue ordering ties."""
    occ = occ.copy()
    i = 0
    while i < 5:
        j = i + 1
        while j < 5 and levels[j] - levels[j - 1] < DEGENERACY_TOL_EV:
            j += 1
        occ[i:j] = occ[i:j].mean()
        i = j
    return occ


def fill_d_levels(levels: np.ndarray, n_d: float, P: float) -> np.ndarray:
    """Occupancies of the sorted levels for a (possibly fractional) d count.

    Integer part by brute-force energy minimization; fractional counts
    interpolate linearly between the n and n+1 optima (continuous under
    doping); degenerate levels share occupancy equally.
    """
    n_d = float(min(max(n_d, 0.0), 10.0))
    n0 = int(math.floor(n_d))
    frac = n_d - n0
    occ = _best_integer_filling(levels, n0, P)
    if frac > 1e-9 and n0 < 10:
        occ = (1.0 - frac) * occ + frac * _best_integer_filling(levels, n0 + 1, P)
    return _average_degenerate(levels, occ)


def _unpaired(occ: np.ndarray) -> float:
    # per level, unpaired = occ for occ<=1, 2-occ for occ>1 (fractional-safe)
    return float(np.where(occ <= 1.0, occ, 2.0 - occ).sum())


def _frontier_gap(levels: np.ndarray, occ: np.ndarray) -> float:
    filled = np.where(occ > 1e-6)[0]
    if len(filled) == 0:
        return 0.0
    top = int(filled[-1])
    return float(levels[top] - levels[top - 1]) if top > 0 else 0.0


def site_cf_features(species: Sequence[Dict], neighbors: Sequence[Dict],
                     default_oxidation: float = 0.0) -> Dict:
    """CF feature block for one site.

    species: [{"symbol": str, "occupancy": float, "oxi_state"/"oxidation_state":
    float}, ...] (vacancy pseudo-species are skipped; missing/zero per-species
    oxidation falls back to default_oxidation, the node-level guessed value).
    neighbors: see aom_levels.
    Mixed sites fill per species (each with its own d count and pairing energy)
    and occupancy-average the occupancy vectors — a La1.85Sr0.15CuO4-style
    doped Cu sheet emits a fractional hole in the top level.
    Returns dict of cf_levels (5), cf_occ (5), cf_frontier_gap, cf_unpaired —
    all zeros when no species is d-block or there are no neighbors.
    """
    zero = {"cf_levels": [0.0] * 5, "cf_occ": [0.0] * 5,
            "cf_frontier_gap": 0.0, "cf_unpaired": 0.0}
    d_species = []
    for sp in species:
        sym = sp.get("symbol")
        if sym is None or sym == "__vac__":
            continue
        oxi = _species_oxidation(sp, default_oxidation)
        n_d = d_electron_count(sym, oxi)
        if n_d is not None and n_d > 1e-9:
            d_species.append((sp, oxi, n_d))
    if not d_species or not neighbors:
        return zero
    levels = aom_levels(neighbors)
    if levels[-1] - levels[0] < 1e-9 and abs(levels[0]) < 1e-9:
        return zero
    # Normalize over the TOTAL site occupancy (all non-vacancy species), not
    # just the d-species: a dilute dopant (Mg0.95Mn0.05) must emit a DILUTED
    # CF block (cf_unpaired 0.25, not the full d5's 5.0) — matching
    # site_valence_subshells' convention and the per-site DFT magmoms the
    # feature is calibrated against (review 2026-07-28).
    w_tot = sum(float(sp.get("occupancy", 1.0)) for sp in species
                if sp.get("symbol") not in (None, "__vac__"))
    occ_avg, unp_avg = np.zeros(5), 0.0
    lev_avg = np.zeros(5)
    for sp, oxi, n_d in d_species:
        w = float(sp.get("occupancy", 1.0))
        # per-species field scale (4d/5d see a larger Delta; eigenvalues of a
        # linearly-scaled matrix scale linearly, so this is exact)
        lev_sp = levels * metal_row_factor(sp["symbol"])
        P = pairing_energy_ev(sp["symbol"], oxi, n_d)
        occ = fill_d_levels(lev_sp, n_d, P)
        occ_avg += w * occ
        unp_avg += w * _unpaired(occ)
        lev_avg += w * lev_sp
    if w_tot < 1e-9:
        return zero
    occ_avg /= w_tot
    unp_avg /= w_tot
    lev_avg /= w_tot
    centered = lev_avg - lev_avg.mean()
    return {
        "cf_levels": [round(float(x), 6) for x in centered],
        "cf_occ": [round(float(x), 6) for x in occ_avg],
        "cf_frontier_gap": round(_frontier_gap(lev_avg, occ_avg), 6),
        "cf_unpaired": round(unp_avg, 6),
    }
