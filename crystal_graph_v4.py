#!/usr/bin/env python3
"""
crystal_graph_v4.py

Crystal graph builder — v4.

Two improvements over v3:

1. Self-consistent radical Voronoi
   --------------------------------
   v3 passed Shannon crystal radii extrapolated to CN=12 (the Hoppe steepest-
   slope extrapolation) into the Laguerre / radical Voronoi tessellation.  For
   large cations with few tabulated CNs (Ag⁺ tabulated only to CN=6, r=1.29 Å),
   the extrapolated CN=12 radius (≈2.08 Å) inflated the atom's power-diagram
   sphere, pulling in secondary-shell oxygen contacts as "core" bonds.

   v4 uses the *maximum tabulated* Shannon crystal radius (no extrapolation)
   as the initial connectivity radius.  After a first-pass Voronoi the
   per-atom tentative CN is used to look up the CN-specific Shannon radius;
   a second-pass Voronoi with the updated radii produces the final edge set.
   This 2-pass scheme converges for almost all compounds in a single update.

2. Hoppe ECoN bond weights
   ------------------------
   After the final edge set is determined, the Effective Coordination Number
   (ECoN) method of Hoppe (1979) is applied per atom to assign a continuous
   bond-strength weight to every incident edge.  The weight

       w_j = exp(1 − (l_j / l_av)⁶)

   is ≈1 for bonds near the weighted mean bond length and decays sharply for
   longer contacts.  l_av is solved iteratively (full Hoppe scheme) rather
   than approximated by l_min.

   Per-edge fields added:
     ecn_weight_source  — weight from the source atom's perspective
     ecn_weight_target  — weight from the target atom's perspective

   Per-node fields added:
     ecn_value          — sum of ecn_weight_source over all incident edges
                          (the continuous ECoN; ≈ integer CN for regular
                          polyhedra, lower for distorted or mixed-shell envs)

   The `coordination_sphere` edge label ("core" / "extended") is now derived
   from max(ecn_weight_source, ecn_weight_target) rather than from the raw
   Voronoi face-area fraction, making it invariant to differences in how the
   Voronoi distributes face area across element pairs.

All other node/edge/triplet/polyhedral-connection fields are identical to v3.
"""
from __future__ import annotations

import argparse
import functools
import json
import signal
import threading
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import math

import numpy as np
from scipy.spatial import Voronoi as ScipyVoronoi, QhullError

try:
    from tess import Container as _TessContainer
    _HAS_TESS = True
except ImportError:
    _HAS_TESS = False

from pymatgen.core import Element, Species, Structure
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from crystal_field_aom import site_cf_features, site_valence_subshells
from bond_valence import site_bvs_mixed

# Graph schema version. Bumped when node/edge schema changes meaningfully.
# v4.2 — adds species_vec (occupied species + __vac__ entry) for fractional
# occupation support; enforces sum-to-1 with tolerance and per-site
# cation/anion role-span check.
# v4.3 — per-node electronic-structure features baked at build time (ALL
# features live in the builder from here on): "valence" [n_s,n_p,n_d,n_f]
# occupancy-weighted subshell counts, and the AOM crystal-field block
# "cf_levels"[5] / "cf_occ"[5] / "cf_frontier_gap" / "cf_unpaired"
# (rotation-invariant sorted d-levels from ECoN-weighted bonding edges,
# HS/LS by energy minimization — see crystal_field_aom.py).
GRAPH_SCHEMA_VERSION = "v4.3"

# Sentinel symbol for the vacancy fraction of a partially occupied site.
# Appears only in `node["species_vec"]`; never in `node["species"]` (which
# remains occupied-species-only for back-compat with existing readers).
VACANCY_SYMBOL = "__vac__"

# Renormalise per-site total occupancy when |Σ occu − 1| <= OCCUPANCY_SUM_TOL;
# raise otherwise (Q11). 0.02 absorbs typical CIF refinement noise.
OCCUPANCY_SUM_TOL = 0.02

# Tie tolerance for dominant-species selection (Q10): two species are
# considered exactly tied if |Δ occu| <= OCCUPANCY_TIE_TOL, in which case
# alphabetical-symbol order breaks the tie deterministically.
OCCUPANCY_TIE_TOL = 1e-6

COMMON_FALLBACK_ANIONS = {"O", "F", "S", "Se", "Cl", "Br"}
ROMAN_CN = {
    1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI",
    7: "VII", 8: "VIII", 9: "IX", 10: "X", 11: "XI", 12: "XII",
    13: "XIII", 14: "XIV",
}
SPIN_STATES = ("", "High Spin", "Low Spin")

# Allen electronegativity values (χ_Allen).
# Sources:
#   Allen (1989) JACS 111, 9003          — periods 1-3, main group periods 4-6
#   Mann, Meek, Allen (2000) JACS 122, 2780  — d-block transition metals
#   Mann et al. (2000) JACS 122, 5132    — lanthanides and actinides
ALLEN_ELECTRONEGATIVITY: Dict[str, float] = {
    "H": 2.300, "He": 4.160,
    "Li": 0.912, "Be": 1.576, "B": 2.051, "C": 2.544, "N": 3.066,
    "O": 3.610, "F": 4.193, "Ne": 4.787,
    "Na": 0.869, "Mg": 1.293, "Al": 1.613, "Si": 1.916, "P": 2.253,
    "S": 2.589, "Cl": 2.869, "Ar": 3.242,
    "K": 0.734, "Ca": 1.034,
    "Ga": 1.756, "Ge": 1.994, "As": 2.211, "Se": 2.424, "Br": 2.685, "Kr": 2.966,
    "Sc": 1.190, "Ti": 1.380, "V": 1.530, "Cr": 1.650, "Mn": 1.750,
    "Fe": 1.800, "Co": 1.840, "Ni": 1.880, "Cu": 1.850, "Zn": 1.590,
    "Rb": 0.706, "Sr": 0.963,
    "In": 1.656, "Sn": 1.824, "Sb": 1.984, "Te": 2.158, "I": 2.359, "Xe": 2.582,
    "Y": 1.120, "Zr": 1.320, "Nb": 1.410, "Mo": 1.470, "Tc": 1.510,
    "Ru": 1.540, "Rh": 1.560, "Pd": 1.580, "Ag": 1.870, "Cd": 1.520,
    "Cs": 0.659, "Ba": 0.881,
    "Tl": 1.789, "Pb": 1.854, "Bi": 2.010, "Po": 2.190, "At": 2.390, "Rn": 2.600,
    "Hf": 1.160, "Ta": 1.340, "W": 1.470, "Re": 1.600, "Os": 1.650,
    "Ir": 1.680, "Pt": 1.720, "Au": 1.920, "Hg": 1.760,
    "La": 1.080, "Ce": 1.080, "Pr": 1.070, "Nd": 1.070, "Pm": 1.070,
    "Sm": 1.070, "Eu": 1.010, "Gd": 1.110, "Tb": 1.100, "Dy": 1.100,
    "Ho": 1.100, "Er": 1.110, "Tm": 1.110, "Yb": 1.060, "Lu": 1.140,
    "Fr": 0.670, "Ra": 0.890,
    "Ac": 1.000, "Th": 1.110, "Pa": 1.140, "U": 1.220, "Np": 1.220,
    "Pu": 1.220, "Am": 1.200, "Cm": 1.200,
}


# ---------------------------------------------------------------------------
# Site species helpers
# ---------------------------------------------------------------------------

def _normalize_site_occupancies(
    species_info: List[Dict[str, Any]], site_idx: int
) -> List[Dict[str, Any]]:
    """Validate and lightly normalise per-site occupancies (Q11).

    Returns species_info with occupancies adjusted to absorb refinement noise:
      - Σ occu within (1 - tol, 1 + tol]: renormalise to sum exactly 1.0.
      - Σ occu < 1 - tol: leave as-is (partial occupation, implicit vacancy).
      - Σ occu > 1 + tol: raise — physically impossible.
    """
    total = sum(sp["occupancy"] for sp in species_info)
    if total > 1.0 + OCCUPANCY_SUM_TOL:
        raise ValueError(
            f"Site {site_idx}: sum of occupancies {total:.4f} exceeds 1 by more "
            f"than tolerance {OCCUPANCY_SUM_TOL}; "
            f"species={[(sp['symbol'], sp['occupancy']) for sp in species_info]}"
        )
    if 1.0 - OCCUPANCY_SUM_TOL < total <= 1.0 + OCCUPANCY_SUM_TOL and abs(total - 1.0) > 1e-12:
        scale = 1.0 / total
        for sp in species_info:
            sp["occupancy"] = sp["occupancy"] * scale
    return species_info


def _get_site_species_info(site, site_idx: int = -1) -> List[Dict[str, Any]]:
    if getattr(site, "is_ordered", True):
        specie = site.specie
        oxi = getattr(specie, "oxi_state", None)
        return [{
            "symbol": specie.symbol,
            "occupancy": 1.0,
            "oxi_state": float(oxi) if oxi is not None else 0.0,
            "has_explicit_oxi": oxi is not None,
        }]
    result = []
    for specie, occ in site.species.items():
        oxi = getattr(specie, "oxi_state", None)
        result.append({
            "symbol": specie.symbol,
            "occupancy": float(occ),
            "oxi_state": float(oxi) if oxi is not None else 0.0,
            "has_explicit_oxi": oxi is not None,
        })
    return _normalize_site_occupancies(result, site_idx)


def _vacancy_fraction(species_info: List[Dict[str, Any]]) -> float:
    occupied = sum(sp["occupancy"] for sp in species_info)
    return max(0.0, 1.0 - occupied)


def _dominant_symbol(species_info: List[Dict[str, Any]]) -> str:
    """Highest-occupancy symbol with alphabetical tie-break (Q10).

    Deterministic so that graph caches hash consistently across runs even
    when two species share the same occupancy within OCCUPANCY_TIE_TOL.
    """
    if not species_info:
        return VACANCY_SYMBOL
    max_occ = max(sp["occupancy"] for sp in species_info)
    tied = [sp["symbol"] for sp in species_info
            if abs(sp["occupancy"] - max_occ) <= OCCUPANCY_TIE_TOL]
    return min(tied)


def _build_species_vec(species_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Canonical full-distribution species vector (Q1).

    Includes a __vac__ entry when Σ occupied < 1.  Downstream cost functions
    consume this as the authoritative per-node species distribution.
    """
    vec = [{"symbol": sp["symbol"], "occupancy": float(sp["occupancy"])}
           for sp in species_info]
    vac = _vacancy_fraction(species_info)
    if vac > 1e-9:
        vec.append({"symbol": VACANCY_SYMBOL, "occupancy": float(vac)})
    return vec


def _weighted_avg(species_info: List[Dict[str, Any]], value_fn) -> Optional[float]:
    total_weight = 0.0
    weighted_sum = 0.0
    for sp in species_info:
        val = value_fn(sp)
        if val is None:
            continue
        weighted_sum += sp["occupancy"] * float(val)
        total_weight += sp["occupancy"]
    if total_weight < 1e-8:
        return None
    return weighted_sum / total_weight


# ---------------------------------------------------------------------------
# Electronegativity
# ---------------------------------------------------------------------------

def _pauling_electronegativity(symbol: str) -> Optional[float]:
    try:
        val = Element(symbol).X
        return float(val) if val is not None else None
    except Exception:
        return None


def _allen_electronegativity(symbol: str) -> Optional[float]:
    return ALLEN_ELECTRONEGATIVITY.get(symbol)


def _site_pauling_electronegativity(species_info: List[Dict[str, Any]]) -> Optional[float]:
    return _weighted_avg(species_info, lambda sp: _pauling_electronegativity(sp["symbol"]))


def _site_allen_electronegativity(species_info: List[Dict[str, Any]]) -> Optional[float]:
    return _weighted_avg(species_info, lambda sp: _allen_electronegativity(sp["symbol"]))


# ---------------------------------------------------------------------------
# Atomic (fallback) radii
# ---------------------------------------------------------------------------

def _atomic_radius_angstrom(symbol: str) -> Tuple[float, str]:
    element = Element(symbol)
    if element.atomic_radius is not None:
        return float(element.atomic_radius), "atomic_radius"
    if element.atomic_radius_calculated is not None:
        return float(element.atomic_radius_calculated), "atomic_radius_calculated"
    if element.van_der_waals_radius is not None:
        return float(element.van_der_waals_radius), "van_der_waals_radius"
    return 1.0, "default_1.0"


def _oxidation_for_species(oxidation_state: float) -> int | float:
    oxi_value = float(oxidation_state)
    if abs(oxi_value - round(oxi_value)) < 1e-8:
        return int(round(oxi_value))
    return oxi_value


# ---------------------------------------------------------------------------
# Shannon crystal radii — v4 key change: no extrapolation beyond max-known CN
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1024)
def _max_known_shannon_crystal_radius_angstrom(
    symbol: str, oxidation_state: float
) -> Tuple[Optional[float], str]:
    """
    Return the Shannon crystal radius at the *highest tabulated* CN for this
    ion.  Does NOT extrapolate.  This is used as the initial radical-Voronoi
    connectivity radius in the self-consistent loop, preventing inflated
    power-diagram spheres for large cations like Ag⁺ or K⁺ whose tabulated
    data only extends to CN=6.
    """
    if abs(float(oxidation_state)) <= 1e-8:
        return None, "oxidation_state_zero"
    try:
        specie = Species(symbol, _oxidation_for_species(oxidation_state))
    except Exception:
        return None, "invalid_species_for_shannon"

    cn_to_radius: Dict[int, float] = {}
    for cn_int, cn_label in ROMAN_CN.items():
        spin_vals: List[float] = []
        for spin in SPIN_STATES:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="Specified spin=.*not consistent.*"
                    )
                    val = specie.get_shannon_radius(
                        cn=cn_label, spin=spin, radius_type="crystal"
                    )
                spin_vals.append(float(val))
            except Exception:
                continue
        if spin_vals:
            cn_to_radius[cn_int] = float(np.mean(spin_vals))

    if not cn_to_radius:
        return None, "missing_shannon_crystal_data"

    max_cn = max(cn_to_radius.keys())
    return cn_to_radius[max_cn], f"shannon_crystal_max_cn_{ROMAN_CN[max_cn]}"


@functools.lru_cache(maxsize=2048)
def _shannon_radius_angstrom(
    symbol: str, oxidation_state: float, coordination_number: int
) -> Tuple[Optional[float], str]:
    """
    Shannon crystal radius at a specific CN.  Returns None if the combination
    is not in the Shannon tables (no extrapolation).
    """
    if coordination_number <= 0:
        return None, "invalid_coordination_number"
    if abs(float(oxidation_state)) <= 1e-8:
        return None, "oxidation_state_zero"
    cn_label = ROMAN_CN.get(int(coordination_number))
    if cn_label is None:
        return None, "unsupported_coordination_number"
    try:
        specie = Species(symbol, _oxidation_for_species(oxidation_state))
    except Exception:
        return None, "invalid_species_for_shannon"
    for spin in SPIN_STATES:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Specified spin=.*not consistent.*"
                )
                radius = specie.get_shannon_radius(
                    cn=cn_label, spin=spin, radius_type="crystal"
                )
            return float(radius), f"shannon_crystal_cn_{cn_label}_spin_{spin or 'none'}"
        except Exception:
            continue
    return None, f"missing_shannon_crystal_cn_{cn_label}"


def _connectivity_radius_angstrom(
    symbol: str, oxidation_state: float, oxidation_state_source: str
) -> Tuple[float, str]:
    """
    Connectivity radius for the radical Voronoi power diagram.

    v4 change: caps at the *maximum tabulated* Shannon crystal CN.  This
    prevents the inflated-sphere problem that arose in v3 when large cations
    (Ag⁺, K⁺) with few tabulated CNs were extrapolated to CN=12.
    """
    if oxidation_state_source != "unavailable_default_0":
        r, src = _max_known_shannon_crystal_radius_angstrom(symbol, oxidation_state)
        if r is not None:
            return r, src
        # Non-integer oxi states — retry with nearest integer.
        rounded = float(round(oxidation_state))
        if rounded != 0.0 and abs(rounded - oxidation_state) > 1e-8:
            r2, src2 = _max_known_shannon_crystal_radius_angstrom(symbol, rounded)
            if r2 is not None:
                return r2, f"rounded_oxi_{src2}"
        r_at, src_at = _atomic_radius_angstrom(symbol)
        return r_at, f"fallback_{src_at}"
    r_at, src_at = _atomic_radius_angstrom(symbol)
    return r_at, f"no_oxidation_{src_at}"


def _site_connectivity_radius(
    species_info: List[Dict[str, Any]], oxidation_state_source: str
) -> Tuple[float, str]:
    if len(species_info) == 1:
        sp = species_info[0]
        return _connectivity_radius_angstrom(sp["symbol"], sp["oxi_state"], oxidation_state_source)
    weighted_r = 0.0
    total_occ = 0.0
    sources: set = set()
    for sp in species_info:
        r, src = _connectivity_radius_angstrom(sp["symbol"], sp["oxi_state"], oxidation_state_source)
        weighted_r += sp["occupancy"] * r
        total_occ += sp["occupancy"]
        sources.add(src)
    if total_occ < 1e-8:
        return 1.0, "no_occupancy"
    return weighted_r / total_occ, f"disordered_weighted_avg({'|'.join(sorted(sources))})"


def _site_shannon_radius_angstrom(
    species_info: List[Dict[str, Any]],
    coordination_number: int,
    oxidation_state_source: str,
) -> Tuple[float, str]:
    """
    Shannon crystal radius at the given CN.

    v4 change: if the exact CN is not in the Shannon tables, falls back to the
    *max-known* tabulated radius rather than extrapolating.  This keeps
    bond_length_over_sum_radii physically meaningful even for under-tabulated
    ions like Ag⁺ at CN=12.
    """
    if len(species_info) == 1:
        sp = species_info[0]
        if oxidation_state_source == "unavailable_default_0":
            r, src = _atomic_radius_angstrom(sp["symbol"])
            return r, f"no_oxidation_{src}"
        # 1. Try exact CN.
        r, src = _shannon_radius_angstrom(sp["symbol"], sp["oxi_state"], coordination_number)
        if r is not None:
            return r, src
        # 2. Cap at max-known CN (no extrapolation).
        r2, src2 = _max_known_shannon_crystal_radius_angstrom(sp["symbol"], sp["oxi_state"])
        if r2 is not None:
            return r2, f"max_known_cn_fallback_{src2}"
        # 3. Atomic radius last resort.
        r3, src3 = _atomic_radius_angstrom(sp["symbol"])
        return r3, f"fallback_{src3}"

    weighted_r = 0.0
    total_occ = 0.0
    for sp in species_info:
        if oxidation_state_source == "unavailable_default_0":
            r, _ = _atomic_radius_angstrom(sp["symbol"])
        else:
            r, _ = _shannon_radius_angstrom(sp["symbol"], sp["oxi_state"], coordination_number)
            if r is None:
                r2, _ = _max_known_shannon_crystal_radius_angstrom(sp["symbol"], sp["oxi_state"])
                r = r2 if r2 is not None else _connectivity_radius_angstrom(
                    sp["symbol"], sp["oxi_state"], oxidation_state_source
                )[0]
        weighted_r += sp["occupancy"] * r
        total_occ += sp["occupancy"]
    if total_occ < 1e-8:
        return 1.0, "no_occupancy"
    return weighted_r / total_occ, "disordered_weighted_avg_shannon"


# ---------------------------------------------------------------------------
# Oxidation state guessing
# ---------------------------------------------------------------------------

def _run_with_timeout(func, timeout: int = 30):
    """Run ``func()`` with a wall-clock timeout.

    Returns ``(result, True)`` on success, ``(None, False)`` on timeout. Used to
    bound pathological pymatgen oxidation-state enumeration that can otherwise
    run for hours on large many-element compositions. Non-timeout exceptions
    propagate to the caller. POSIX uses SIGALRM (exact); other platforms use a
    daemon thread (the worker keeps running in the background after timeout, but
    the main thread is unblocked).
    """
    if hasattr(signal, "SIGALRM"):
        class _Timeout(Exception):
            pass

        def _handle_alarm(signum, frame):
            raise _Timeout()

        old_handler = signal.signal(signal.SIGALRM, _handle_alarm)
        signal.alarm(timeout)
        try:
            return func(), True
        except _Timeout:
            return None, False
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        result: list = [None]
        done: list = [False]

        def _worker():
            try:
                result[0] = func()
                done[0] = True
            except Exception:
                pass

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive() or not done[0]:
            return None, False
        return result[0], True


def _oxi_guess_all_with_timeout(structure, timeout: int = 30):
    """Run oxi_state_guesses(all_oxi_states=True) with a wall-clock timeout.

    Uses SIGALRM on POSIX (exact, zero overhead) and a daemon thread on
    Windows (thread keeps running silently in background after timeout, but
    the main thread is unblocked and returns the fallback immediately).

    Returns (guesses, oxi_source) in both cases.
    """
    if hasattr(signal, "SIGALRM"):
        # POSIX path — clean signal-based timeout.
        class _Timeout(Exception):
            pass

        def _handle_alarm(signum, frame):
            raise _Timeout()

        old_handler = signal.signal(signal.SIGALRM, _handle_alarm)
        signal.alarm(timeout)
        try:
            guesses = structure.composition.oxi_state_guesses(all_oxi_states=True)
            return guesses, "composition_guess_all_oxi"
        except _Timeout:
            return [], "unavailable_default_0"
        except ValueError:
            # Fractional (doped / sub-stoichiometric) compositions can't be
            # charge-balance analysed ("requires integer values").
            return [], "unavailable_default_0"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        # Windows path — daemon thread; main thread gives up after timeout.
        result: list = [None]

        def _worker():
            try:
                result[0] = structure.composition.oxi_state_guesses(all_oxi_states=True)
            except Exception:
                pass

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive() or result[0] is None:
            return [], "unavailable_default_0"
        return result[0], "composition_guess_all_oxi"


def _guess_site_oxidation_states(
    structure: Structure, species_infos: List[List[Dict[str, Any]]]
) -> Tuple[List[float], str]:
    has_all_explicit = all(
        sp["has_explicit_oxi"]
        for sp_info in species_infos
        for sp in sp_info
    )
    if has_all_explicit:
        oxi_states = []
        for sp_info in species_infos:
            avg = _weighted_avg(sp_info, lambda sp: sp["oxi_state"])
            oxi_states.append(avg if avg is not None else 0.0)
        return oxi_states, "site_explicit"

    try:
        # 30s wall-clock cap: the max_sites=-1 enumeration explodes
        # combinatorially on some large many-element compositions and can run
        # for hours. On timeout, fall through to the all-oxi path (also capped)
        # and ultimately the neutral / common-anion fallback.
        guesses, ok = _run_with_timeout(
            lambda: structure.composition.oxi_state_guesses(max_sites=-1), timeout=30)
        if not ok:
            guesses = []
    except ValueError:
        # Fractional (doped / sub-stoichiometric) compositions raise
        # "Charge balance analysis requires integer values in Composition!".
        # Fall through to the all-oxi-state path (and ultimately the
        # neutral / common-anion fallback) instead of failing the build.
        guesses = []
    oxi_source = "composition_guess"
    if not guesses:
        guesses, oxi_source = _oxi_guess_all_with_timeout(structure, timeout=30)

    if guesses:
        element_oxi = {str(el): float(val) for el, val in guesses[0].items()}
        guessed = []
        for sp_info in species_infos:
            for sp in sp_info:
                sp["oxi_state"] = element_oxi.get(sp["symbol"], 0.0)
            avg = _weighted_avg(sp_info, lambda sp: sp["oxi_state"])
            guessed.append(avg if avg is not None else 0.0)
        return guessed, oxi_source

    return [0.0] * len(structure), "unavailable_default_0"


# ---------------------------------------------------------------------------
# Ion role assignment
# ---------------------------------------------------------------------------

def _determine_ion_roles(
    species_infos: List[List[Dict[str, Any]]],
    oxidation_states: List[float],
    oxidation_state_source: str,
) -> Tuple[List[str], bool, str]:
    # Q2: per-site role-span check.  Mixed cation+anion species on the same
    # crystallographic site has no well-defined categorical role.  Q2(a)
    # keeps the role categorical (weighted-average) and raises if the
    # individual species span sign — this case is physically vanishingly
    # rare in our target materials, so a hard error is preferable to silent
    # misrole.  Only enforce when oxidation states are reliable.
    if oxidation_state_source != "unavailable_default_0":
        for idx, sp_info in enumerate(species_infos):
            signs = {("+" if sp["oxi_state"] > 0
                      else ("-" if sp["oxi_state"] < 0 else "0"))
                     for sp in sp_info
                     if sp["occupancy"] > 1e-9}
            if "+" in signs and "-" in signs:
                raise ValueError(
                    f"Site {idx}: occupied species span cation+anion oxidation "
                    f"states; categorical role is ill-defined. "
                    f"species={[(sp['symbol'], sp['occupancy'], sp['oxi_state']) for sp in sp_info]}"
                )

    if oxidation_state_source != "unavailable_default_0":
        roles = [
            "cation" if o > 0 else ("anion" if o < 0 else "neutral")
            for o in oxidation_states
        ]

        # Inconsistent-guess detection: when oxidation states came from
        # composition_guess (pymatgen's compositional fallback after BV
        # analysis fails) AND the result mixes "neutral" atoms with
        # "cation"/"anion" atoms, the guess is internally inconsistent.
        # composition_guess fits a charge-balanced ionic interpretation,
        # but a genuinely ionic compound shouldn't have neutral atoms
        # sitting next to ionic ones — that pattern is the signature of
        # a covalent / cluster compound (e.g. carboranes like B2H4C,
        # where pymatgen guesses C=-4, H=+1, B=0 because the H/C charges
        # already balance and B gets dropped).  Trusting that mixed
        # labelling propagates wrong roles into the graph builder's
        # role-aware filters and causes spurious role-swap firing in
        # GED matching.  Override all roles to "neutral" so downstream
        # treats the structure uniformly as a covalent framework.
        if oxidation_state_source.startswith("composition_guess"):
            has_neutral = any(r == "neutral" for r in roles)
            has_charged = any(r in ("cation", "anion") for r in roles)
            if has_neutral and has_charged:
                roles = ["neutral"] * len(roles)
                return roles, False, "composition_guess_inconsistent_neutralised"

        has_cation = any(r == "cation" for r in roles)
        has_anion  = any(r == "anion"  for r in roles)
        return roles, (has_cation and has_anion), "oxidation_state_sign"

    site_symbols = [_dominant_symbol(sp_info) for sp_info in species_infos]
    has_common_anion = any(s in COMMON_FALLBACK_ANIONS for s in site_symbols)
    if has_common_anion:
        roles = [
            "anion" if _dominant_symbol(sp_info) in COMMON_FALLBACK_ANIONS else "cation"
            for sp_info in species_infos
        ]
        return roles, True, "fallback_common_anions_O_F_S_Se_Cl_Br"

    return ["neutral"] * len(species_infos), False, "fallback_all_neutral"


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

def _load_unit_cell_structure_from_cif(cif_path: str) -> Structure:
    parser = CifParser(cif_path)
    structures = parser.parse_structures(primitive=False, symmetrized=False)
    if not structures:
        raise ValueError(f"No structures parsed from CIF: {cif_path}")
    return structures[0]


def _canonical_edge(
    i: int, j: int, offset: Tuple[int, int, int]
) -> Tuple[int, int, Tuple[int, int, int]]:
    if i < j:
        return i, j, offset
    if i > j:
        return j, i, tuple(-x for x in offset)
    # Self-image edge (i == j): the contact to the +offset image and to the
    # -offset image are the two ends of the SAME undirected periodic edge, so
    # dedupe them by forcing a canonical offset sign (first non-zero component
    # positive). Without this the +off/-off pair would be counted as two edges,
    # doubling CN/ECN for monatomic cells.
    off = tuple(int(x) for x in offset)
    for c in off:
        if c > 0:
            return i, j, off
        if c < 0:
            return i, j, tuple(-x for x in off)
    return i, j, off  # all-zero offset = true self-loop (not emitted as an edge)


# ---------------------------------------------------------------------------
# Voronoi face-weight computation  (identical kernels to v3)
# ---------------------------------------------------------------------------

def _polygon_area_3d(verts: np.ndarray) -> float:
    if len(verts) < 3:
        return 0.0
    v0 = verts[0]
    total = np.zeros(3)
    for k in range(1, len(verts) - 1):
        total += np.cross(verts[k] - v0, verts[k + 1] - v0)
    return 0.5 * float(np.linalg.norm(total))


def _compute_voronoi_weights_scipy(
    cart_vecs: np.ndarray,
    max_neighbors: int = 80,
) -> np.ndarray:
    n = len(cart_vecs)
    if n == 0:
        return np.zeros(0)

    dists = np.linalg.norm(cart_vecs, axis=1)
    order = np.argsort(dists)
    if n > max_neighbors:
        order = order[:max_neighbors]
    selected_vecs = cart_vecs[order]

    points = np.vstack([np.zeros((1, 3)), selected_vecs])
    try:
        vor = ScipyVoronoi(points)
    except (QhullError, Exception):
        return np.zeros(n)

    m = len(order)
    raw_areas = np.zeros(m)
    ridge_points   = vor.ridge_points
    ridge_vertices = vor.ridge_vertices

    for k in range(len(ridge_points)):
        p0, p1 = int(ridge_points[k, 0]), int(ridge_points[k, 1])
        if p0 == 0:
            nbr_pos = p1 - 1
        elif p1 == 0:
            nbr_pos = p0 - 1
        else:
            continue
        if nbr_pos < 0 or nbr_pos >= m:
            continue
        vert_ids = ridge_vertices[k]
        if -1 in vert_ids:
            continue
        raw_areas[nbr_pos] = _polygon_area_3d(vor.vertices[vert_ids])

    total = raw_areas.sum()
    if total < 1e-10:
        return np.zeros(n)

    weights_selected = raw_areas / total
    weights = np.zeros(n)
    for local_idx, orig_idx in enumerate(order):
        weights[orig_idx] = weights_selected[local_idx]
    return weights


def _compute_voronoi_weights_radical(
    cart_vecs: np.ndarray,
    center_radius: float,
    neighbor_radii: np.ndarray,
    max_neighbors: int = 80,
) -> np.ndarray:
    """
    Radical Voronoi (Laguerre / power diagram) via tess/Voro++.

    The power-diagram boundary between atoms i and j lies at
        d_ij/2 + (r_i² − r_j²) / (2·d_ij)
    from atom i, so atoms with larger radii "push" boundaries outward, giving
    them larger cells.  Using the max-known Shannon crystal radius (v4 change)
    rather than an extrapolated CN=12 radius produces physically correct cell
    sizes for large cations like Ag⁺ or K⁺.
    """
    n = len(cart_vecs)
    if n == 0:
        return np.zeros(0)

    dists = np.linalg.norm(cart_vecs, axis=1)
    order = np.argsort(dists)
    if n > max_neighbors:
        order = order[:max_neighbors]
    selected_vecs   = cart_vecs[order]
    selected_radii  = neighbor_radii[order]
    m = len(order)

    try:
        max_dist = float(dists[order[-1]]) if m > 0 else 1.0
        L = 2.0 * (max_dist + 1.0)
        shift = L / 2.0

        pts = [[shift, shift, shift]]
        radii_list = [center_radius]
        for k in range(m):
            v = selected_vecs[k]
            pts.append([float(v[0]) + shift, float(v[1]) + shift, float(v[2]) + shift])
            radii_list.append(float(selected_radii[k]))

        c = _TessContainer(pts, limits=(L, L, L), periodic=False, radii=radii_list)

        raw_areas = np.zeros(m)
        for cell in c:
            if cell.id != 0:
                continue
            for nbr_id, area in zip(cell.neighbors(), cell.face_areas()):
                if nbr_id <= 0:
                    continue
                nbr_pos = nbr_id - 1
                if 0 <= nbr_pos < m:
                    raw_areas[nbr_pos] = float(area)
            break

        total = raw_areas.sum()
        if total < 1e-10:
            return _compute_voronoi_weights_scipy(cart_vecs, max_neighbors)

        weights_selected = raw_areas / total
        weights = np.zeros(n)
        for local_idx, orig_idx in enumerate(order):
            weights[orig_idx] = weights_selected[local_idx]
        return weights

    except Exception:
        return _compute_voronoi_weights_scipy(cart_vecs, max_neighbors)


def _compute_voronoi_weights(
    cart_vecs: np.ndarray,
    center_radius: float = 1.0,
    neighbor_radii: Optional[np.ndarray] = None,
    max_neighbors: int = 80,
) -> np.ndarray:
    """Dispatch: radical Voronoi via tess if available, else scipy."""
    if _HAS_TESS and neighbor_radii is not None:
        return _compute_voronoi_weights_radical(
            cart_vecs, center_radius, neighbor_radii, max_neighbors
        )
    return _compute_voronoi_weights_scipy(cart_vecs, max_neighbors)


# ---------------------------------------------------------------------------
# ECoN — Hoppe (1979) effective coordination number
# ---------------------------------------------------------------------------

def _compute_econ_weights(
    bond_lengths: np.ndarray,
    max_iter: int = 20,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Compute the Hoppe ECoN bond-strength weights for a single centre atom.

    The weighted mean bond length l_av satisfies:

        l_av = Σ_j  l_j · exp(1 − (l_j/l_av)⁶)
               ─────────────────────────────────
               Σ_j        exp(1 − (l_j/l_av)⁶)

    solved iteratively starting from l_av = l_min (the full Hoppe scheme).

    Parameters
    ----------
    bond_lengths : (N,) array of bond lengths for all incident edges,
                   in any order.

    Returns
    -------
    weights : (N,) array.  w_j = exp(1 − (l_j/l_av)⁶).
              Values are ≈ 1 for bonds near l_av and decay sharply for
              longer contacts.  Values can exceed 1.0 for bonds shorter
              than l_av (normal in distorted octahedra).
    """
    if len(bond_lengths) == 0:
        return np.zeros(0)

    l = np.asarray(bond_lengths, dtype=float)
    l_av = float(np.min(l))          # conservative start: shortest bond

    for _ in range(max_iter):
        exponents = 1.0 - (l / l_av) ** 6
        w = np.exp(exponents)
        new_l_av = float(np.dot(l, w) / np.sum(w))
        if abs(new_l_av - l_av) < tol:
            l_av = new_l_av
            break
        l_av = new_l_av

    return np.exp(1.0 - (l / l_av) ** 6)


# ---------------------------------------------------------------------------
# Main graph builder
# ---------------------------------------------------------------------------

def build_crystal_graph_from_cif(
    cif_path: str,
    extended_weight_threshold: float = 0.005,
    hard_cap: int = 14,
    max_search_radius: float = 8.0,
    voronoi_max_neighbors: int = 80,
    max_bond_ratio: float = 2.0,
    ecn_core_threshold: float = 0.5,
    legacy_strict_role_filter: bool = False,
    same_role_max_bond_ratio: float = 1.15,
    same_role_strong_voronoi_threshold: float = 0.08,
    opposite_role_max_bond_ratio: float = 1.2,
    dihedral_neighbors_per_side: int = 3,
    compute_spacegroup: bool = True,
) -> Dict[str, Any]:
    """
    Build a JSON-serializable crystal graph from a CIF file (v4).

    Edge selection
    --------------
    Two-pass self-consistent radical Voronoi (tess/Voro++ if available, else
    scipy fallback).  Pass 1 uses the max-known Shannon crystal radius; the
    tentative per-atom CN from pass 1 updates the radii for pass 2, which
    determines the final edge set.

    An edge is included if max(voronoi_weight_source, voronoi_weight_target)
    ≥ extended_weight_threshold AND it survives the cation/anion filter AND
    the per-centre distance ratio guard (max_bond_ratio × d_min).

    ECoN labelling
    --------------
    After the final edge set is fixed, the Hoppe ECoN is computed per atom
    over its incident edges.  The per-edge weight is stored as
    ecn_weight_source / ecn_weight_target and determines the
    coordination_sphere label ("core" / "extended"):

        "core"     if max(ecn_weight_source, ecn_weight_target) ≥ ecn_core_threshold
        "extended" otherwise

    Parameters
    ----------
    extended_weight_threshold : Minimum Voronoi face-area fraction to include
                                an edge (default 0.005 = 0.5 %).
    hard_cap                  : Maximum edges per atom (default 14).
    max_search_radius         : Neighbour search radius in Å (default 8).
    voronoi_max_neighbors     : Max points fed to Voronoi per site (default 80).
    max_bond_ratio            : Per-centre distance guard (default 2.0).
    ecn_core_threshold        : ECoN weight ≥ this → "core" (default 0.5).
                                A bond at 1.12× the shortest bond has ECoN
                                weight ≈ 0.37; at 1.06× ≈ 0.70.  0.5 is a
                                natural mid-point between the two shells of a
                                distorted octahedron.
    legacy_strict_role_filter : When True (legacy behaviour), reject all
                                cation-cation and anion-anion candidate pairs
                                before edge selection.  When False (default,
                                v4.1+), let Voronoi face weight + a
                                tightened distance-ratio guard
                                (``same_role_max_bond_ratio``) gate same-role
                                pairs.  Voronoi weight alone admits next-
                                nearest same-role contacts in close-packed
                                ionic structures (12 next-near O-O in
                                SrTiO3, etc.); the distance-ratio guard
                                rejects those while keeping covalent same-
                                role bonds (P-P in KPSe3 dimers, B-B in
                                borides) where the same-role contact IS the
                                shortest or near-shortest bond.
    same_role_max_bond_ratio  : Maximum ratio of (same-role bond distance)
                                to (shortest bond at either endpoint) for
                                a same-role pair to be admitted.  Default
                                1.15 — keeps P-P at 2.21 Å (ratio ≈ 1.0
                                vs P's d_min = P-P itself) and B-B at
                                1.83 Å (ratio ≈ 1.0); rejects O-O at
                                2.76 Å in cubic perovskite (ratio ≈ 1.42
                                vs O-Ti = 1.95) and Sr-Sr at 3.91 Å
                                (ratio ≈ 1.42 vs Sr-O = 2.76).  Only
                                applied when ``legacy_strict_role_filter``
                                is False.
    opposite_role_max_bond_ratio :
                                Maximum ratio of (opposite-role bond
                                distance) to (closest same-role geometric
                                distance at either endpoint) for an
                                opposite-role bond to be admitted.  Default
                                1.2 — bounds the spatial extent of cation-
                                anion edges by the lattice scale set by
                                like-charge atoms.  Catches BaCO3-style
                                cases where the extended sphere admits long
                                cation-anion bonds (Ba-O at 4.14 Å > 1.2 ×
                                3.25 Å Ba-C = 3.90 Å cap → excluded) past
                                closer same-role neighbours that were
                                excluded by the same-role guard, leaving
                                the cation appearing 12-coordinate to one
                                anion type alone.  The same-role distance
                                is read from ``per_center_all`` (geometric,
                                all atom types) plus self-images so a
                                single-atom-per-element primitive cell
                                (zinc-blende ZnS, NaCl) gets a finite
                                reference; otherwise the cap would behave
                                inconsistently between cells with one vs.
                                multiple atoms-per-element.  Only applied
                                when ``legacy_strict_role_filter`` is
                                False.  κ=1.2 was chosen empirically:
                                κ=1.1 over-prunes brownmillerite Ca-O at
                                3.5–3.9 Å and BeO long bonds; κ≥1.27
                                re-admits BaCO3's 4.14 Å Ba-O.

    Node payload
    ------------
    element, species, is_disordered, occupancy_variance_flag,
    oxidation_state, ion_role, frac_coords, cart_coords,
    chi_pauling, chi_allen, coordination_number, cn_core, cn_extended,
    ecn_value, shannon_radius_angstrom, shannon_radius_source,
    sharing_mode_hist,
    nearest_neighbors: list of up to 20 distance-ranked contacts
      (all atom types, independent of Voronoi edge selection), each entry
      {node_id, to_jimage, distance}.

    Edge payload
    ------------
    id, source, target, to_jimage, periodic,
    coordination_sphere ("core" | "extended"),
    bond_length, cart_vec, raw_neighbor_distance,
    bond_length_over_sum_radii, delta_chi_pauling, delta_chi_allen,
    voronoi_weight_source, voronoi_weight_target,
    ecn_weight_source, ecn_weight_target.

    Polyhedral edges
    ----------------
    Second-neighbour edges between atoms sharing ≥1 bridging bond partner.
    {id, node_a, node_b, to_jimage, path_type, shared_count, mode,
     angles_deg[], path_lengths[], mean_angle_deg, std_angle_deg,
     mean_path_length, std_path_length, direct_distance}
    path_type: "cation-anion-cation" | "anion-cation-anion" | "other"
    mode: "corner" (1 shared), "edge" (2), "face" (3), "multi_N" (N>3)
    Replaces the separate triplets and polyhedral_connections lists from v3.
    """
    # Accept either a CIF path (str/os.PathLike) or an already-built pymatgen
    # Structure (e.g. an in-memory MPtrj trajectory frame). Passing a Structure
    # skips the CIF round-trip — see build_crystal_graph_from_structure below.
    structure = (cif_path if isinstance(cif_path, Structure)
                 else _load_unit_cell_structure_from_cif(cif_path))
    lattice   = structure.lattice
    n_nodes   = len(structure)

    species_infos = [_get_site_species_info(site, idx) for idx, site in enumerate(structure)]
    oxidation_states, oxidation_state_source = _guess_site_oxidation_states(
        structure, species_infos
    )
    ion_roles, enforce_opposite_charge_edges, ion_role_source = _determine_ion_roles(
        species_infos, oxidation_states, oxidation_state_source
    )

    # ------------------------------------------------------------------
    # Initial per-site connectivity radii (max-known, no extrapolation)
    # ------------------------------------------------------------------
    chi_pauling_by_node: List[Optional[float]] = []
    chi_allen_by_node:   List[Optional[float]] = []

    # Partial node list — CN and Shannon radius are added later.
    nodes: List[Dict[str, Any]] = []
    initial_radii: List[float] = []
    non_shannon_nodes: List[Dict[str, Any]] = []

    for idx, site in enumerate(structure):
        sp_info = species_infos[idx]
        dominant_sym = _dominant_symbol(sp_info)
        oxi = float(oxidation_states[idx])

        radius, r_source = _site_connectivity_radius(sp_info, oxidation_state_source)
        chi_p = _site_pauling_electronegativity(sp_info)
        chi_a = _site_allen_electronegativity(sp_info)
        chi_pauling_by_node.append(chi_p)
        chi_allen_by_node.append(chi_a)
        initial_radii.append(radius)

        vac_frac = _vacancy_fraction(sp_info)
        nodes.append({
            "id": idx,
            "element": dominant_sym,
            "species": [
                {k: v for k, v in sp.items() if k != "has_explicit_oxi"}
                for sp in sp_info
            ],
            # Authoritative full-distribution species vector (Q1).  Same
            # entries as "species" plus a __vac__ entry when total occupancy
            # is below 1.  Downstream cost functions read this.
            "species_vec": _build_species_vec(sp_info),
            "vacancy_fraction": float(vac_frac),
            "is_disordered": len(sp_info) > 1 or vac_frac > 1e-9,
            "occupancy_variance_flag": len({sp["symbol"] for sp in sp_info}) > 1,
            "oxidation_state": oxi,
            "ion_role": ion_roles[idx],
            "frac_coords": [float(x) for x in structure[idx].frac_coords],
            "cart_coords": [float(x) for x in structure[idx].coords],
            "chi_pauling": chi_p,
            "chi_allen": chi_a,
        })
        if not r_source.startswith("shannon_crystal"):
            non_shannon_nodes.append({
                "node_id": idx,
                "element": dominant_sym,
                "oxidation_state": oxi,
                "radius_angstrom": radius,
                "radius_source": r_source,
            })

    # ------------------------------------------------------------------
    # Neighbour lists
    # ------------------------------------------------------------------
    center_indices, point_indices, offset_vectors, distances = structure.get_neighbor_list(
        max_search_radius
    )

    per_center_all: Dict[int, List[Tuple[int, Tuple[int, int, int], np.ndarray]]] = {
        i: [] for i in range(n_nodes)
    }
    per_center_filt: Dict[int, List[Tuple[int, Tuple[int, int, int], np.ndarray, float]]] = {
        i: [] for i in range(n_nodes)
    }
    # Periodic self-images (i == j, non-zero offset), kept aside as a FALLBACK:
    # only injected as edge candidates for atoms that would otherwise have no
    # neighbours at all (e.g. monatomic primitive cells like elemental Cs/Nb).
    per_center_self: Dict[int, List[Tuple[int, Tuple[int, int, int], np.ndarray, float]]] = {
        i: [] for i in range(n_nodes)
    }

    for ci, pi, ov, d in zip(center_indices, point_indices, offset_vectors, distances):
        i, j = int(ci), int(pi)
        offset: Tuple[int, int, int] = (int(ov[0]), int(ov[1]), int(ov[2]))
        frac_vec = (
            structure[j].frac_coords
            + np.array(offset, dtype=float)
            - structure[i].frac_coords
        )
        cart_vec = np.asarray(lattice.get_cartesian_coords(frac_vec), dtype=float)
        if i == j:
            # Periodic self-image. Not a normal edge candidate (the graph is built
            # between distinct atoms); retained only for the no-neighbour fallback.
            # Skip the true self (offset 0).
            if offset != (0, 0, 0):
                per_center_self[i].append((j, offset, cart_vec, float(d)))
            continue
        per_center_all[i].append((j, offset, cart_vec))

        # Role-based pre-filter (legacy mode only).  Default v4.1+ behaviour
        # is to skip this filter and let the Voronoi-weight threshold below
        # gate every candidate, so covalent same-role bonds (P-P in KPSe3,
        # B-B in borides) survive while ionic same-role pairs (Sr-Sr with
        # O in between) fall below threshold and get dropped naturally.
        if legacy_strict_role_filter and enforce_opposite_charge_edges:
            ri, rj = ion_roles[i], ion_roles[j]
            if not (
                (ri == "cation" and rj == "anion")
                or (ri == "anion" and rj == "cation")
            ):
                continue
        per_center_filt[i].append((j, offset, cart_vec, float(d)))

    # ------------------------------------------------------------------
    # No-neighbour fallback: an atom with no distinct-atom neighbours (e.g. a
    # monatomic primitive cell, or an isolated site) is reconnected to its
    # periodic self-images so its bonding/geometry isn't empty. The self-images
    # flow through the same Voronoi + edge-selection path; _canonical_edge dedupes
    # the +off/-off pair into one undirected self-edge, and the adjacency/ECoN
    # passes (which append both endpoints) then count it as the two coordination
    # bonds it represents. All self-images are injected (not deduped here) so the
    # Voronoi tessellation sees the full surrounding shell.
    for i in range(n_nodes):
        if not per_center_all[i] and per_center_self[i]:
            for j, offset, cart_vec, d in per_center_self[i]:
                per_center_all[i].append((j, offset, cart_vec))
                per_center_filt[i].append((j, offset, cart_vec, d))

    # ------------------------------------------------------------------
    # Self-consistent radical Voronoi: 2-pass scheme
    #
    # Pass 1 — max-known connectivity radii  → tentative per-atom CN
    # Pass 2 — CN-specific Shannon radii     → final Voronoi weights
    #
    # The update corrects inflated power-diagram spheres that arise when a
    # cation's max-known CN differs substantially from its actual environment
    # (e.g. Ag⁺ max-known CN=6, r=1.29 Å; actual env CN=6 → no change
    # needed; if tentative CN were somehow 12, we'd still cap at 1.29 Å
    # because there's no tabulated value higher — keeping the sphere correct).
    # ------------------------------------------------------------------

    def _run_voronoi_pass(radii: List[float]) -> Dict[int, Dict]:
        """Compute Voronoi weights for all centres using the given radii."""
        vw: Dict[int, Dict] = {}
        for i in range(n_nodes):
            all_nbrs = per_center_all[i]
            if not all_nbrs:
                vw[i] = {}
                continue
            cart_vecs = np.array([cv for _, _, cv in all_nbrs])
            nbr_radii = np.array([radii[j] for j, _, _ in all_nbrs])
            weights   = _compute_voronoi_weights(
                cart_vecs, radii[i], nbr_radii, voronoi_max_neighbors
            )
            wmap: Dict = {}
            for k, (j, offset, _) in enumerate(all_nbrs):
                if weights[k] > 1e-10:
                    key = (j, offset)
                    if wmap.get(key, 0.0) < weights[k]:
                        wmap[key] = float(weights[k])
            vw[i] = wmap
        return vw

    def _tentative_cn(i: int, vw: Dict[int, Dict]) -> int:
        """
        Count neighbours of atom i whose Voronoi weight (from i's perspective)
        exceeds the extended threshold.  Uses per_center_all (all atom types,
        not just opposite-charge) so that the coordination radius reflects the
        full geometric environment.
        """
        wmap = vw[i]
        if not wmap:
            return 1          # isolated — default to 1 to avoid CN=0 lookup
        cnt = sum(1 for w in wmap.values() if w >= extended_weight_threshold)
        return max(cnt, 1)

    # Pass 1
    voronoi_weights = _run_voronoi_pass(initial_radii)

    # Compute CN-specific radii for pass 2.
    radii_pass2: List[float] = []
    for idx in range(n_nodes):
        sp_info = species_infos[idx]
        cn1 = _tentative_cn(idx, voronoi_weights)
        r, _ = _site_shannon_radius_angstrom(sp_info, cn1, oxidation_state_source)
        radii_pass2.append(r)

    # Pass 2 — only re-run if any radius changed meaningfully.
    if max(abs(r2 - r1) for r2, r1 in zip(radii_pass2, initial_radii)) > 0.01:
        voronoi_weights = _run_voronoi_pass(radii_pass2)

    # Use radii_pass2 as the working radii for bond_length_over_sum_radii
    # (will be further updated per-node to the final CN below).
    working_radii = radii_pass2

    # ------------------------------------------------------------------
    # Per-centre d_min (distance ratio guard uses filtered neighbours)
    # ------------------------------------------------------------------
    d_min_filt: Dict[int, float] = {}
    for i in range(n_nodes):
        if per_center_filt[i]:
            d_min_filt[i] = min(entry[3] for entry in per_center_filt[i])
        else:
            d_min_filt[i] = float("inf")

    # ------------------------------------------------------------------
    # Per-centre closest same-role geometric distance (for opposite-role
    # cap below).  Read from per_center_all so that same-role pairs
    # excluded by the same-role guard still contribute their geometric
    # distance — the cap bounds opposite-role bond reach by the lattice
    # scale set by like-charge atoms, regardless of whether those
    # same-role pairs ended up as edges.
    #
    # Self-images count too: in a single-atom-per-element primitive cell
    # (zinc-blende ZnS, NaCl, etc.) per_center_all contains no entries
    # with the same atom-id (i==j is filtered above), so the closest
    # same-role atom is the periodic image of atom i itself.  Without
    # this, d_sr would be inf for those cells and the cap wouldn't fire,
    # giving asymmetric behaviour vs cells with multiple atoms-per-
    # element where the cap does fire.
    # ------------------------------------------------------------------
    self_image_min: Dict[int, float] = {i: float("inf") for i in range(n_nodes)}
    for ci, pi, _ov, d in zip(center_indices, point_indices, offset_vectors, distances):
        if int(ci) == int(pi):
            d_f = float(d)
            if d_f > 1e-9 and d_f < self_image_min[int(ci)]:
                self_image_min[int(ci)] = d_f

    d_sr_all: Dict[int, float] = {}
    for i in range(n_nodes):
        role_i = ion_roles[i]
        if role_i not in ("cation", "anion"):
            d_sr_all[i] = float("inf")
            continue
        closest = self_image_min[i]
        for j, _offset, cart_vec in per_center_all[i]:
            if ion_roles[j] != role_i:
                continue
            d = float(np.linalg.norm(cart_vec))
            if d < closest:
                closest = d
        d_sr_all[i] = closest

    # ------------------------------------------------------------------
    # Collect candidate edges
    # ------------------------------------------------------------------
    selected_edges: Dict[Tuple, Dict[str, Any]] = {}

    for i in range(n_nodes):
        max_d_i = max_bond_ratio * d_min_filt[i]
        for j, offset, _, d_ij in per_center_filt[i]:
            if d_ij > max_d_i:
                continue
            # Same-role distance guard (v4.1+).  Without legacy filter, the
            # candidate set includes cation-cation and anion-anion pairs.
            # The Voronoi-weight threshold below isn't strict enough to
            # reject ionic next-nearest same-role contacts (e.g. 12 O-O
            # at √2 × Ti-O distance in SrTiO3), but those have a distance
            # ratio of ~1.4× the shortest bond at the endpoint, while real
            # covalent same-role bonds (P-P in KPSe3 dimer, B-B in borides)
            # are the shortest contact (ratio ~1.0).
            if not legacy_strict_role_filter:
                ri, rj = ion_roles[i], ion_roles[j]
                if ri in ("cation", "anion") and rj in ("cation", "anion"):
                    if ri == rj:
                        ref = max(d_min_filt[i], d_min_filt[j])
                        if ref > 0 and d_ij > same_role_max_bond_ratio * ref:
                            # Distance gate failed.  Rescue if Voronoi face
                            # weight indicates a real first-shell contact —
                            # covers metallic / Zintl-like same-role bonds
                            # (e.g. BaNiSn3 Sn-Sn at 1.19× the closest bond,
                            # weight 0.114) while still rejecting ionic
                            # next-nearest contacts (e.g. SrTiO3 O-O at
                            # 1.42× with weight 0.046).
                            w_ij_probe = voronoi_weights[i].get((j, offset), 0.0)
                            w_ji_probe = voronoi_weights[j].get(
                                (i, (-offset[0], -offset[1], -offset[2])), 0.0,
                            )
                            if max(w_ij_probe, w_ji_probe) < same_role_strong_voronoi_threshold:
                                continue
                    else:
                        # Opposite-role cap: bound cation-anion bond reach
                        # by closest same-role geometric distance at either
                        # endpoint.  Uses max() (more permissive — same
                        # convention as the same-role guard above) so a
                        # tight same-role neighbour at one endpoint doesn't
                        # over-restrict the other endpoint's environment.
                        ref_sr = max(d_sr_all[i], d_sr_all[j])
                        if (ref_sr < float("inf")
                                and d_ij > opposite_role_max_bond_ratio * ref_sr):
                            continue
            w_ij = voronoi_weights[i].get((j, offset), 0.0)
            neg: Tuple[int, int, int] = (-offset[0], -offset[1], -offset[2])
            w_ji = voronoi_weights[j].get((i, neg), 0.0)

            if max(w_ij, w_ji) < extended_weight_threshold:
                continue

            src, tgt, img = _canonical_edge(i, j, offset)
            key = (src, tgt, img)
            w_src, w_tgt = (w_ij, w_ji) if src == i else (w_ji, w_ij)
            max_w = max(w_ij, w_ji)

            existing = selected_edges.get(key)
            if existing is None or max_w > existing["max_w"]:
                selected_edges[key] = {
                    "w_src": w_src, "w_tgt": w_tgt,
                    "max_w": max_w, "d": float(d_ij),
                }

    # ------------------------------------------------------------------
    # Isolated-node fallback (legacy mode only)
    # When the role filter is active, atoms that receive no cation/anion
    # edges (e.g. the A-site in anti-perovskites like Tb3AlC where Al's
    # neighbours are all cations) are reconnected via their highest-weight
    # Voronoi contacts, bypassing the role filter.  In v4.1+ default mode
    # the role filter is off, so any isolated atom would already have
    # picked up its high-weight neighbours through the normal path.
    # ------------------------------------------------------------------
    if legacy_strict_role_filter and enforce_opposite_charge_edges:
        node_edge_count: Dict[int, int] = defaultdict(int)
        for s, t, _ in selected_edges:
            node_edge_count[s] += 1
            node_edge_count[t] += 1

        for i in range(n_nodes):
            if node_edge_count[i] > 0:
                continue

            all_nbrs = per_center_all[i]
            if not all_nbrs:
                continue

            d_min_i = min(float(np.linalg.norm(cv)) for _, _, cv in all_nbrs)
            max_d_i = max_bond_ratio * d_min_i

            for j, offset, cart_vec in all_nbrs:
                d_ij = float(np.linalg.norm(cart_vec))
                if d_ij > max_d_i:
                    continue
                w_ij = voronoi_weights[i].get((j, offset), 0.0)
                neg: Tuple[int, int, int] = (-offset[0], -offset[1], -offset[2])
                w_ji = voronoi_weights[j].get((i, neg), 0.0)
                max_w = max(w_ij, w_ji)
                if max_w < extended_weight_threshold:
                    continue

                src, tgt, img = _canonical_edge(i, j, offset)
                key = (src, tgt, img)
                w_src, w_tgt = (w_ij, w_ji) if src == i else (w_ji, w_ij)

                existing = selected_edges.get(key)
                if existing is None or max_w > existing["max_w"]:
                    selected_edges[key] = {
                        "w_src": w_src, "w_tgt": w_tgt,
                        "max_w": max_w, "d": d_ij,
                    }

    # ------------------------------------------------------------------
    # Hard cap (applies to both regular and fallback edges)
    # ------------------------------------------------------------------
    node_incident: Dict[int, List[Tuple[float, Tuple]]] = defaultdict(list)
    for key, data in selected_edges.items():
        s, t, _ = key
        node_incident[s].append((data["max_w"], key))
        node_incident[t].append((data["max_w"], key))

    keys_to_remove: set = set()
    for edge_list in node_incident.values():
        if len(edge_list) > hard_cap:
            edge_list.sort(reverse=True)
            for _, key in edge_list[hard_cap:]:
                keys_to_remove.add(key)
    for key in keys_to_remove:
        selected_edges.pop(key, None)

    # ------------------------------------------------------------------
    # Build edge list and adjacency
    # (ECoN labels added in a second pass below)
    # ------------------------------------------------------------------
    edges: List[Dict[str, Any]] = []
    adjacency: Dict[int, List[Tuple[int, int, np.ndarray]]] = {
        i: [] for i in range(n_nodes)
    }

    for src, tgt, img in sorted(selected_edges.keys()):
        data = selected_edges[(src, tgt, img)]

        frac_vec = (
            structure[tgt].frac_coords
            + np.array(img, dtype=float)
            - structure[src].frac_coords
        )
        cart_vec  = np.asarray(lattice.get_cartesian_coords(frac_vec), dtype=float)
        cart_dist = float(np.linalg.norm(cart_vec))

        sum_radii = working_radii[src] + working_radii[tgt]
        blr = float(cart_dist / sum_radii) if sum_radii > 1e-8 else None

        chi_p_src = chi_pauling_by_node[src]
        chi_p_tgt = chi_pauling_by_node[tgt]
        dcp = (float(abs(chi_p_src - chi_p_tgt))
               if chi_p_src is not None and chi_p_tgt is not None else None)
        chi_a_src = chi_allen_by_node[src]
        chi_a_tgt = chi_allen_by_node[tgt]
        dca = (float(abs(chi_a_src - chi_a_tgt))
               if chi_a_src is not None and chi_a_tgt is not None else None)

        eid = len(edges)
        edges.append({
            "id": eid,
            "source": src,
            "target": tgt,
            "to_jimage": [int(x) for x in img],
            "periodic": any(x != 0 for x in img),
            # coordination_sphere will be overwritten after ECoN pass
            "coordination_sphere": "extended",
            "bond_length": cart_dist,
            "cart_vec": [float(x) for x in cart_vec],
            "raw_neighbor_distance": data.get("d", cart_dist),
            "bond_length_over_sum_radii": blr,
            "delta_chi_pauling": dcp,
            "delta_chi_allen": dca,
            "voronoi_weight_source": round(data["w_src"], 6),
            "voronoi_weight_target": round(data["w_tgt"], 6),
            # ECoN fields filled below
            "ecn_weight_source": 0.0,
            "ecn_weight_target": 0.0,
        })
        adjacency[src].append((eid, tgt,  cart_vec))
        adjacency[tgt].append((eid, src, -cart_vec))

    # Invariant: every atom must have at least one bonding edge (the self-image
    # fallback above guarantees this for monatomic/isolated cells). A remaining
    # isolated atom means a degenerate/broken structure — raise so the caller
    # (generate_CGv4_DB) logs it to failed.txt rather than emitting a graph with a
    # geometry-free node.
    isolated = [i for i in range(n_nodes) if not adjacency[i]]
    if isolated:
        raise ValueError(
            f"{cif_path}: {len(isolated)} atom(s) have no bonding edges "
            f"(node ids {isolated[:10]}{'...' if len(isolated) > 10 else ''}). "
            "Every atom must have at least one neighbour."
        )

    # ------------------------------------------------------------------
    # ECoN pass — compute per-node bond-length weights, store on edges
    # ------------------------------------------------------------------
    # Collect (bond_length, edge_id) per node.
    bl_by_node:  Dict[int, List[Tuple[float, int]]] = {i: [] for i in range(n_nodes)}
    for edge in edges:
        d = edge["bond_length"]
        bl_by_node[edge["source"]].append((d, edge["id"]))
        bl_by_node[edge["target"]].append((d, edge["id"]))

    ecn_values: List[float] = []
    # ecn_ws[node_id][edge_id] = weight from that node's perspective
    ecn_ws: Dict[int, Dict[int, float]] = {}

    for i in range(n_nodes):
        bonds = bl_by_node[i]
        if not bonds:
            ecn_values.append(0.0)
            ecn_ws[i] = {}
            continue
        lengths = np.array([d for d, _ in bonds])
        eids    = [eid for _, eid in bonds]
        w       = _compute_econ_weights(lengths)
        ecn_values.append(float(np.sum(w)))
        ecn_ws[i] = {eid: float(wk) for eid, wk in zip(eids, w)}

    for edge in edges:
        src, tgt, eid = edge["source"], edge["target"], edge["id"]
        ws = round(ecn_ws[src].get(eid, 0.0), 6)
        wt = round(ecn_ws[tgt].get(eid, 0.0), 6)
        edge["ecn_weight_source"] = ws
        edge["ecn_weight_target"] = wt
        edge["coordination_sphere"] = (
            "core" if max(ws, wt) >= ecn_core_threshold else "extended"
        )

    # ------------------------------------------------------------------
    # Polyhedral edges — second-neighbour connections through shared atoms.
    # Replaces triplets + polyhedral_connections from v3.
    #
    # For every pair (A, C) that share ≥1 bridging neighbour B, one
    # polyhedral edge is emitted aggregating all A-B-C paths:
    #   path_type        "cation-anion-cation" | "anion-cation-anion" | "other"
    #   shared_count     # of bridging B atoms  (1=corner, 2=edge, 3=face)
    #   angles_deg       A-B-C angle at each B, sorted ascending
    #   path_lengths     |A-B|+|B-C| for each B, sorted ascending
    #   mean/std_angle   aggregate over bridging atoms
    #   mean/std_path    aggregate over bridging atoms
    #   direct_distance  Cartesian |A→C| respecting to_jimage
    # ------------------------------------------------------------------
    poly_adj: Dict[int, List[Tuple[int, Tuple[int, int, int], np.ndarray, bool]]] = {
        i: [] for i in range(n_nodes)
    }
    for edge in edges:
        s   = int(edge["source"])
        t   = int(edge["target"])
        img: Tuple[int, int, int] = tuple(edge["to_jimage"])      # type: ignore
        neg: Tuple[int, int, int] = (-img[0], -img[1], -img[2])
        cv  = np.asarray(edge["cart_vec"], dtype=float)
        is_core = edge.get("coordination_sphere") == "core"
        poly_adj[s].append((t, img,  cv, is_core))
        poly_adj[t].append((s, neg, -cv, is_core))

    node_roles_list = [str(n.get("ion_role", "unknown")) for n in nodes]

    # cation_adj[cat] = [(anion_idx, img_from_cat, cart_vec_from_cat, is_core), ...]
    # Used below to get a cation's ligand set for torsion computation.
    cation_adj: Dict[int, List[Tuple[int, Tuple[int, int, int], np.ndarray, bool]]] = defaultdict(list)
    for _m in range(n_nodes):
        if node_roles_list[_m] != "anion":
            continue
        for (cat, img_cat, vec_mc, is_c) in poly_adj[_m]:
            if node_roles_list[cat] == "cation":
                neg_i: Tuple[int, int, int] = (-img_cat[0], -img_cat[1], -img_cat[2])
                cation_adj[cat].append((_m, neg_i, -vec_mc, is_c))

    def _canonical_poly(
        a: int, img_a: Tuple[int, int, int],
        b: int, img_b: Tuple[int, int, int],
    ) -> Tuple[int, int, Tuple[int, int, int]]:
        delta = (img_b[0]-img_a[0], img_b[1]-img_a[1], img_b[2]-img_a[2])
        neg   = (-delta[0], -delta[1], -delta[2])
        if a < b:
            return a, b, delta
        if a > b:
            return b, a, neg
        # Self-loop (a == b): delta and neg are different physical connections
        # (different neighbouring cells), so keep both — do NOT collapse them.
        # Use delta as-is; the caller will encounter the reverse (neg) separately
        # when iterating from the other side of the bond, giving a second entry.
        return a, a, min(delta, neg)

    def _corner_torsion(
        vec_mid_a: np.ndarray,
        ligands_a: List[np.ndarray],
        ligands_b: List[np.ndarray],
    ) -> Optional[float]:
        """
        Minimum angle (0–90°) between any equatorial ligand of A and any of B,
        projected onto the plane perpendicular to the M→A bridge axis.
        Accounts for n-fold symmetry: 0° = perfectly aligned, 45° = maximally
        rotated octahedra (4-fold), 90° = maximally rotated 2-fold units.
        """
        if not ligands_a or not ligands_b:
            return None
        u = vec_mid_a / float(np.linalg.norm(vec_mid_a))

        def equatorial_dirs(vecs: List[np.ndarray]) -> List[np.ndarray]:
            dirs = []
            for v in vecs:
                if float(np.linalg.norm(v)) < 1e-8:
                    continue
                perp = v - float(np.dot(v, u)) * u
                pn = float(np.linalg.norm(perp))
                if pn > 1e-8:
                    dirs.append(perp / pn)
            return dirs

        dirs_a = equatorial_dirs(ligands_a)
        dirs_b = equatorial_dirs(ligands_b)
        if not dirs_a or not dirs_b:
            return None
        min_ang = 180.0
        for da in dirs_a:
            for db in dirs_b:
                cos_t = float(np.clip(np.dot(da, db), -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cos_t)))
                if ang < min_ang:
                    min_ang = ang
        return min_ang

    # poly_paths[canonical_key] = [{angle_deg, path_length, path_type, is_core, _mid, ...}, ...]
    poly_paths: Dict[Tuple, List[Dict[str, Any]]] = defaultdict(list)

    for mid in range(n_nodes):
        nbrs = poly_adj[mid]
        k = len(nbrs)
        if k < 2:
            continue
        role_m = node_roles_list[mid]

        for ka in range(k):
            a, img_a, vec_ma, is_core_a = nbrs[ka]
            len_ma = float(np.linalg.norm(vec_ma))
            if len_ma < 1e-8:
                continue
            role_a = node_roles_list[a]

            for kb in range(ka + 1, k):
                b, img_b, vec_mb, is_core_b = nbrs[kb]
                len_mb = float(np.linalg.norm(vec_mb))
                if len_mb < 1e-8:
                    continue
                role_b = node_roles_list[b]

                cos_t = float(np.clip(
                    np.dot(vec_ma, vec_mb) / (len_ma * len_mb), -1.0, 1.0
                ))
                angle    = float(np.degrees(np.arccos(cos_t)))
                path_len = len_ma + len_mb

                if role_m == "anion" and role_a == "cation" and role_b == "cation":
                    path_type = "cation-anion-cation"
                elif role_m == "cation" and role_a == "anion" and role_b == "anion":
                    path_type = "anion-cation-anion"
                else:
                    path_type = "other"

                poly_paths[_canonical_poly(a, img_a, b, img_b)].append({
                    "angle_deg":   angle,
                    "path_length": path_len,
                    "path_type":   path_type,
                    "is_core":     is_core_a and is_core_b,
                    "_mid":        mid,
                    "_img_a":      img_a,
                    "_img_b":      img_b,
                    "_vec_mid_a":  vec_ma,
                    "_vec_mid_b":  vec_mb,
                })

    _MODE_LABELS: Dict[int, str] = {1: "corner", 2: "edge", 3: "face"}
    polyhedral_edges: List[Dict[str, Any]] = []
    for (na, nb, delta) in sorted(poly_paths.keys()):
        paths      = poly_paths[(na, nb, delta)]
        count_all  = len(paths)
        count_core = sum(1 for p in paths if p["is_core"])
        angles = sorted(p["angle_deg"]   for p in paths)
        plens  = sorted(p["path_length"] for p in paths)

        mean_ang = float(np.mean(angles))
        std_ang  = float(np.std(angles)) if count_all > 1 else 0.0
        mean_pl  = float(np.mean(plens))
        std_pl   = float(np.std(plens))  if count_all > 1 else 0.0

        frac_ac = (
            structure[nb].frac_coords
            + np.array(delta, dtype=float)
            - structure[na].frac_coords
        )
        direct_dist = float(np.linalg.norm(lattice.get_cartesian_coords(frac_ac)))

        pt_counts: Dict[str, int] = defaultdict(int)
        for p in paths:
            pt_counts[p["path_type"]] += 1
        path_type = max(pt_counts, key=lambda x: pt_counts[x])

        def _torsion_for(use_core: bool) -> Optional[float]:
            cands = [p for p in paths if p["is_core"]] if use_core else paths
            if len(cands) != 1 or cands[0]["path_type"] != "cation-anion-cation":
                return None
            p = cands[0]
            mid_idx = p["_mid"]
            img_a: Tuple[int, int, int] = p["_img_a"]
            img_b: Tuple[int, int, int] = p["_img_b"]
            excl_a = (mid_idx, (-img_a[0], -img_a[1], -img_a[2]))
            excl_b = (mid_idx, (-img_b[0], -img_b[1], -img_b[2]))
            if use_core:
                ligs_a = [cv for (an, im, cv, ic) in cation_adj[na] if ic and (an, im) != excl_a]
                ligs_b = [cv for (an, im, cv, ic) in cation_adj[nb] if ic and (an, im) != excl_b]
            else:
                ligs_a = [cv for (an, im, cv, _) in cation_adj[na] if (an, im) != excl_a]
                ligs_b = [cv for (an, im, cv, _) in cation_adj[nb] if (an, im) != excl_b]
            return _corner_torsion(p["_vec_mid_a"], ligs_a, ligs_b)

        torsion_core = _torsion_for(use_core=True)
        torsion_all  = _torsion_for(use_core=False)

        polyhedral_edges.append({
            "id":                len(polyhedral_edges),
            "node_a":            na,
            "node_b":            nb,
            "to_jimage":         list(delta),
            "path_type":         path_type,
            "shared_count_all":  count_all,
            "shared_count_core": count_core,
            "mode_all":          _MODE_LABELS.get(count_all,  f"multi_{count_all}"),
            "mode_core":         _MODE_LABELS.get(count_core) if count_core > 0 else None,
            "angles_deg":        [round(a, 4) for a in angles],
            "path_lengths":      [round(pl, 6) for pl in plens],
            "mean_angle_deg":    round(mean_ang, 4),
            "std_angle_deg":     round(std_ang,  4),
            "mean_path_length":  round(mean_pl,  6),
            "std_path_length":   round(std_pl,   6),
            "direct_distance":   round(direct_dist, 6),
            "torsion_core_deg":  round(torsion_core, 4) if torsion_core is not None else None,
            "torsion_all_deg":   round(torsion_all,  4) if torsion_all  is not None else None,
        })

    # ------------------------------------------------------------------
    # Finalise node metadata: CN, ECoN, Shannon radius, sharing hists
    # ------------------------------------------------------------------
    node_edge_counts    = [0] * n_nodes
    node_core_counts    = [0] * n_nodes
    node_extended_counts = [0] * n_nodes
    for edge in edges:
        for nid in (edge["source"], edge["target"]):
            node_edge_counts[nid] += 1
            if edge["coordination_sphere"] == "core":
                node_core_counts[nid] += 1
            else:
                node_extended_counts[nid] += 1

    sharing_hists_all: List[Dict[str, int]] = [
        {"corner": 0, "edge": 0, "face": 0, "other": 0}
        for _ in range(n_nodes)
    ]
    sharing_hists_core: List[Dict[str, int]] = [
        {"corner": 0, "edge": 0, "face": 0, "other": 0}
        for _ in range(n_nodes)
    ]
    for pedge in polyhedral_edges:
        na, nb = pedge["node_a"], pedge["node_b"]
        key_all = _MODE_LABELS.get(pedge["shared_count_all"], "other")
        # Always increment both endpoints, even when na == nb (self-image
        # polyhedral edge through a periodic image of the same atom).  This
        # makes the per-atom hist supercell-invariant: a self-image edge in
        # a unit cell becomes a cross-atom edge in a supercell, and both
        # forms now contribute the same total to the hist.  Without this,
        # SrTiO3 unit-cell Sr hist {corner:6,face:8,other:3} jumps to
        # {corner:10,face:8,other:4} in a 1×1×2 supercell — same crystal,
        # different normalised proportions, breaking PolyhedralCost.
        sharing_hists_all[na][key_all] += 1
        sharing_hists_all[nb][key_all] += 1
        if pedge["shared_count_core"] > 0:
            key_core = _MODE_LABELS.get(pedge["shared_count_core"], "other")
            sharing_hists_core[na][key_core] += 1
            sharing_hists_core[nb][key_core] += 1

    # ------------------------------------------------------------------
    # Nearest neighbours (all atom types, distance-ranked, MULTI-IMAGE)
    # ------------------------------------------------------------------
    # per_center_all[i] contains (j, offset, cart_vec) for every contact
    # within max_search_radius.  Sort by Cartesian distance and keep the
    # closest N_NEAR entries WITHOUT deduplicating by neighbour id, so
    # multiple periodic images of the same id are preserved.  This is
    # what the GED walk-admission needs: in small primitive cells (e.g.
    # SrTiO3 cubic, 5 atoms total) an O atom has only 4 unique neighbour
    # ids, but physically it is surrounded by many more O atoms via
    # periodic images at second-shell distances; the walk needs those
    # images to admit a legitimate cohort surplus without falsely
    # charging preclude_cost.
    #
    # The matching pair_cost path uses ``_build_nn_sets`` downstream
    # which keeps min-distance per id, so duplicate-id entries here do
    # not affect membership tests or the closest-distance used by the
    # distance-ratio gate.
    N_NEAR = 20
    nearest_neighbors: List[List[Dict[str, Any]]] = []
    for i in range(n_nodes):
        entries = per_center_all[i]
        if not entries:
            nearest_neighbors.append([])
            continue
        ranked = sorted(entries, key=lambda t: float(np.linalg.norm(t[2])))
        nn_list: List[Dict[str, Any]] = []
        for j, offset, cv in ranked:
            nn_list.append({
                "node_id":   j,
                "to_jimage": [int(x) for x in offset],
                "distance":  round(float(np.linalg.norm(cv)), 6),
            })
            if len(nn_list) >= N_NEAR:
                break
        nearest_neighbors.append(nn_list)

    # Per-node incident-edge gather for the crystal-field pass: bond vector
    # pointing AWAY from the node, ECoN weight from the node's own perspective,
    # ligand element + electronegativity from the neighbor node.
    # ANION GATE: only anion-role neighbors exert a ligand field. Metal-metal
    # neighbors carry no ionic crystal field, and the MPtrj-magmom calibration
    # showed the ungated model invents local moments for intermetallic sites
    # that itinerant electrons quench (ungated MAE was WORSE than predicting
    # zero; gated is the single largest calibration win). Sites with no anion
    # neighbors (intermetallics/alloys) emit the zero CF block by construction.
    cf_neighbors: List[List[Dict[str, Any]]] = [[] for _ in range(n_nodes)]
    # BVS gather: COUNTER-role pairs in both directions (a cation sums over its
    # anions AND an anion over its cations — unlike the CF gather, which is
    # anion-ligand-only). bond_valence's own electronegativity/same-element
    # gates make metal-metal pairs contribute nothing regardless.
    bvs_neighbors: List[List[Dict[str, Any]]] = [[] for _ in range(n_nodes)]
    for edge in edges:
        src, tgt = edge["source"], edge["target"]
        vec = np.asarray(edge["cart_vec"], dtype=float)
        if ion_roles[tgt] == "anion":
            cf_neighbors[src].append({
                "vec": vec, "weight": float(edge["ecn_weight_source"]),
                "ligand": nodes[tgt]["element"], "chi": nodes[tgt]["chi_pauling"]})
        if ion_roles[src] == "anion":
            cf_neighbors[tgt].append({
                "vec": -vec, "weight": float(edge["ecn_weight_target"]),
                "ligand": nodes[src]["element"], "chi": nodes[src]["chi_pauling"]})
        if ion_roles[src] != ion_roles[tgt]:
            d = float(np.linalg.norm(vec))
            # ligand_oxi: the BA override row must be selected by the CATION
            # end of the bond whichever side is summing (CF_SCHEMA-4 symmetry
            # fix), so anion centers need their cation ligand's valence.
            bvs_neighbors[src].append({"dist": d, "ligand": nodes[tgt]["element"],
                                       "ligand_oxi": nodes[tgt]["oxidation_state"]})
            bvs_neighbors[tgt].append({"dist": d, "ligand": nodes[src]["element"],
                                       "ligand_oxi": nodes[src]["oxidation_state"]})

    for idx, node in enumerate(nodes):
        cn = node_edge_counts[idx]
        node["coordination_number"] = cn
        node["cn_core"]     = node_core_counts[idx]
        node["cn_extended"] = node_extended_counts[idx]
        node["ecn_value"]   = round(ecn_values[idx], 4)
        node["sharing_mode_hist_all"]  = sharing_hists_all[idx]
        node["sharing_mode_hist_core"] = sharing_hists_core[idx]
        node["nearest_neighbors"] = nearest_neighbors[idx]

        # Use CN-specific Shannon radius (no extrapolation fallback).
        shannon_r, shannon_src = _site_shannon_radius_angstrom(
            species_infos[idx], cn, oxidation_state_source
        )
        node["shannon_radius_angstrom"] = shannon_r
        node["shannon_radius_source"]   = shannon_src

        # v4.3 baked electronic-structure features (see crystal_field_aom).
        # Species entries carry explicit oxi_state only for oxidation-decorated
        # inputs; the guessed per-site value (node["oxidation_state"]) is the
        # fallback for each species on the site.
        # Use the UNSTRIPPED species_infos (carries has_explicit_oxi) so a
        # decorated zero oxidation on a mixed-valence site is honored rather
        # than replaced by the site average (review 2026-07-28); node["species"]
        # strips that flag for the public schema.
        node["valence"] = site_valence_subshells(
            species_infos[idx], default_oxidation=node["oxidation_state"])
        node.update(site_cf_features(
            species_infos[idx], cf_neighbors[idx],
            default_oxidation=node["oxidation_state"]))
        # v4.4/CF_SCHEMA-3+: bond-valence block — geometric oxidation (bvs) and
        # its deviation from the formal assignment (strain / mis-assignment on
        # relaxed structures; the doping displacement on synth_doped ones).
        # center_role (CF_SCHEMA 4) sets the sign and zeroes bonds whose
        # electronegativity ordering contradicts the role (Ir-Te class).
        _bvs = site_bvs_mixed(species_infos[idx], bvs_neighbors[idx],
                              default_oxidation=node["oxidation_state"],
                              center_role=ion_roles[idx])
        node["bvs"] = round(float(_bvs), 6)
        node["bvs_mismatch"] = round(float(_bvs - node["oxidation_state"]), 6)

    # Spacegroup is metadata-only (nothing downstream of the graph needs it).
    # Skippable because spglib is the wrong tool for off-equilibrium structures
    # (e.g. MPtrj relaxation frames): it floods stderr with retry warnings
    # ("ssm_get_exact_positions failed") and can spin for a very long time inside
    # C code that Python cannot interrupt — wedging worker processes in bulk builds.
    if compute_spacegroup:
        try:
            sga = SpacegroupAnalyzer(structure)
            sg_symbol = sga.get_space_group_symbol()
            sg_number  = sga.get_space_group_number()
        except Exception:
            sg_symbol = ""
            sg_number  = ""
    else:
        sg_symbol = ""
        sg_number  = ""

    # ------------------------------------------------------------------
    # Bond-angle triplets (3-body). For each atom (center), the angle between
    # every pair of its incident bonding edges, stored as cos(theta). Reuses each
    # edge's cart_vec (source->target); the outward vector from the center is
    # +cart_vec at the source and -cart_vec at the target. Raw cosines are stored
    # (no basis baked in) so the consumer expands them in an RBF(cos) basis and
    # aggregates onto the two participating edges — angles encoded on the existing
    # bonding edges, no separate line graph. All pairs are emitted; a future cap
    # can limit pairs per center (e.g. nearest-k bonds).
    # ------------------------------------------------------------------
    # incident[atom] = [(edge_id, neighbor_atom, outward_vec), ...]
    incident: Dict[int, List[Tuple[int, int, np.ndarray]]] = {i: [] for i in range(n_nodes)}
    for e in edges:
        v = np.asarray(e["cart_vec"], dtype=float)
        incident[e["source"]].append((e["id"], e["target"], v))
        incident[e["target"]].append((e["id"], e["source"], -v))

    angle_triplets: List[Dict[str, Any]] = []
    for center, items in incident.items():
        for a in range(len(items)):
            eid_a, _ia, va = items[a]
            na = float(np.linalg.norm(va))
            if na < 1e-9:
                continue
            for b in range(a + 1, len(items)):
                eid_b, _ib, vb = items[b]
                nb = float(np.linalg.norm(vb))
                if nb < 1e-9:
                    continue
                cos_t = float(np.dot(va, vb) / (na * nb))
                cos_t = max(-1.0, min(1.0, cos_t))
                angle_triplets.append({
                    "center": int(center),
                    "edge_a": int(eid_a),
                    "edge_b": int(eid_b),
                    "cos_angle": round(cos_t, 6),
                })

    # ------------------------------------------------------------------
    # Dihedral (torsion) angles — 4-body, i-j-k-l around a central bond j-k. Stored
    # but not yet consumed by the model (kept here so the 4-body experiment costs
    # only a flag later, not a second rebuild). cos(dihedral) is the angle between
    # the (i,j,k) and (j,k,l) planes. To bound graph size (#dihedrals ~ deg(j)*deg(k)
    # per bond), only the `dihedral_neighbors_per_side` nearest side-bonds at each
    # end are used (0 = all). Reuses `incident` (atom -> [(edge_id, outward vec)]).
    # ------------------------------------------------------------------
    def _nearest(items, drop_eid, k):
        # Sibling side-bonds, excluding only the central bond itself. Degenerate
        # torsions (a side bond collinear with the central bond — i.e. returning to
        # the central partner's image) are caught geometrically below by the
        # cross-product-norm guard, which is image-aware. Filtering by node-id here
        # instead would wrongly drop every torsion in a monatomic cell (where all
        # neighbours are the same node at different periodic images) and also drop
        # genuine torsions between same-element atoms at distinct positions.
        # Nearest-first by bond length.
        sib = [(eid, nid, v) for eid, nid, v in items if eid != drop_eid]
        sib.sort(key=lambda ev: float(np.linalg.norm(ev[2])))
        return sib[:k] if k and k > 0 else sib

    dihedrals: List[Dict[str, Any]] = []
    for e_c in edges:
        j, k, ecid = e_c["source"], e_c["target"], e_c["id"]
        b2 = np.asarray(e_c["cart_vec"], dtype=float)   # j -> k
        if float(np.linalg.norm(b2)) < 1e-9:
            continue
        side_j = _nearest(incident[j], ecid, dihedral_neighbors_per_side)  # j -> i
        side_k = _nearest(incident[k], ecid, dihedral_neighbors_per_side)  # k -> l
        for eid_i, _inode, vi in side_j:
            b1 = -vi                                     # i -> j
            n1 = np.cross(b1, b2)
            nn1 = float(np.linalg.norm(n1))
            if nn1 < 1e-9:                               # i collinear with j-k -> skip
                continue
            for eid_l, _lnode, vl in side_k:
                if eid_l == eid_i:                       # same physical bond -> collapsed
                    continue
                n2 = np.cross(b2, vl)                    # b3 = k -> l = vl
                nn2 = float(np.linalg.norm(n2))
                if nn2 < 1e-9:
                    continue
                cos_d = float(np.dot(n1, n2) / (nn1 * nn2))
                cos_d = max(-1.0, min(1.0, cos_d))
                dihedrals.append({
                    "central_edge": int(ecid),
                    "edge_i": int(eid_i),
                    "edge_l": int(eid_l),
                    "cos_dihedral": round(cos_d, 6),
                })

    return {
        "metadata": {
            "graph_schema_version": GRAPH_SCHEMA_VERSION,
            "cif_path": str(cif_path),
            "formula": structure.composition.reduced_formula,
            "spacegroup_symbol": sg_symbol,
            "spacegroup_number": sg_number,
            "num_sites": n_nodes,
            "edge_method": "voronoi_v4_radical_econ" if _HAS_TESS else "voronoi_v4_scipy_econ",
            "extended_weight_threshold": float(extended_weight_threshold),
            "hard_cap": int(hard_cap),
            "max_search_radius": float(max_search_radius),
            "voronoi_max_neighbors": int(voronoi_max_neighbors),
            "max_bond_ratio": float(max_bond_ratio),
            "ecn_core_threshold": float(ecn_core_threshold),
            "periodic_multigraph": True,
            "oxidation_state_source": oxidation_state_source,
            "ion_role_source": ion_role_source,
            "enforce_cation_anion_only_edges": (
                legacy_strict_role_filter and enforce_opposite_charge_edges
            ),
            "legacy_strict_role_filter": bool(legacy_strict_role_filter),
            "same_role_max_bond_ratio": float(same_role_max_bond_ratio),
            "same_role_strong_voronoi_threshold": float(same_role_strong_voronoi_threshold),
            "opposite_role_max_bond_ratio": float(opposite_role_max_bond_ratio),
            "shannon_radius_type": "crystal_max_known_no_extrapolation",
            "lattice_matrix": [[float(x) for x in row] for row in lattice.matrix],
            "non_shannon_crystal_radius_nodes": non_shannon_nodes,
            "num_polyhedral_edges": len(polyhedral_edges),
            "num_angle_triplets": len(angle_triplets),
            "num_dihedrals": len(dihedrals),
        },
        "nodes": nodes,
        "edges": edges,
        "polyhedral_edges": polyhedral_edges,
        "angle_triplets": angle_triplets,
        "dihedrals": dihedrals,
    }


def build_crystal_graph_from_structure(structure: Structure, **kwargs) -> Dict[str, Any]:
    """Build a v4 crystal graph from an in-memory pymatgen ``Structure``.

    Identical to :func:`build_crystal_graph_from_cif` but skips the CIF round
    trip — for callers that already hold structures (e.g. streaming MPtrj
    trajectory frames out of the bulk JSON). All keyword tuning parameters are
    forwarded unchanged. The structure is used as-is (no symmetry/primitive
    standardization), matching the CIF loader's ``primitive=False,
    symmetrized=False`` parse, so off-equilibrium frames are handled correctly.
    """
    return build_crystal_graph_from_cif(structure, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a v4 crystal graph from a CIF file."
    )
    parser.add_argument("cif", help="Path to CIF file.")
    parser.add_argument("--extended-weight-threshold", type=float, default=0.005)
    parser.add_argument("--hard-cap", type=int, default=14)
    parser.add_argument("--max-search-radius", type=float, default=8.0)
    parser.add_argument("--max-bond-ratio", type=float, default=2.0)
    parser.add_argument("--ecn-core-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--full", action="store_true",
                        help="Print full JSON instead of summary.")
    args = parser.parse_args()

    graph = build_crystal_graph_from_cif(
        args.cif,
        extended_weight_threshold=args.extended_weight_threshold,
        hard_cap=args.hard_cap,
        max_search_radius=args.max_search_radius,
        max_bond_ratio=args.max_bond_ratio,
        ecn_core_threshold=args.ecn_core_threshold,
    )

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(graph))

    if args.full:
        print(json.dumps(graph, indent=2))
        return

    meta = graph["metadata"]
    print(f"formula     : {meta['formula']}")
    print(f"spacegroup  : {meta['spacegroup_number']} ({meta['spacegroup_symbol']})")
    print(f"sites       : {meta['num_sites']}")
    print(f"edges       : {len(graph['edges'])}")
    print(f"poly edges  : {meta['num_polyhedral_edges']}")
    print(f"method      : {meta['edge_method']}")
    print(f"oxi source  : {meta['oxidation_state_source']}")
    print()
    print(f"{'node':>4}  {'el':>3}  {'role':>7}  {'CN':>4}  {'core':>5}  "
          f"{'ECoN':>6}  {'r_shannon':>10}")
    print("-" * 55)
    for n in graph["nodes"]:
        print(f"{n['id']:>4}  {n['element']:>3}  {n['ion_role']:>7}  "
              f"{n['coordination_number']:>4}  {n['cn_core']:>5}  "
              f"{n['ecn_value']:>6.2f}  "
              f"{str(round(n['shannon_radius_angstrom'], 3)) if n['shannon_radius_angstrom'] else 'N/A':>10}")


if __name__ == "__main__":
    main()
