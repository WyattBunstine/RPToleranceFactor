# How `crystal_graph_v4.py` Encodes a Crystal as a Graph

This document walks through `crystal_graph_v4.py` from top to bottom: how a CIF
file (or an in-memory pymatgen `Structure`) becomes a JSON graph of nodes,
bonding edges, polyhedral (second-neighbour) edges, bond-angle triplets and
dihedrals. Each section quotes the code that does the work and explains why it
is written that way. Line references are of the form `crystal_graph_v4.py:N`.
The output field reference lives in `GRAPH_SCHEMA.md`. This document is about
the *mechanism*.

---

## 0. The big picture

The whole builder is one function, `build_crystal_graph_from_cif`
(`crystal_graph_v4.py:914`), plus a set of module-level helpers it calls. The
function runs as a linear pipeline. Every stage reads what the earlier stages
produced, and nothing loops back except the deliberate two-pass Voronoi.

```mermaid
flowchart TD
    A[CIF path or Structure] --> B[1. Site species & occupancies]
    B --> C[2. Oxidation states]
    C --> D[3. Ion roles: cation / anion / neutral]
    D --> E[4. Initial connectivity radii<br/>max-known Shannon, no extrapolation]
    E --> F[5. Periodic neighbour lists<br/>within 8 Å]
    F --> G[6a. Voronoi pass 1<br/>max-known radii]
    G --> H[6b. Tentative CN → CN-specific Shannon radii]
    H --> I[6c. Voronoi pass 2<br/>only if radii moved > 0.01 Å]
    I --> J[7. Edge selection gates<br/>distance ratio · same-role · opposite-role · Voronoi weight]
    J --> K[8. Hard cap: ≤ 14 edges per atom]
    K --> L[9. Edge records + adjacency<br/>isolated-atom check]
    L --> M[10. Hoppe ECoN weights<br/>core / extended label]
    M --> N[11. Polyhedral edges<br/>corner / edge / face sharing, torsion]
    M --> O[12. Node finalisation<br/>CN, ECoN, Shannon r, CF block, BVS]
    M --> P[13. Angle triplets & dihedrals]
    N --> Q[JSON graph dict]
    O --> Q
    P --> Q
```

The same pipeline as a plain-text schematic, showing what each stage leaves
behind for later stages:

```
 ┌──────────────┐   species_infos      ┌──────────────┐  oxidation_states   ┌───────────┐
 │  Structure   │ ───────────────────▶ │  oxi guess   │ ──────────────────▶ │ ion_roles │
 └──────────────┘                      └──────────────┘                     └─────┬─────┘
                                                                                  │
        initial_radii (max-known Shannon)                                         ▼
 ┌──────────────────────────────────────┐   per_center_all / _filt / _self  ┌───────────┐
 │ nodes[] (partial: element, oxi, χ…)  │ ◀──────────────────────────────── │ neighbour │
 └──────────────────────────────────────┘                                   │   list    │
                                                                            └─────┬─────┘
                                                                                  ▼
             ┌──────── pass 1 ────────┐    tentative CN    ┌──────── pass 2 ───────┐
             │ radical Voronoi weights│ ─────────────────▶ │ radical Voronoi weights│
             └────────────────────────┘   radii_pass2      └───────────┬────────────┘
                                                                       ▼
                        ┌───────────── gates ─────────────┐      selected_edges{}
                        │ d ≤ 2·d_min  │ same-role 1.15×  │ ──▶  hard cap 14 ──▶ edges[]
                        │ opp-role 1.2×│ w ≥ 0.005        │                         │
                        └─────────────────────────────────┘                         ▼
                                                                       ECoN → core/extended
                                                                                    │
                 ┌─────────────────────────┬──────────────────────────┬─────────────┤
                 ▼                         ▼                          ▼             ▼
         polyhedral_edges          node finalisation           angle_triplets   dihedrals
```

The graph is a **periodic multigraph**: an edge is identified by
`(source, target, to_jimage)`, so the same pair of atoms can be bonded several
times through different periodic images. The metadata states this explicitly
(`"periodic_multigraph": True` at `crystal_graph_v4.py:2026`).

### Shape notation

Most intermediates are Python lists or dicts, not NumPy tensors. "Ragged"
means each row has a different length. Each section ends with a **Shapes**
block written in these symbols:

$$
\begin{array}{|c|l|}
\hline
\textbf{Symbol} & \textbf{Meaning}\\
\hline
N & \text{number of sites, } \texttt{len(structure)}\\
S_i & \text{number of species on site } i \text{ (1 if the site is ordered)}\\
C & \text{total contacts returned by } \texttt{get\_neighbor\_list} \text{ within } 8\,\mathring{\mathrm A}\\
K_i & \text{contacts of } i \text{ in } \texttt{per\_center\_all[i]}\text{, with } \textstyle\sum_i K_i\le C\\
m_i & \min(K_i,\,80)\text{, the points fed to Voronoi}\\
E & \text{number of bonding edges after the hard cap}\\
\deg_i & \text{edges incident on } i\text{, with } \deg_i\le 14 \text{ and } \textstyle\sum_i \deg_i=2E\\
P & \text{number of polyhedral edges}\\
T & \text{number of angle triplets, } \textstyle\sum_i \binom{\deg_i}{2}\\
D & \text{number of dihedrals, } \le 9E\\
\hline
\end{array}
$$

Checked on cubic SrTiO₃ (5-atom cell): `N = 5`, `E = 18`,
`deg = (12, 6, 6, 6, 6)`, so `Σ deg = 36 = 2E`. `T = 66 + 4·15 = 126`
matches `num_angle_triplets`, and `D = 113 ≤ 9E = 162`. `P = 71`.

---

## 1. Loading the structure

The builder accepts either a path or a `Structure`. A path is parsed
*without* primitive reduction or symmetrisation. The graph is built on exactly
the cell the CIF describes:

> `crystal_graph_v4.py:684-689`
```python
def _load_unit_cell_structure_from_cif(cif_path: str) -> Structure:
    parser = CifParser(cif_path)
    structures = parser.parse_structures(primitive=False, symmetrized=False)
    if not structures:
        raise ValueError(f"No structures parsed from CIF: {cif_path}")
    return structures[0]
```

$$
M=\begin{pmatrix}\mathbf a\\ \mathbf b\\ \mathbf c\end{pmatrix}\in\mathbb R^{3\times 3},\qquad
\mathbf f_n\in[0,1)^3,\qquad
\mathbf r_n=\mathbf f_n M=f_{n,1}\mathbf a+f_{n,2}\mathbf b+f_{n,3}\mathbf c\in\mathbb R^3,\quad n=0,\dots,N-1
$$

$$
\text{crystal}=\{\,\mathbf r_n+\mathbf t M \;:\; n\in\{0,\dots,N-1\},\ \mathbf t\in\mathbb Z^3\,\}
$$

**Terms.**
- $\mathbf a,\mathbf b,\mathbf c\in\mathbb R^3$: the three lattice vectors, i.e. the edges of the unit cell in Å. They are stacked as the rows of $M$ (pymatgen's convention).
- $\mathbb R^{3\times3}$: the set of real 3×3 matrices. $\mathbb Z^3$: triples of integers.
- $N$: number of atoms (sites) in the cell. $n$: the index of one site.
- $\mathbf f_n=(f_{n,1},f_{n,2},f_{n,3})$: fractional coordinates of site $n$, i.e. how far along $\mathbf a,\mathbf b,\mathbf c$ the atom sits. The range $[0,1)$ means "inside one cell".
- $\mathbf r_n$: Cartesian position of site $n$ in Å.
- $\mathbf t=(t_1,t_2,t_3)\in\mathbb Z^3$: the **translation** (periodic image offset). Adding $\mathbf tM$ moves an atom by whole cells.

#### The Cartesian frame, and how $M$, $\mathbf f$ and $\mathbf t$ fit together

**Everything is in one Cartesian frame.** The lattice vectors are not a
second coordinate system that $M$ lives in. $\mathbf a,\mathbf b,\mathbf c$
are three ordinary arrows, written in a fixed $x,y,z$ frame measured in Å, and
$M$ just lists their components:

$$
M=\begin{pmatrix}\mathbf a\\ \mathbf b\\ \mathbf c\end{pmatrix}
=\begin{pmatrix} a_x & a_y & a_z\\ b_x & b_y & b_z\\ c_x & c_y & c_z\end{pmatrix}
$$

The orientation of that frame is a pymatgen choice. For example,
`Lattice.from_parameters` puts $\mathbf a$ along $x$ and $\mathbf b$ in the
$xy$-plane. Rotating the frame changes $M$ but not the crystal.

**Fractional coordinates are "how many of each arrow".** A point with
fractional coordinates $\mathbf f=(f_1,f_2,f_3)$ is reached by walking $f_1$
of $\mathbf a$, then $f_2$ of $\mathbf b$, then $f_3$ of $\mathbf c$. The
matrix $M$ converts that recipe into a Cartesian position. In other words,
$M$ is the change-of-basis matrix from lattice coordinates to Cartesian
coordinates.

**Where an atom sits vs. which cell it is in.** The two pieces of information
are kept apart:

- The site index $n$ (italic, $0\ldots N-1$) says *which atom of the unit
  cell* this is. Its position inside the home cell is $\mathbf f_n\in[0,1)^3$.
- The translation $\mathbf t\in\mathbb Z^3$ (bold) says *which copy of the
  cell* it is in. $(0,0,0)$ is the home cell, $(1,0,0)$ the next cell along
  $\mathbf a$, and $(-1,2,0)$ is one cell back along $\mathbf a$ and two
  forward along $\mathbf b$.

The two are combined by **addition**, either in fractional or in Cartesian
coordinates (the two forms are equal because $M$ is linear):

$$
\underbrace{(\mathbf f_n+\mathbf t)}_{1\times3}\ \underbrace{M}_{3\times3}
\;=\;\underbrace{\mathbf r_n}_{1\times3}+\underbrace{\mathbf tM}_{1\times3},
\qquad
\mathbf tM=t_1\mathbf a+t_2\mathbf b+t_3\mathbf c
$$

So $\mathbf tM$ is a Cartesian **displacement** of whole cells, and it is
*added* to the atom's position. $\mathbf t$ must be integer because only
whole-cell shifts map the crystal onto itself. Half a cell along
$\mathbf a$ lands where there is no copy of the atom. The code does exactly
this at `crystal_graph_v4.py:1142-1147` (`frac_coords + offset`, then
`get_cartesian_coords`). The same $\mathbf t$ is stored on every edge as
`to_jimage`.

**Why not multiply $\mathbf r_n$ instead?** Multiplying a position by an
integer scales it away from the origin, and that is not a symmetry of the
crystal. Translations are; dilations are not. The SrTiO₃ example below shows
the difference.

**Worked example: cubic SrTiO₃** ($a=3.905$ Å)

$$
M=\begin{pmatrix}3.905&0&0\\0&3.905&0\\0&0&3.905\end{pmatrix}\text{ Å},
\qquad
\begin{array}{|l|c|c|}
\hline
\textbf{Site} & \mathbf f_n & \mathbf r_n=\mathbf f_nM\ (\text{Å})\\
\hline
n=0\ \text{Sr} & (0,0,0) & (0,0,0)\\
n=1\ \text{Ti} & (0.5,0.5,0.5) & (1.9525,1.9525,1.9525)\\
n=2\ \text{O} & (0.5,0.5,0) & (1.9525,1.9525,0)\\
n=3\ \text{O} & (0.5,0,0.5) & (1.9525,0,1.9525)\\
n=4\ \text{O} & (0,0.5,0.5) & (0,1.9525,1.9525)\\
\hline
\end{array}
$$

- **Translation:** Ti in the next cell along $\mathbf a$ is
  $(\mathbf f_1+(1,0,0))M=(1.5,0.5,0.5)M=(5.8575,1.9525,1.9525)$ Å. It is the same
  kind of atom in the same kind of environment.
- **Scaling (wrong):** $2\,\mathbf r_1=(3.905,3.905,3.905)$ Å. That is not
  a Ti at all. It is the **Sr** at $\mathbf f_0+(1,1,1)$, the corner of the
  cell.
- **Why bonds need $\mathbf t$:** Ti has six O neighbours, but the cell
  holds only three O atoms. The bond from Ti *down* to O₂ uses
  $\mathbf t=(0,0,0)$: $(\mathbf f_2-\mathbf f_1)M=(0,0,-1.9525)$ Å. The bond
  *up* to the same O₂ atom in the cell above uses $\mathbf t=(0,0,1)$:
  $(\mathbf f_2+(0,0,1)-\mathbf f_1)M=(0,0,+1.9525)$ Å. These are two different
  edges between the same pair of nodes, distinguished only by $\mathbf t$.
  This is why the graph is a periodic multigraph (§0).

```
   b ↑   cell t=(0,1,0)   cell t=(1,1,0)
     ┌──────────────┬──────────────┐
     │      ●       │      ●       │   ● = the same atom n in each cell:
     ├──────────────┼──────────────┤       position (f_n + t) M = r_n + tM
     │      ●       │      ●       │
     └──────────────┴──────────────┘ → a
       cell t=(0,0,0)   cell t=(1,0,0)
          (home)
```

**Origin.** This is standard crystallography. A crystal is a Bravais
lattice (a set of integer combinations of $\mathbf a,\mathbf b,\mathbf c$)
with a set of atoms attached to it, a description that goes back to Bravais
(1850). The conventions are those of the *International Tables for
Crystallography*. Only the row-vector layout of $M$ is a pymatgen choice.

The two flags make sense once a few crystallography terms are clear.

### 1.1 Background: crystals, unit cells and CIF files

To describe a crystal, you need its **unit cell**. 
It is defined by three lattice vectors (the
`lattice_matrix` in the output) and the positions of the atoms inside it.
Positions are usually written as **fractional coordinates**: (0.5, 0.5, 0.5)
means "halfway along each lattice vector".

```
   one unit cell                 the crystal = unit cell repeated forever

   ┌───────┐                     ┌───────┬───────┬───────┐
   │ ●   ○ │                     │ ●   ○ │ ●   ○ │ ●   ○ │
   │   ◆   │   ── copy along ──▶ ├───────┼───────┼───────┤
   │ ○   ● │      a, b, c        │ ●   ○ │ ●   ○ │ ●   ○ │  ...
   └───────┘                     └───────┴───────┴───────┘
```

A **CIF** (Crystallographic Information File) is the standard text format for
storing a crystal structure. It records the lattice, the atom positions,
optional partial occupancies, and the crystal's **symmetry operations**. These
are rotations, mirrors and translations that map the crystal onto itself. To
save space, a CIF often lists only the few unique atoms, called the
*asymmetric unit*, and lets the symmetry operations generate the rest. The
pymatgen `CifParser` always applies those operations, so the resulting
`Structure` contains every atom in the cell.

### 1.2 What "primitive reduction" means

A given crystal can be described by unit cells of different sizes:

* The **conventional cell** is the cell crystallographers usually publish. It
  is picked so the crystal's symmetry is easy to see (for example, a cube for
  a cubic crystal), even if that means the box is bigger than necessary.
* The **primitive cell** is the *smallest* possible repeating box. It contains
  exactly one copy of each crystallographically distinct arrangement.

Rock salt (NaCl) is the classic example. Its cubic conventional cell holds
4 Na and 4 Cl (8 atoms). Its primitive cell is a skewed rhombohedral box with
only 1 Na and 1 Cl (2 atoms). Both describe exactly the same crystal.

```
  conventional cell (8 atoms)            primitive cell (2 atoms)

   ┌─────────────┐                         ╱‾‾‾‾‾‾‾╱
   │ Na  Cl  Na  │                        ╱ Na Cl ╱    same crystal,
   │ Cl  Na  Cl  │   primitive=True ──▶  ╱_______╱     4× fewer atoms,
   │ Na  Cl  Na  │                                     non-orthogonal axes
   └─────────────┘
```

**Primitive reduction** means converting whatever cell the file contains into
the primitive cell. `primitive=False` turns this off, so the graph has one
node for every atom in the *cell as written in the CIF*. This matters for the
graph because:

* The **number of nodes depends on the cell choice.** The same material can
  give a 5-node graph or a 40-node graph. The GED matcher has to treat these as
  equivalent, which is why the unit-test cache includes supercell variants such
  as `SrTiO3_mp-5229_sup112` (1×1×2), `_sup211` and `_sup222`.
* In a small cell, an atom's neighbours are often **periodic images of itself**
  (copies in the next cell over). The self-image edges of §6 and the
  supercell-invariant histograms of §12.4 exist to handle exactly this.
* Not reducing is the predictable choice. The graph matches what was in the
  file, and no algorithmic decision silently changes the atom count.

### 1.3 What "symmetrisation" means

With `symmetrized=True`, pymatgen returns a `SymmetrizedStructure`. This is a
`Structure` that also records which atoms are *symmetry-equivalent*, meaning
the crystal's symmetry operations map them onto each other. In cubic SrTiO₃,
for example, all three O atoms are equivalent and would be grouped together.

`symmetrized=False` returns a plain `Structure` with no such grouping. The
builder does not need it: every atom becomes its own node, and any equivalence
between nodes shows up naturally in their identical local environments (same
neighbours, same bond lengths, same angles). Skipping symmetrisation also keeps
the loader consistent with in-memory structures (§1.4), which have no
symmetry information at all.

### 1.4 In-memory structures and MPtrj trajectory frames

The dispatch at the top of the main function makes the in-memory path free:

> `crystal_graph_v4.py:1052-1055`
```python
    structure = (cif_path if isinstance(cif_path, Structure)
                 else _load_unit_cell_structure_from_cif(cif_path))
    lattice   = structure.lattice
    n_nodes   = len(structure)
```

`build_crystal_graph_from_structure` (`crystal_graph_v4.py:2051`) is only a
named wrapper around this. Its main users are **MPtrj trajectory frames**.

**What MPtrj is.** The [Materials Project](https://materialsproject.org) is a
public database of hundreds of thousands of inorganic compounds whose
properties were computed with **density functional theory (DFT)**. DFT (given atom positions)
calculates the energy, the force on each atom, the stress on the cell, and the magnetic moment on
each atom. To find a material's stable structure, Materials Project runs a
**structural relaxation**. Starting from an initial guess, the atoms and the
cell are moved step by step in the direction the forces push them, until the
forces are close to zero. That end point is the equilibrium structure.

```
  relaxation trajectory of one material

  frame 0          frame 1          frame 2     ...     frame N
  (initial guess)  (atoms nudged    (closer)            (equilibrium:
   large forces)    along forces)                         forces ≈ 0)
    ●  ○             ● ○              ●○                   ●○
     ◆   ○   ──▶      ◆  ○    ──▶      ◆ ○     ──▶          ◆○
    ○  ●            ○  ●             ○ ●                  ○●
  E, F, σ, m       E, F, σ, m       E, F, σ, m           E, F, σ, m
```

Each intermediate step is a **frame**, a complete snapshot of the structure
together with its DFT energy (E), forces (F), stress (σ) and magnetic moments
(m). **MPtrj** (Materials Project Trajectory, released with the CHGNet model
by Deng et al., 2023) collects about 1.5 million such frames from roughly
146,000 materials. It is widely used to train machine-learned interatomic
potentials, because it shows not only the equilibrium structures but also
many slightly distorted versions of them, each with a known energy and known
forces.

This project uses those per-atom labels for calibration. For example, the
crystal-field block was checked against MPtrj magnetic moments
(`crystal_graph_v4.py:1831-1836`), and the bond-valence scale factor was
fitted on MPtrj sites.

**Why frames need the in-memory path:**

* **They are not stored as CIFs.** MPtrj ships as a large JSON file of
  structures. Building each frame straight from its `Structure` avoids writing
  and re-parsing a temporary CIF for every one of more than a million
  snapshots.
* **They are off-equilibrium.** A mid-relaxation frame is a slightly distorted
  version of the ideal crystal, so its symmetry is approximate at best.
  Symmetry tools can misbehave on these structures. spglib floods stderr with
  warnings and can hang (`crystal_graph_v4.py:1905-1909`), which is why
  `compute_spacegroup=False` exists. The structure is used exactly as given,
  with no primitive reduction or symmetrisation, matching the CIF path's
  `primitive=False, symmetrized=False`. This keeps the small distortions,
  which are part of what the graph is supposed to encode.

**Shapes and operations**
```
_load_unit_cell_structure_from_cif : str → Structure          (parse; CIF symmetry ops expand the asymmetric unit to N sites)
lattice.matrix M : (3,3)   rows are the lattice vectors a, b, c
frac_coords F    : (N,3)   row n = (f₁, f₂, f₃) of site n
coords           : (N,3) = F (N,3) @ M (3,3)
                           i.e. r_n = f₁·a + f₂·b + f₃·c   (matrix product, contracts the 3-length lattice axis)
n_nodes = N                → length of every per-node list from here on
```
Cartesian coordinates are a linear combination of the lattice vectors, with
the fractional coordinates as coefficients. The inner dimension 3 (one weight
per lattice vector) is contracted, which leaves one 3-D point per site. The
same `frac @ M` map is reused in §6, §10 and §12 to turn fractional
*differences* into Cartesian bond vectors.

---

## 2. Site species, occupancies and vacancies

Every site becomes a list of `{symbol, occupancy, oxi_state, has_explicit_oxi}`
dicts. An ordered site gives a single entry with occupancy 1. A disordered site
gives one entry per species, and those entries are then validated:

> `crystal_graph_v4.py:160-171`
```python
    total = sum(sp["occupancy"] for sp in species_info)
    if total > 1.0 + OCCUPANCY_SUM_TOL:
        raise ValueError(
            ...
        )
    if 1.0 - OCCUPANCY_SUM_TOL < total <= 1.0 + OCCUPANCY_SUM_TOL and abs(total - 1.0) > 1e-12:
        scale = 1.0 / total
        for sp in species_info:
            sp["occupancy"] = sp["occupancy"] * scale
    return species_info
```

With site occupancies $o_1,\dots,o_{S_i}\in[0,1]$, $\sigma=\sum_s o_s$ and
$\tau=0.02$ (`OCCUPANCY_SUM_TOL`):

$$
o_s \;\mapsto\;
\begin{cases}
o_s, & \sigma\le 1-\tau \quad\text{(partial site, implicit vacancy)}\\[2pt]
o_s/\sigma, & 1-\tau<\sigma\le 1+\tau \quad\text{(renormalise)}\\[2pt]
\text{error}, & \sigma>1+\tau
\end{cases}
$$

**Terms.**
- $o_s$: **occupancy** of species $s$ on this site, the fraction of unit cells (averaged over the whole crystal) in which that site holds species $s$. For example, $o_{\text{Sr}}=0.9,\ o_{\text{La}}=0.1$ for a 10 % La-doped Sr site.
- $S_i$: number of distinct species listed for site $i$.
- $\sigma$: total occupancy of the site.
- $\tau$: tolerance for refinement noise, 0.02.
- $\mapsto$: "is replaced by".

**Origin.** Site occupancy factors are a standard output of crystal-structure
refinement and appear in every CIF. The three-way rule and the value $\tau=0.02$
are **this project's convention**: they absorb rounding in published
occupancies and reject impossible totals.

The occupancy total falls into one of three bands:

$$
\begin{array}{|c|l|l|}
\hline
\textbf{Total occupancy } \sum_s o_s & \textbf{Action} & \textbf{Meaning}\\
\hline
[\,0,\ 0.98\,] & \text{keep as-is} & \text{partial site (implicit vacancy)}\\
(\,0.98,\ 1.02\,] & \text{renormalise to exactly } 1 & \text{refinement rounding noise}\\
(\,1.02,\ \infty\,) & \text{raise } \texttt{ValueError} & \text{unphysical}\\
\hline
\end{array}
$$

The leftover fraction becomes an explicit `__vac__` pseudo-species in
`species_vec`. That vector, not `species`, is the authoritative distribution
for downstream cost functions:

> `crystal_graph_v4.py:221-226`
```python
    vec = [{"symbol": sp["symbol"], "occupancy": float(sp["occupancy"])}
           for sp in species_info]
    vac = _vacancy_fraction(species_info)
    if vac > 1e-9:
        vec.append({"symbol": VACANCY_SYMBOL, "occupancy": float(vac)})
    return vec
```

$$
o_{\text{vac}}=\max\!\Big(0,\;1-\sum_{s}o_s\Big)\in[0,1],\qquad
\texttt{species\_vec}=
\begin{cases}
(o_1,\dots,o_{S_i},\,o_{\text{vac}}), & o_{\text{vac}}>10^{-9}\\
(o_1,\dots,o_{S_i}), & \text{otherwise}
\end{cases}
\qquad\text{so } \textstyle\sum = 1
$$

**Terms.**
- $o_{\text{vac}}$: **vacancy fraction**, the probability that the site is empty.
- $\max(0,\cdot)$: clamps tiny negative values from rounding to 0.
- `species_vec`: the site's full probability distribution over {species…, vacancy}, whose entries sum to 1.
- $10^{-9}$: threshold below which the vacancy entry is left out.

**Origin.** Treating a vacancy as an extra "species" is a common modelling
device in the study of disordered solids. Its exact form here (the `__vac__`
entry and the threshold) is **this project's convention**.

A node's single `element` label is its *dominant* species. When occupancies tie,
the alphabetically first symbol wins. This keeps cached graphs byte-stable
across runs:

> `crystal_graph_v4.py:209-212`
```python
    max_occ = max(sp["occupancy"] for sp in species_info)
    tied = [sp["symbol"] for sp in species_info
            if abs(sp["occupancy"] - max_occ) <= OCCUPANCY_TIE_TOL]
    return min(tied)
```

$$
\texttt{element}_i=\min_{\text{lex}}\Big\{\,\text{sym}_s \;:\; \big|o_s-\max_{t}o_t\big|\le 10^{-6}\Big\}
$$

**Terms.**
- $\text{sym}_s$: the chemical symbol of species $s$ (e.g. "Sr").
- $\max_t o_t$: the largest occupancy on the site.
- $\min_{\text{lex}}$: the alphabetically first symbol (lexicographic minimum).
- $10^{-6}$: within this distance, two occupancies count as tied.

**Origin.** **Project convention.** The rule is deterministic so that cached
graphs are reproducible.

Every scalar per-site property (electronegativity, radius, oxidation state) of
a mixed site is an occupancy-weighted average through `_weighted_avg`
(`crystal_graph_v4.py:229-240`). That function skips species whose value is
`None` instead of treating it as zero:

$$
\bar v_i=\frac{\sum_{s\in V_i} o_s\,v_s}{\sum_{s\in V_i} o_s},\qquad
V_i=\{s : v_s \text{ defined}\},\qquad
\bar v_i=\texttt{None}\ \text{if}\ \textstyle\sum_{s\in V_i}o_s<10^{-8}
$$

**Terms.**
- $v_s$: any per-species property (electronegativity, radius, oxidation state).
- $V_i$: the species on site $i$ for which that property is known.
- $\bar v_i$: the site-level value.
- `None`: "undefined", returned when no species has a known value.

**Origin.** This is the ordinary weighted arithmetic mean. Using it to give a
mixed site a single averaged identity is the idea behind the **virtual crystal
approximation** (Nordheim, 1931), a long-established way to handle alloys and
solid solutions.

**Shapes and operations**
```
_get_site_species_info      : site → occ (S_i,) + symbols/oxi (S_i,)       (unpack site.species)
species_infos               : [N][S_i]  ragged list over sites
_normalize_site_occupancies : occ (S_i,) → occ · (1/Σocc) (S_i,)           (sum-reduce to a scalar, then scalar-broadcast multiply)
_vacancy_fraction           : occ (S_i,) → 1 − Σocc  scalar                (sum-reduce)
_build_species_vec          : (S_i,) → concat[(S_i,), (1,)] = (S_i + 1,)   (append vac only if > 1e-9)
_dominant_symbol            : (S_i,) → argmax(occ), ties broken by min(symbol) → str
_weighted_avg               : occ (S_i,), v (S_i,) → (occ · v) / Σocc  scalar   (dot product = contraction over species)
                              applied to all N sites                         → (N,)
```
The weighted average is an inner product over the species axis, normalised by
the total occupancy. That collapses each ragged `(S_i,)` row to a scalar, so
every per-site property in §3–§5 is a dense `(N,)` vector.

---

## 3. Oxidation states: a fallback chain

**Purpose.** This section gives every site one number, its oxidation state
$q_i$ (for example +2 for Sr, +4 for Ti and −2 for O in SrTiO₃). The geometry
from §1 says where atoms are, but not how they behave. Later steps need the
charge:

$$
\begin{array}{l|l}
\textbf{Later step} & \textbf{What it uses } q \textbf{ for}\\\hline
\S4\ \text{ion roles} & \text{sign of } q:\ +\Rightarrow\text{cation},\ -\Rightarrow\text{anion},\ 0\Rightarrow\text{neutral}\\
\S5\ \text{Shannon radii} & \text{the table is keyed by (element, charge, coordination number)}\\
\S8\ \text{edge gates} & \text{roles separate opposite-role bonds from same-role contacts}\\
\S13\ \text{crystal field, valence} & d\text{-electron count } n_d=\text{group}-q\\
\S13\ \text{bond valence} & \text{chooses the parameter row (e.g. Cu}^{+}\text{ vs Cu}^{2+})
\end{array}
$$

`_guess_site_oxidation_states` (`crystal_graph_v4.py:562`) tries sources in
order of trust. The string it returns is recorded as
`metadata.oxidation_state_source`.

```
  all species carry explicit oxi?  ──yes──▶  "site_explicit"
              │ no
              ▼
  composition.oxi_state_guesses(max_sites=-1)   (30 s wall-clock cap)
              │ found ──▶ "composition_guess"
              │ none / timeout / fractional composition
              ▼
  composition.oxi_state_guesses(all_oxi_states=True)  (30 s cap)
              │ found ──▶ "composition_guess_all_oxi"
              │ none / timeout / fractional composition
              ▼
  all zeros ──▶ "unavailable_default_0"
```

### 3.1 Explicit and missing oxidation states

pymatgen has two kinds of object that can sit on a site:

- **`Element`**, such as `Element("Ti")`. This is a bare chemical element. It has
  **no** `oxi_state` attribute at all.
- **`Species`**, such as `Species("Ti", 4)`, printed `Ti4+`. This is an element
  together with a charge. Its `.oxi_state` is `4`.

A site has an *explicit* oxidation state when it holds a `Species`. A CIF
produces `Species` only when it states the charge: either a type symbol such as
`Ti4+` or an `_atom_type_oxidation_number` loop. Most CIFs write plain `Ti`,
so they produce `Element`. MPtrj frames are always bare elements, because DFT
works with electrons and nuclei and never assigns formal charges. So in
practice most inputs have no explicit oxidation states.

The loader (§2) records which case each species is in, using `getattr` with a
default so that a missing attribute becomes `None` instead of an error:

> `crystal_graph_v4.py:174-181`
```python
        specie = site.specie
        oxi = getattr(specie, "oxi_state", None)
        return [{
            "symbol": specie.symbol,
            "occupancy": 1.0,
            "oxi_state": float(oxi) if oxi is not None else 0.0,
            "has_explicit_oxi": oxi is not None,
        }]
```

For a bare `Element`, `oxi_state` is set to a **placeholder 0.0** and
`has_explicit_oxi` to `False`. The 0.0 does not mean "neutral". It means
"unknown, not yet filled in". The flag is what tells the two apart.

The first rung of the chain is an all-or-nothing test over every species on
every site:

> `crystal_graph_v4.py:565-575`
```python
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
```

If even one species lacks a charge, the whole structure goes to guessing. The
guess then overwrites `oxi_state` for **every** species, including any that
were explicit (§3.5).

### 3.2 Calling the guesser with a timeout

> `crystal_graph_v4.py:577-594`
```python
    try:
        guesses, ok = _run_with_timeout(
            lambda: structure.composition.oxi_state_guesses(max_sites=-1), timeout=30)
        if not ok:
            guesses = []
    except ValueError:
        guesses = []
    oxi_source = "composition_guess"
    if not guesses:
        guesses, oxi_source = _oxi_guess_all_with_timeout(structure, timeout=30)
```

(The comment lines between them are omitted here.) Reading it piece by piece:

- `structure.composition` is a pymatgen `Composition`: the element counts of the
  whole cell, such as `Sr1 Ti1 O3`. Site positions are not part of it.
- `lambda: ...` wraps the call in a zero-argument function **without running
  it**. `_run_with_timeout` decides when to call it, so it can start a timer
  first.
- `guesses, ok = ...` unpacks the 2-tuple that `_run_with_timeout` returns.

**What `_run_with_timeout` returns.** On POSIX systems (macOS and Linux) it uses
an alarm signal:

> `crystal_graph_v4.py:485-493`
```python
        old_handler = signal.signal(signal.SIGALRM, _handle_alarm)
        signal.alarm(timeout)
        try:
            return func(), True
        except _Timeout:
            return None, False
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
```

`signal.alarm(30)` asks the operating system to interrupt the process in 30 s.
The handler raises `_Timeout`, which breaks out of pymatgen's search wherever
it is. The `finally` block cancels the alarm and restores the previous handler
on every exit path.

$$
\begin{array}{l|l|l|l}
\textbf{Case} & \textbf{Return value} & \texttt{guesses} & \texttt{ok}\\\hline
\text{finished, solutions found} & (\text{tuple of dicts},\ \texttt{True}) & (\{\text{Sr}{:}2.0,\ \text{Ti}{:}4.0,\ \text{O}{:}{-2.0}\},) & \texttt{True}\\
\text{finished, no charge balance} & ((),\ \texttt{True}) & ()\ \text{(empty tuple)} & \texttt{True}\\
\text{timed out after 30 s} & (\texttt{None},\ \texttt{False}) & \texttt{None}\to[\,]\ \text{by line 585} & \texttt{False}\\
\text{fractional composition} & \text{raises ValueError} & [\,]\ \text{by line 591} & \text{never assigned}
\end{array}
$$

(I ran each case in the `sage` env. The no-charge-balance row used `NaCl2`, and
the timeout row used a 3 s sleep with a 1 s limit.)

- **`ok`** is a Python `bool`. It answers "did the function finish in time?",
  **not** "were any oxidation states found?". A search that finishes with no
  solution still gives `ok = True`.
- **`guesses`** is pymatgen's return value: a **tuple of dicts**, ranked from
  most to least likely. Each dict maps an element symbol (`str`) to that
  element's **average** oxidation state (`float`) over all its atoms in the
  cell. It can be empty.

Exceptions other than the timeout pass straight through `_run_with_timeout`.
The `except ValueError` in the caller catches pymatgen's refusal of
non-integer compositions (§3.4).

All three failure cases (timeout, no solution, `ValueError`) leave `guesses`
empty, either `()` or `[]`. Both are falsy, so `if not guesses:` sends every
failure to the next rung. `_oxi_guess_all_with_timeout` repeats the same
pattern inline with `all_oxi_states=True` and returns `(guesses, source)`
instead of `(guesses, ok)`. Its source is `"unavailable_default_0"` on any
failure.

### 3.3 How pymatgen guesses: charge balance ranked by ICSD counts

The idea is to find charges that sum to zero over the formula and pick the
combination seen most often in real crystals. Inside
`Composition._get_oxi_state_guesses` there are four steps.

**Step 1: candidate states per element.** By default, each element gets its
`icsd_oxidation_states`, falling back to `common_oxidation_states`. With
`all_oxi_states=True`, it gets every known state, including rare ones.

$$
\begin{array}{l|l|l}
\textbf{Element} & \textbf{default (ICSD) candidates} & \textbf{all\_oxi\_states=True}\\\hline
\text{Sr} & \{2\} & \{2\}\\
\text{Ti} & \{2,3,4\} & \{-1,2,3,4\}\\
\text{O} & \{-2\} & \{-2,-1,1,2\}\\
\text{Fe} & \{2,3\} & \{-2,-1,1,2,3,4,5,6\}
\end{array}
$$

**Step 2: per-element sums.** For an element with $n$ atoms in the
composition, every multiset of $n$ states is enumerated
(`combinations_with_replacement`), and its sum is recorded. Different atoms of
the same element may take different states, which allows mixed valence. Each
multiset gets a score: the sum of the ICSD occurrence counts of its states.
For each possible sum, only the best-scoring multiset is kept.

**Step 3: charge balance.** Every combination of one sum per element is tried
(a Cartesian product). Only combinations whose total equals the target charge
(0) are kept. Each kept solution is reported as the average state per element,
the element's sum divided by its count.

**Step 4: ranking.** Solutions are sorted by total score, highest first.

$$
\text{solutions}=\Big\{\,(\Sigma_{e})_{e}\ :\ \sum_{e}\Sigma_e=0\Big\},\qquad
\Sigma_e=\sum_{k=1}^{n_e} s_{e,k},\quad s_{e,k}\in\mathcal O_e,
$$

$$
\bar g(e)=\frac{\Sigma_e}{n_e}\in\mathbb Q,\qquad
\text{score}=\sum_e\sum_{k=1}^{n_e}\text{count}_{\text{ICSD}}\big(e^{\,s_{e,k}}\big)
$$

**Terms.**
- $e$: an element in the composition. $n_e$: its number of atoms.
- $\mathcal O_e$: the candidate oxidation states of $e$ from step 1.
- $s_{e,k}$: the state assigned to the $k$-th atom of $e$.
- $\Sigma_e$: the total charge carried by element $e$.
- $\bar g(e)$: the average oxidation state of $e$, which is what the dict reports. It can be fractional.
- $\text{count}_{\text{ICSD}}(e^{s})$: how many times species $e^{s}$ (such as Ti⁴⁺) occurs in the ICSD-derived table pymatgen ships (`icsd_bv.yaml`, key `occurrence`). It is a raw count, not a probability.

**Worked example: SrTiO₃.** The candidates are Sr {2}, Ti {2, 3, 4}, O {−2}.
O₃ can only sum to −6 and Sr to +2, so the balance forces Ti = +4. That gives
one solution, `({'Sr': 2.0, 'Ti': 4.0, 'O': -2.0},)`.

**Worked example: Fe₃O₄** (magnetite, which really contains Fe²⁺ and Fe³⁺).
O₄ sums to −8. The Fe₃ multisets from {2, 3} sum to 6, 7, 8 or 9, and only 8
balances. That sum is reached by (2, 3, 3), so the reported average is
8/3 = 2.667:

```
({'Fe': 2.6666666666666665, 'O': -2.0},)                     ← what oxi_state_guesses returns
({'Fe': (2, 3, 3), 'O': (-2, -2, -2, -2)},)                  ← per-atom split, internal only
```

The per-atom split exists inside pymatgen, but `oxi_state_guesses` returns only
the averages. The builder therefore gives every Fe site +2.667.

**Origin.** The charge-neutrality condition is classical inorganic chemistry.
The ranking by ICSD occurrence counts is pymatgen's own heuristic, not a
published physical law.

### 3.4 What `max_sites=-1` means

`max_sites` controls how the composition is **shrunk before the search**, to
keep it fast. `-1` means "reduce the formula fully". The search then runs on
the smallest integer formula instead of the cell's atom counts:

```
structure.composition       Sr8 Ti8 O24      (a 2×2×2 supercell, 40 atoms)
reduced_composition         Sr1 Ti1 O3       (what the search actually sees)
```

This matters because step 2 enumerates multisets of size $n_e$. Their number
grows quickly with $n_e$, and with many candidate states it explodes. Measured
in the `sage` env with `all_oxi_states=True`:

$$
\begin{array}{l|r|r}
\textbf{Composition} & \texttt{max\_sites=-1} & \texttt{max\_sites=None (full cell)}\\\hline
\text{Sr}_8\text{Ti}_8\text{O}_{24} & 0.0005\ \text{s} & 0.007\ \text{s}\\
\text{Fe}_{24}\text{O}_{32} & 0.0003\ \text{s} & 1.13\ \text{s}
\end{array}
$$

Reducing the formula doesn't change the averages, because $\Sigma_e/n_e$ is the
same for $\text{Fe}_3\text{O}_4$ and $\text{Fe}_{24}\text{O}_{32}$.

Two consequences:

- **The second rung does not pass `max_sites`.** It searches the full cell with
  every known state, which is the slowest combination. This is why it has its
  own 30 s cap.
- **Fractional formulas cannot be reduced to integers.** A doped site such as
  Sr₀.₉La₀.₁ makes the composition non-integer. pymatgen then raises
  `ValueError: Charge balance analysis requires integer values in Composition!`
  in **both** rungs, and the builder falls through to zeros:

```
SrTiO3          [2.0, 4.0, -2.0, -2.0, -2.0]   composition_guess
Sr0.9La0.1TiO3  [0.0, 0.0,  0.0,  0.0,  0.0]   unavailable_default_0
```

  §4 then uses its common-anion fallback for roles. However, the radii and
  d-electron counts lose their charge input.

One more special case: a single-element composition (such as pure Cu) skips the
search and returns `({'Cu': 0.0},)`. The source is `composition_guess`, and
every role is neutral.

### 3.5 Applying the guess

A successful guess is applied per *element*, so every site of the same element
gets the same oxidation state:

> `crystal_graph_v4.py:596-604`
```python
    if guesses:
        element_oxi = {str(el): float(val) for el, val in guesses[0].items()}
        guessed = []
        for sp_info in species_infos:
            for sp in sp_info:
                sp["oxi_state"] = element_oxi.get(sp["symbol"], 0.0)
            avg = _weighted_avg(sp_info, lambda sp: sp["oxi_state"])
            guessed.append(avg if avg is not None else 0.0)
        return guessed, oxi_source
```

- `guesses[0]` takes the top-ranked dict.
- `sp["oxi_state"] = ...` **mutates** `species_infos` in place, so the
  per-species charges reach §4, §5 and §13 through that shared structure, not
  only through the returned list.
- `has_explicit_oxi` is left as it was.

With $g:\{\text{elements}\}\to\mathbb R$ the top-ranked guess (`guesses[0]`),
which satisfies $\sum_{n} g(\text{el}_n)=0$ over the composition:

$$
q_{i,s}=g(\text{sym}_{i,s}),\qquad
q_i=\frac{\sum_s o_{i,s}\,q_{i,s}}{\sum_s o_{i,s}}\in\mathbb R,\qquad
\mathbf q=(q_0,\dots,q_{N-1})\in\mathbb R^N
$$

**Terms.**
- **Oxidation state**: the formal charge an atom would carry if every bond were fully ionic. In SrTiO₃ these are Sr = +2, Ti = +4 and O = −2.
- $g(\text{el})$: the oxidation state assigned to element "el" (the average $\bar g$ of §3.3).
- **Charge-balanced**: the formal charges of all atoms sum to zero, $\sum_n g(\text{el}_n)=0$.
- $q_{i,s}$: oxidation state of species $s$ on site $i$.
- $q_i$: occupancy-weighted oxidation state of site $i$.
- $\mathbf q$: the vector of all site charges.

**Origin.** Formal oxidation states and the requirement of charge neutrality
are textbook inorganic chemistry. The candidate ranking is pymatgen's
ICSD-count heuristic (§3.3).

**Shapes and operations**
```
_run_with_timeout(f)          → (result, ok) : (tuple[dict] | None, bool)          2-tuple, unpacked
oxi_state_guesses(...)        → tuple of candidate dicts; take guesses[0] : {element → oxi}   (n_el entries)
element_oxi[sp.symbol]        : gather from the (n_el,) table, once per species   → [N][S_i]
_weighted_avg(occ, oxi)       : (S_i,)·(S_i,) / Σocc → scalar per site            → oxidation_states (N,)
```
This is a lookup followed by a reduction. The per-element table (length =
number of distinct elements) is indexed by each species' symbol, which fills
the ragged `[N][S_i]` structure. The §2 weighted inner product then reduces
that to `(N,)`. Every site of the same element receives the same value.

---

## 4. Ion roles

### 4.1 What a role is, and why the graph needs one

An **ion role** is a label attached to every site. It is one of three Python
strings:

$$
\begin{array}{l|l|l}
\textbf{Role} & \textbf{Meaning} & \textbf{Typical atoms}\\\hline
\texttt{"cation"} & \text{positively charged ion: gave electrons away} & \text{metals: Sr}^{2+},\ \text{Ti}^{4+},\ \text{Cu}^{2+}\\
\texttt{"anion"} & \text{negatively charged ion: took electrons} & \text{O}^{2-},\ \text{F}^{-},\ \text{S}^{2-},\ \text{Cl}^{-}\\
\texttt{"neutral"} & \text{no formal charge} & \text{metals, covalent frameworks}
\end{array}
$$

It is a coarse summary of §3's oxidation state: the sign of $q_i$, without its
size.

**Why it matters.** In an ionic solid, opposite charges attract and like charges
repel. So the picture inorganic chemists use (Pauling's first rule) is each
cation sitting inside a cage, or *polyhedron*, of anions. In SrTiO₃, Ti sits in
an octahedron of six O, and the real bonds are cation–anion (Ti–O, Sr–O).

Two O atoms can be quite close (2.76 Å in SrTiO₃) without being bonded. They
are simply neighbours on the same cage. Geometry alone cannot tell the
difference, but roles can. That is why later stages ask "are these two sites
the same role or opposite roles?":

$$
\begin{array}{l|l|l}
\textbf{Stage} & \textbf{How it uses roles} & \textbf{Code}\\\hline
\S8\ \text{G2 same-role gate} & \text{cation–cation / anion–anion candidates need }d\le1.15\,d_{\min}\text{ (or a big Voronoi face)} & \texttt{1319-1330}\\
\S8\ \text{G3 opposite-role gate} & \text{cation–anion candidates are judged against the same-role distance} & \texttt{1286-1299}\\
\S12\ \text{polyhedra} & \text{a cation's polyhedron = its anion neighbours; path types like cation–anion–cation} & \texttt{1566-1575}\\
\S13\ \text{crystal field} & \text{only anion neighbours count as ligands} & \texttt{1846-1853}\\
\S13\ \text{bond valence} & \text{only opposite-role pairs contribute; role sets the sign} & \texttt{1854}
\end{array}
$$

A `"neutral"` site opts out of all of these. It is never "same role" or
"opposite role" (G2 tests `ri in ("cation", "anion")`), it gets no polyhedron,
and it is nobody's ligand.

### 4.2 Inputs and outputs

> `crystal_graph_v4.py:613-617`
```python
def _determine_ion_roles(
    species_infos: List[List[Dict[str, Any]]],
    oxidation_states: List[float],
    oxidation_state_source: str,
) -> Tuple[List[str], bool, str]:
```

All three inputs come from §2 and §3:
- `species_infos`: the ragged `[N][S_i]` list of species dicts. Since §3.5, each dict holds its own `"oxi_state"`.
- `oxidation_states`: the `(N,)` list of site averages $q_i$.
- `oxidation_state_source`: the §3 trust flag.

The function returns a 3-tuple, which the caller unpacks at line 1061:

```python
ion_roles, enforce_opposite_charge_edges, ion_role_source = _determine_ion_roles(...)
```

$$
\begin{array}{l|l|l}
\textbf{Name} & \textbf{Type} & \textbf{Meaning}\\\hline
\texttt{ion\_roles} & \texttt{list[str]},\ \text{length }N & \text{one role per site, index-aligned with }\texttt{structure}\\
\texttt{enforce\_opposite\_charge\_edges} & \texttt{bool} & \text{True iff the structure has both a cation and an anion}\\
\texttt{ion\_role\_source} & \texttt{str} & \text{which branch decided (stored as metadata.ion\_role\_source)}
\end{array}
$$

The `bool` only has an effect when the builder is run with
`legacy_strict_role_filter=True`, the old mode that kept *only* cation–anion
edges (lines 1162, 1377). With the default `False`, it is recorded in the
metadata and nothing more.

### 4.3 The decision tree

```
  oxidation_state_source == "unavailable_default_0" ?
        │ no (charges are trusted)                        │ yes (all q are placeholder 0)
        ▼                                                 ▼
  (a) any site holding both a + and a − species?    (c) any site's dominant element in
        │ yes → raise ValueError                          {O, F, S, Se, Cl, Br} ?
        │ no                                              │ yes → those "anion", rest "cation"
        ▼                                                 │       source "fallback_common_anions_..."
  (b) role = sign of q_i                                  │ no  → all "neutral"
        │                                                 │       source "fallback_all_neutral"
        ▼
      source starts with "composition_guess" AND some sites neutral AND some charged ?
        │ yes → all "neutral", source "composition_guess_inconsistent_neutralised"
        │ no  → keep, source "oxidation_state_sign"
```

### 4.4 (a) Hard error on a sign-spanning site

This runs only when charges are trusted. A placeholder 0 has no sign worth
checking.

> `crystal_graph_v4.py:624-635`
```python
    if oxidation_state_source != "unavailable_default_0":
        for idx, sp_info in enumerate(species_infos):
            signs = {("+" if sp["oxi_state"] > 0
                      else ("-" if sp["oxi_state"] < 0 else "0"))
                     for sp in sp_info
                     if sp["occupancy"] > 1e-9}
            if "+" in signs and "-" in signs:
                raise ValueError(...)
```

**What `signs` is.** It is a Python **`set`** of one-character strings, built
fresh for each site by a *set comprehension* (`{expr for x in xs if cond}`).
Reading it from the inside out:

1. `for sp in sp_info` loops over the species dicts of **one** site. For example, on a Sr₀.₅La₀.₅ site this means the Sr dict, then the La dict.
2. `if sp["occupancy"] > 1e-9` skips species whose occupancy is effectively zero, so they cannot trigger the error.
3. The nested conditional expression `"+" if q > 0 else ("-" if q < 0 else "0")` maps the species' **own** charge, from §3.5, to one character.
4. The braces collect the characters into a set. A set keeps each value once, so two positive species give `{"+"}`, not `["+", "+"]`.

So `signs` is always a subset of `{"+", "-", "0"}`. It records *which* signs
occur on the site, not how many species have them:

$$
\begin{array}{l|l|l}
\textbf{Site} & \textbf{species charges} & \texttt{signs}\\\hline
\text{O (ordered)} & (-2) & \{\texttt{"-"}\}\\
\text{Sr}_{0.5}\text{La}_{0.5} & (+2,\ +3) & \{\texttt{"+"}\}\\
\text{Cu (metal)} & (0) & \{\texttt{"0"}\}\\
\text{Sr}^{2+}_{0.5}\text{O}^{2-}_{0.5}\ \text{(contrived)} & (+2,\ -2) & \{\texttt{"+"},\ \texttt{"-"}\}\ \Rightarrow\ \text{error}
\end{array}
$$

`"+" in signs and "-" in signs` uses `in`, which on a set is a membership test.
The vacancy never appears here, because `species_infos` has no `__vac__`
entry (§2).

**Why look at species and not at $q_i$?** Averaging can hide the conflict. The
contrived site above averages to $q_i = 0.5(2) + 0.5(-2) = 0$. That would read
as "neutral" even though the site holds a cation and an anion half the time.

$$
\text{error if }\ \exists\, s,t:\ o_s,o_t>10^{-9},\ q_{i,s}>0,\ q_{i,t}<0
$$

**Terms.** $\exists$ means "there exist". $q_{i,s}$ is the charge of species
$s$ on site $i$, and $o_s$ is its occupancy. In words, the build fails if one
site holds both a positively charged species and a negatively charged species,
each with non-negligible occupancy.

**Origin.** **Project rule.** Such a site has no single role, and the case is
very rare in ionic materials. The authors chose a hard failure over a silent
wrong label (comment at lines 618–623).

### 4.5 (b) Role from the sign of $q_i$, with a covalent-cluster override

> `crystal_graph_v4.py:637-641`
```python
    if oxidation_state_source != "unavailable_default_0":
        roles = [
            "cation" if o > 0 else ("anion" if o < 0 else "neutral")
            for o in oxidation_states
        ]
```

This is a *list comprehension*: one string per entry of the `(N,)` list
`oxidation_states`, in the same order. So `roles[i]` belongs to site `i`. For
SrTiO₃, q = [2, 4, −2, −2, −2] gives
`["cation", "cation", "anion", "anion", "anion"]`.

$$
\rho_i=\begin{cases}\text{cation}, & q_i>0\\ \text{anion}, & q_i<0\\ \text{neutral}, & q_i=0\end{cases}
$$

**The override.** pymatgen's guess sometimes leaves one element at 0 while the
others balance each other. For the carborane B₂H₄C, the `sage` env gives
`{'B': 0.0, 'H': 1.0, 'C': -4.0}`: H and C already balance, so B is "spare".
A truly ionic compound wouldn't have uncharged atoms next to charged ones, so
the builder distrusts the whole guess:

> `crystal_graph_v4.py:657-666`
```python
        if oxidation_state_source.startswith("composition_guess"):
            has_neutral = any(r == "neutral" for r in roles)
            has_charged = any(r in ("cation", "anion") for r in roles)
            if has_neutral and has_charged:
                roles = ["neutral"] * len(roles)
                return roles, False, "composition_guess_inconsistent_neutralised"

        has_cation = any(r == "cation" for r in roles)
        has_anion  = any(r == "anion"  for r in roles)
        return roles, (has_cation and has_anion), "oxidation_state_sign"
```

- `.startswith("composition_guess")` matches both guess rungs from §3, `composition_guess` and `composition_guess_all_oxi`. Charges the file stated explicitly are never overridden.
- `any(...)` takes a generator of `bool`s and is `True` if at least one is `True`. So `has_neutral` and `has_charged` are each one `bool` for the whole structure.
- `["neutral"] * len(roles)` builds a new list of N copies of `"neutral"`, replacing every role.
- The final line packs the 3-tuple of §4.2. `has_cation and has_anion` becomes `enforce_opposite_charge_edges`.

$$
\big(\exists i:\rho_i=\text{neutral}\big)\wedge\big(\exists j:\rho_j\ne\text{neutral}\big)
\;\Rightarrow\;\rho_i:=\text{neutral}\ \ \forall i
$$

**Terms.**
- $\rho_i$: the role of site $i$.
- $\wedge$: "and". $\Rightarrow$: "implies". $:=$: "is set to". $\forall i$: "for every site".

**Origin.** Classifying ions by the sign of their charge is standard ionic
chemistry. The all-neutral override is a **project heuristic** (comment at
lines 643–656). The comment says it prevents wrong roles from causing spurious
"role-swap" costs in GED matching.

### 4.6 (c) No usable charges: a fixed list of common anions

When §3 gave up (`unavailable_default_0`), every $q_i$ is a placeholder 0, so
sign tests are meaningless. The builder falls back to chemistry by element name:

> `crystal_graph_v4.py:668-677`
```python
    site_symbols = [_dominant_symbol(sp_info) for sp_info in species_infos]
    has_common_anion = any(s in COMMON_FALLBACK_ANIONS for s in site_symbols)
    if has_common_anion:
        roles = [
            "anion" if _dominant_symbol(sp_info) in COMMON_FALLBACK_ANIONS else "cation"
            for sp_info in species_infos
        ]
        return roles, True, "fallback_common_anions_O_F_S_Se_Cl_Br"

    return ["neutral"] * len(species_infos), False, "fallback_all_neutral"
```

- `COMMON_FALLBACK_ANIONS = {"O", "F", "S", "Se", "Cl", "Br"}` (line 106) is a `set` of element symbols. These elements are anions in almost every compound that contains them.
- `site_symbols` is a `list[str]` of length N. It holds each site's dominant element from §2, so a Sr₀.₉La₀.₁ site counts as `"Sr"`.
- If any site is one of those anions, those sites become `"anion"` and **every other site** becomes `"cation"`. The `bool` is hard-coded `True`.
- If none is, the structure is treated as non-ionic: all `"neutral"`, and the `bool` is `False`.

This is the branch that rescues the doped structures from §3.4.

### 4.7 Examples (run in the `sage` env)

$$
\begin{array}{l|l|l|l}
\textbf{Structure} & \S3\ \text{source} & \text{roles} & \texttt{ion\_role\_source}\\\hline
\text{SrTiO}_3 & \text{composition\_guess} & \text{cat, cat, an, an, an} & \text{oxidation\_state\_sign}\\
\text{Sr}_{0.9}\text{La}_{0.1}\text{TiO}_3 & \text{unavailable\_default\_0} & \text{cat, cat, an, an, an} & \text{fallback\_common\_anions\_\dots}\\
\text{Cu (fcc)} & \text{composition\_guess} & \text{neutral}\times4 & \text{oxidation\_state\_sign}\\
\text{B}_2\text{H}_4\text{C} & \text{composition\_guess} & \text{neutral (all)} & \text{\dots inconsistent\_neutralised}\\
\text{Fe}_{0.5}\text{Ni}_{0.5}\ \text{(bcc alloy)} & \text{composition\_guess\_all\_oxi} & \text{ValueError} & \text{—}
\end{array}
$$

(B₂H₄C shows pymatgen's guess only; I didn't build a full B₂H₄C structure.)

**Known limitation: the alloy row.** FeNi has an integer formula, so §3 does not
fall to zeros. The common-state rung finds nothing, and the all-states rung
then allows negative metal states. It returns `{'Fe': -2.0, 'Ni': 2.0}` as the
top guess. On the disordered Fe/Ni site, `signs = {"+", "-"}`, so rule (a)
raises and the build fails. An *ordered* alloy such as FeNi₃ would instead get
`{'Fe': 3.0, 'Ni': -1.0}`: no neutral atoms, so the override doesn't fire, and
Ni is labelled an anion. Neither outcome makes chemical sense for a metal. This
isn't changed here. It's a design question for the oxidation-state chain.

**Shapes and operations**
```
(a) sign check   : oxi (S_i,) → set of signs per site; error if {+,−} ⊂ set        (per-site reduction)
(b) ion_roles    : sign(oxidation_states) (N,) → {cation, anion, neutral} (N,)      (element-wise map)
    override     : any(neutral) ∧ any(charged) over (N,) → all neutral (N,)         (global any-reduction, broadcast)
(c) fallback     : dominant_symbol (N,) ∈ {O,F,S,Se,Cl,Br} → anion else cation (N,) (element-wise membership test)
return           : (ion_roles (N,) list[str], enforce_opposite_charge_edges bool, ion_role_source str)
```
Roles are an element-wise function of the `(N,)` oxidation vector, so
`ion_roles[i]` lines up index-for-index with `oxidation_states[i]` and
`structure[i]`. Later stages gather from it with neighbour indices
`j ∈ [0, N)`.

---

## 5. Radii: why v4 refuses to extrapolate

The radical Voronoi in §7 needs a radius per atom. In v3 this was a Shannon
radius extrapolated to CN = 12, which inflated large cations. Ag⁺ is only
tabulated up to CN 6 (1.29 Å), and extrapolation gave about 2.08 Å, pulling
second-shell O into the "core" shell. v4 caps the radius at the **largest
tabulated CN**:

> `crystal_graph_v4.py:311-333`
```python
    cn_to_radius: Dict[int, float] = {}
    for cn_int, cn_label in ROMAN_CN.items():
        spin_vals: List[float] = []
        for spin in SPIN_STATES:
            try:
                ...
                    val = specie.get_shannon_radius(
                        cn=cn_label, spin=spin, radius_type="crystal"
                    )
                spin_vals.append(float(val))
            except Exception:
                continue
        if spin_vals:
            cn_to_radius[cn_int] = float(np.mean(spin_vals))
    ...
    max_cn = max(cn_to_radius.keys())
    return cn_to_radius[max_cn], f"shannon_crystal_max_cn_{ROMAN_CN[max_cn]}"
```

With $\mathcal T(\text{el},q)\subseteq\{1,\dots,14\}$ the coordination numbers
tabulated for that ion and $\Sigma(\text{CN})\subseteq\{\varnothing,\text{HS},\text{LS}\}$
the spin entries present:

$$
\bar r(\text{CN})=\frac{1}{|\Sigma(\text{CN})|}\sum_{\sigma\in\Sigma(\text{CN})} r_{\text{Shannon}}(\text{el},q,\text{CN},\sigma),
\qquad
r^{(0)}=\bar r\big(\text{CN}^\ast\big),\quad \text{CN}^\ast=\max\mathcal T(\text{el},q)
$$

For a mixed site, $r^{(0)}_i=\sum_s o_s r^{(0)}_s\big/\sum_s o_s$. The radius is
never evaluated outside $\mathcal T$, so there is no extrapolation.

**Terms.**
- **Coordination number (CN)**: the number of nearest neighbours bonded to an atom. Ti in SrTiO₃ has CN 6 (an octahedron of O).
- $r_{\text{Shannon}}(\text{el},q,\text{CN},\sigma)$: the tabulated **Shannon crystal radius** of element el with charge $q$, at coordination number CN and spin state $\sigma$. An ion looks larger when it has more neighbours, so the radius depends on CN.
- $\sigma$: the **spin state**: $\varnothing$ (not applicable), HS (high spin) or LS (low spin). Some transition-metal ions have different sizes depending on how their d electrons pair up.
- $\mathcal T$: the set of CNs for which the table has an entry. $\text{CN}^\ast$: the largest of them.
- $\bar r(\text{CN})$: the radius averaged over the available spin states.
- $r^{(0)}$: the starting radius for §7. The superscript (0) means "iteration 0".
- $o_s$: occupancy (as in §2).

**Origin.** The radii table is Shannon, *Acta Cryst.* A32, 751 (1976), the
standard reference for ionic radii. Crystal radii are Shannon's values that
are 0.14 Å larger than his "effective ionic radii" for cations (and smaller
for anions). They sit closer to the electron-density boundary between ions.
Averaging over spin states and capping at $\text{CN}^\ast$ are **project
choices**.

When an ion has both high- and low-spin entries, they are averaged. Both radius
helpers are `lru_cache`d because every site of a given (element, oxidation)
pair asks the same question.

The full fallback ladder for a site's *connectivity* radius
(`_connectivity_radius_angstrom`, `crystal_graph_v4.py:370-393`) is:

```
 oxi known? ──no──────────────────────────────────▶ atomic radius  ("no_oxidation_…")
     │yes
     ▼
 max-known Shannon(symbol, oxi) ──found──▶ use it  ("shannon_crystal_max_cn_…")
     │missing
     ▼
 max-known Shannon(symbol, round(oxi)) ──found──▶ ("rounded_oxi_…")    # e.g. Fe+2.5 → Fe+2
     │missing
     ▼
 atomic → calculated atomic → van der Waals → 1.0 Å  ("fallback_…")
```

Sites that end up with a non-Shannon radius are listed in
`metadata.non_shannon_crystal_radius_nodes` (`crystal_graph_v4.py:1110-1117`)
so you can audit them.

The CN-specific lookup `_site_shannon_radius_angstrom`
(`crystal_graph_v4.py:415`) is used twice: once between the Voronoi passes and
once to set the final `node["shannon_radius_angstrom"]`. It follows the same
"exact CN → max-known CN → atomic" ladder, and again it never extrapolates.

**Shapes and operations**
```
_max_known_shannon_... : table lookup over CN ∈ {I…XIV} × spin ∈ {none, HS, LS}  → up to (14, 3) values
                         mean over the spin axis → (≤14,);  pick entry at max CN → scalar r
_shannon_radius_...    : single table lookup at (symbol, oxi, CN)                  → scalar r
_site_connectivity_radius    : r (S_i,), occ (S_i,) → (occ · r)/Σocc  scalar       (weighted inner product, as §2)
initial_radii                : stack over sites                                   → (N,)
_site_shannon_radius_angstrom: same lookup + weighted average at a given CN       → scalar ⇒ radii_pass2 (N,)
```
Each radius is a table lookup reduced over spin states (mean) and then over
species (occupancy-weighted). Both radius vectors are `(N,)` and indexed by
site, which lets §7 compare them element-wise (`|r⁽¹⁾ − r⁽⁰⁾|`) and gather
them by neighbour index (`radii[j]`).

---

## 6. Periodic neighbour lists

pymatgen returns every (centre, neighbour, image offset, distance) tuple within
`max_search_radius` (8 Å by default):

> `crystal_graph_v4.py:1122-1124`
```python
    center_indices, point_indices, offset_vectors, distances = structure.get_neighbor_list(
        max_search_radius
    )
```

$$
\mathcal N(i)=\Big\{(j,\mathbf t)\in\{0,\dots,N-1\}\times\mathbb Z^3 \;:\; 0<d_{ij\mathbf t}\le R_{\max}\Big\},
\qquad R_{\max}=8\,\text{Å}
$$

**Terms.**
- $\mathcal N(i)$: the neighbour set of atom $i$, every atom $j$ in every periodic image $\mathbf t$ that lies within $R_{\max}$.
- $d_{ij\mathbf t}$: the distance from $i$ to that copy of $j$ (defined just below).
- $\times$: Cartesian product (all pairs). "$0<$" excludes the atom itself.

**Origin.** A periodic neighbour search within a cutoff is standard practice
in solid-state simulation. $R_{\max}=8$ Å is a **project parameter**.

Each contact is sorted into one of three buckets:

```
                         ┌─ i == j, offset ≠ 0 ─▶ per_center_self[i]   (fallback only)
 (i, j, offset, d) ──────┤
                         └─ i ≠ j ─────────────▶ per_center_all[i]    (geometry; Voronoi input)
                                                     │
                                                     └─ legacy role filter passes?
                                                          ─▶ per_center_filt[i]  (edge candidates)
```

The Cartesian bond vector is rebuilt from fractional coordinates *including the
image offset*, so it always points at the specific periodic copy:

> `crystal_graph_v4.py:1142-1147`
```python
        frac_vec = (
            structure[j].frac_coords
            + np.array(offset, dtype=float)
            - structure[i].frac_coords
        )
        cart_vec = np.asarray(lattice.get_cartesian_coords(frac_vec), dtype=float)
```

$$
\mathbf v_{ij\mathbf t}=(\mathbf f_j+\mathbf t-\mathbf f_i)\,M\in\mathbb R^3,
\qquad d_{ij\mathbf t}=\lVert\mathbf v_{ij\mathbf t}\rVert_2,
\qquad \mathbf v_{ji(-\mathbf t)}=-\mathbf v_{ij\mathbf t}
$$

**Terms.**
- $\mathbf v_{ij\mathbf t}$: the Cartesian vector from atom $i$ to the copy of atom $j$ shifted by $\mathbf t$ cells.
- $\lVert\cdot\rVert_2$: Euclidean length, $\sqrt{x^2+y^2+z^2}$.
- The last identity says that the same bond seen from the other end points the opposite way, with the opposite image offset.

**Origin.** Standard vector geometry. The fractional-to-Cartesian map is the
one defined in §1.

In the default (non-legacy) mode, `per_center_filt` equals `per_center_all` with
distances attached. The legacy cation↔anion-only pre-filter at
`crystal_graph_v4.py:1162-1168` is skipped.

**Monatomic cells.** In elemental Cs, for example, every neighbour is an image
of atom 0, so `per_center_all` would be empty. The self-images are injected
back in as candidates:

> `crystal_graph_v4.py:1180-1184`
```python
    for i in range(n_nodes):
        if not per_center_all[i] and per_center_self[i]:
            for j, offset, cart_vec, d in per_center_self[i]:
                per_center_all[i].append((j, offset, cart_vec))
                per_center_filt[i].append((j, offset, cart_vec, d))
```

### Canonical edge keys

An undirected periodic edge can be reached from both ends, as
`(i, j, +off)` and as `(j, i, −off)`. `_canonical_edge` maps both to a single
key. For a self-image edge it forces the first non-zero offset component to be
positive, so `+off` and `−off` collapse into one edge:

> `crystal_graph_v4.py:695-710`
```python
    if i < j:
        return i, j, offset
    if i > j:
        return j, i, tuple(-x for x in offset)
    ...
    off = tuple(int(x) for x in offset)
    for c in off:
        if c > 0:
            return i, j, off
        if c < 0:
            return i, j, tuple(-x for x in off)
    return i, j, off  # all-zero offset = true self-loop (not emitted as an edge)
```

$$
\kappa(i,j,\mathbf t)=
\begin{cases}
(i,j,\mathbf t), & i<j\\
(j,i,-\mathbf t), & i>j\\
(i,i,\operatorname{sgn}(t_{k^\ast})\,\mathbf t), & i=j,\ k^\ast=\min\{k:t_k\ne0\}
\end{cases}
\qquad\Rightarrow\qquad \kappa(i,j,\mathbf t)=\kappa(j,i,-\mathbf t)
$$

**Terms.**
- $\kappa$: the canonical-key function.
- $t_k$: the $k$-th component of $\mathbf t$. $k^\ast$: the first non-zero component.
- $\operatorname{sgn}$: the sign function ($+1$ or $-1$). Multiplying by it makes the first non-zero component positive.
- The final identity is the property that matters: both directions of a bond map to the same key.

**Origin.** **Project convention.** Choosing one representative per
equivalence class is a standard way to deduplicate undirected edges.

```
   atom 0 ●──────────● atom 1 [+1,0,0]          key = (0, 1, (1,0,0))
   atom 1 ●──────────● atom 0 [-1,0,0]          key = (0, 1, (1,0,0))   ← same key
```

**Shapes and operations**
```
get_neighbor_list(8 Å) → center (C,), point (C,), offsets (C,3) ints, distances (C,)
                         (all periodic images t ∈ ℤ³ with ‖r_j + t·M − r_i‖ ≤ 8 Å)
per contact c = (i, j, t):
  frac_vec = F[j] (3,) + t (3,) − F[i] (3,)  → (3,)      element-wise vector add/subtract in fractional space
  cart_vec = frac_vec (3,) @ M (3,3)         → (3,)      same linear map as §1, applied to a difference vector
  d        = ‖cart_vec‖ = sqrt(Σ_k v_k²)     → scalar    L2 norm reduces the 3-axis
partition the C contacts by center index i:
  i ≠ j            → per_center_all[i] : K_i × (j, t(3,), cart_vec(3,))
                     per_center_filt[i]: K_i × (…, d)   (identical rows in default mode)
  i = j, t ≠ 0     → per_center_self[i]                 (only merged in if K_i = 0)
_canonical_edge    : (i, j, t) → (i, j, t) if i<j, else (j, i, −t)   (swap + negate the offset)
```
Because the map from fractional to Cartesian space is linear, subtracting in
fractional space and then multiplying by `M` gives the same result as
subtracting Cartesian positions. Adding the integer offset `t` selects the
periodic copy. Stacking the `cart_vec` rows of `per_center_all[i]` gives
`(K_i, 3)`, which is the input shape §7 expects. Reversing an edge negates
both its vector and its offset, which is why `_canonical_edge` negates `t`
when it swaps the endpoints.

---

## 7. Self-consistent radical Voronoi

### 7.1 What a radical (power) Voronoi does

In an ordinary Voronoi diagram, the face between two atoms sits at the
midpoint of the line joining them. In a radical (Laguerre) diagram, a larger
atom pushes the face away from itself. The docstring gives the face position:

> `crystal_graph_v4.py:787-789`
```python
    The power-diagram boundary between atoms i and j lies at
        d_ij/2 + (r_i² − r_j²) / (2·d_ij)
    from atom i, so atoms with larger radii "push" boundaries outward, giving
```

The radical cell of centre $i$ (at the origin) is the set of points whose
*power distance* to $i$ is no larger than to any neighbour:

$$
\mathcal V_i=\Big\{\mathbf x\in\mathbb R^3 \;:\; \lVert\mathbf x\rVert^2-r_i^2\;\le\;\lVert\mathbf x-\mathbf v_k\rVert^2-r_k^2\ \ \forall k\Big\}
$$

Setting the two sides equal along $\mathbf v_k$ places the face at

$$
t_k=\frac{d_k}{2}+\frac{r_i^2-r_k^2}{2\,d_k}\quad\text{from } i,\qquad t_k\in\mathbb R
\ \ (\text{equals } d_k/2 \text{ when } r_i=r_k)
$$

**Terms.**
- $\mathcal V_i$: the **radical Voronoi cell** of atom $i$, the region of space that "belongs" to atom $i$.
- $\mathbf x$: any point in space. $\mathbf v_k$: the position of neighbour $k$ relative to $i$. $d_k=\lVert\mathbf v_k\rVert$.
- $r_i,r_k$: the radii assigned to atom $i$ and neighbour $k$ (the Shannon radii of §5).
- $\lVert\mathbf x-\mathbf p\rVert^2-r^2$: the **power distance** from $\mathbf x$ to a sphere of radius $r$ centred at $\mathbf p$. It is negative inside the sphere and positive outside.
- $t_k$: the distance from $i$ to the shared face, measured along the $i\to k$ line. A larger $r_i$ moves the face away from $i$.

**Origin.** **Established mathematics.**
- The ordinary Voronoi diagram is due to Voronoi (1908) and Dirichlet. In crystallography the same cell is the Wigner–Seitz cell.
- The power (Laguerre) diagram, which weights each cell by a radius, is a classical generalisation (Aurenhammer, *SIAM J. Comput.* 16, 78 (1987)).
- It was introduced to atomic structures as the "radical tessellation" by Gellatly & Finney, *J. Non-Cryst. Solids* 50, 313 (1982).

```
        ordinary Voronoi                       radical Voronoi
   Sr(big)           O(small)            Sr(big)              O(small)
     ●────────┼────────●                   ●─────────────┼─────●
           d/2                                  d/2 + (r_Sr² − r_O²)/2d
```

The **Voronoi weight** of neighbour *j* seen from centre *i* is the area of the
shared face divided by the total surface area of *i*'s cell. It is a fraction
in [0, 1], and a neighbour that only touches a sliver of the cell gets a small
weight. The centre is placed at the middle of a cube of side
`L = 2·(max_dist + 1)` with up to 80 nearest neighbours around it, and the
tessellation is done by Voro++ through `tess`:

> `crystal_graph_v4.py:807-830`
```python
        max_dist = float(dists[order[-1]]) if m > 0 else 1.0
        L = 2.0 * (max_dist + 1.0)
        shift = L / 2.0

        pts = [[shift, shift, shift]]
        radii_list = [center_radius]
        ...
        c = _TessContainer(pts, limits=(L, L, L), periodic=False, radii=radii_list)

        raw_areas = np.zeros(m)
        for cell in c:
            if cell.id != 0:
                continue
            for nbr_id, area in zip(cell.neighbors(), cell.face_areas()):
                ...
                    raw_areas[nbr_pos] = float(area)
            break
```

$$
w_{i\to k}=\frac{A_{ik}}{\sum_{k'} A_{ik'}}\in[0,1],\qquad \sum_k w_{i\to k}=1,
\qquad A_{ik}=\operatorname{area}\big(\partial\mathcal V_i\cap\partial\mathcal V_k\big),
\qquad k\in\text{80 nearest}
$$

**Terms.**
- $A_{ik}$: the area (Å²) of the face shared by the cells of $i$ and $k$. $\partial\mathcal V$ is the surface of a cell, so $\partial\mathcal V_i\cap\partial\mathcal V_k$ is their common face.
- $w_{i\to k}$: the **Voronoi weight**, the fraction of $i$'s cell surface that faces $k$. The arrow marks the perspective: it is computed in $i$'s cell, so $w_{i\to k}\ne w_{k\to i}$ in general.
- $k'$: runs over all of $i$'s neighbours (the normalising sum).

**Origin.** Using Voronoi faces to decide which atoms are neighbours is an
established way to define coordination. O'Keeffe, *Acta Cryst.* A35, 772
(1979) weighted faces by solid angle. Normalising by face *area*, and the
80-neighbour cap, are **this project's variant**.

Each centre gets its *own local* tessellation. This is why weights are
asymmetric: `w(i→j) ≠ w(j→i)`, and both are kept on the edge. If `tess` is not
installed, or the radical computation fails, the code falls back to an
unweighted scipy Voronoi (`_compute_voronoi_weights_scipy`,
`crystal_graph_v4.py:727`). Which path ran is recorded in
`metadata.edge_method` as `voronoi_v4_radical_econ` or
`voronoi_v4_scipy_econ`.

```
               centre i (local tessellation)
                    ╱‾‾‾‾‾‾╲
             j₁  ● ╱  face  ╲ ● j₂            w(i→j) = A_face(i,j) / Σ_k A_face(i,k)
                  │    ● i    │
             j₃  ● ╲        ╱ ● j₄
                    ╲______╱
                       ● j₅   ← far neighbour: tiny or zero face
```

### 7.2 The two passes

The radius used in the tessellation depends on CN, and CN depends on the
tessellation. v4 breaks this loop with a single fixed-point step:

> `crystal_graph_v4.py:1234-1247`
```python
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
```

$$
\mathbf w^{(1)}=\mathcal W\big(\mathbf r^{(0)}\big),\qquad
\text{CN}^{(1)}_i=\max\!\Big(1,\ \sum_k \mathbb 1\big[w^{(1)}_{i\to k}\ge\varepsilon\big]\Big),\quad \varepsilon=0.005
$$

$$
r^{(1)}_i=r_{\text{Shannon}}\big(\text{el}_i,q_i,\text{CN}^{(1)}_i\big),\qquad
\mathbf w=\begin{cases}\mathcal W\big(\mathbf r^{(1)}\big), & \lVert\mathbf r^{(1)}-\mathbf r^{(0)}\rVert_\infty>0.01\,\text{Å}\\ \mathbf w^{(1)}, & \text{otherwise}\end{cases}
$$

**Terms.**
- $\mathcal W(\mathbf r)$: "run the Voronoi pass with radii $\mathbf r$", which returns all the weights $w_{i\to k}$.
- $\mathbf r^{(0)}$, $\mathbf r^{(1)}$: the radius vectors (one entry per site) before and after the update.
- $\mathbf w^{(1)}$: the pass-1 weights.
- $\mathbb 1[\cdot]$: indicator function, 1 if the condition holds and 0 otherwise. Summing it counts neighbours.
- $\varepsilon=0.005$: the minimum face fraction for a neighbour to count.
- $\text{CN}^{(1)}_i$: tentative coordination number, floored at 1.
- $\lVert\cdot\rVert_\infty$: the largest absolute entry, i.e. the biggest radius change at any site.

**Origin.** **Project algorithm.** This is one step of a fixed-point update:
radii determine CN, which in turn determines the radii.

The tentative CN is simply the number of neighbours above the extended
threshold (0.5 % of cell area), floored at 1 so the Shannon lookup never sees
CN = 0 (`crystal_graph_v4.py:1228-1232`).

```
 pass 1:  r⁽⁰⁾ = max-known Shannon  ──▶ Voronoi ──▶ CN⁽¹⁾ = #{w ≥ 0.005}
                                                         │
 pass 2:  r⁽¹⁾ = Shannon(CN⁽¹⁾)     ◀────────────────────┘
          if max|r⁽¹⁾ − r⁽⁰⁾| > 0.01 Å:  Voronoi again ──▶ final weights
```

Inside `_run_voronoi_pass`, if two entries map to the same `(j, offset)` key,
the larger weight is kept (`crystal_graph_v4.py:1213-1217`). `radii_pass2` is
then kept as `working_radii` and used later for `bond_length_over_sum_radii`.

**Shapes and operations**
```
_run_voronoi_pass(radii (N,)):  for each centre i
  cart_vecs   = stack(per_center_all[i].cart_vec)  → (K_i,3)
  nbr_radii   = radii[j_1 … j_K]                   → (K_i,)   gather: index the (N,) vector with K_i neighbour ids
  _compute_voronoi_weights(cart_vecs, radii[i], nbr_radii):
    dists       = ‖cart_vecs‖ row-wise             → (K_i,)   L2 norm over the 3-axis
    order       = argsort(dists)[:80]              → (m_i,)   sort, then truncate
    pts         = concat[0⃗ (1,3), cart_vecs[order] (m_i,3)] + L/2   → (m_i+1, 3)   centre first, shifted into the box
    radii_list  = concat[r_i (1,), nbr_radii[order] (m_i,)]        → (m_i+1,)
    raw_areas   = face area of cell 0 shared with point k          → (m_i,)   (Voro++ geometry, §7.1)
    w_sel       = raw_areas / Σ raw_areas                          → (m_i,)   sum-normalise to 1
    weights     = zeros(K_i); weights[order] = w_sel               → (K_i,)   scatter back into original row order
  vw[i]       = {(j, t) → w}  (max over duplicate keys)            ≤ K_i entries
_tentative_cn(i) = max(1, Σ_k [w_k ≥ 0.005])        → int      (threshold + count reduction)  ⇒ CN⁽¹⁾ (N,)
radii_pass2      = Shannon(CN⁽¹⁾)                   → (N,)
rerun test       = max_i |radii_pass2 − initial_radii| > 0.01   (element-wise abs diff (N,), then max-reduce)
```
The shapes work out because of three index operations. `pts` and
`radii_list` are concatenated in the same order, so Voro++ pairs point *k*
with radius *k*. `order` is used both to gather (`cart_vecs[order]`) and to
scatter (`weights[order] = …`), so each weight returns to the row of the
neighbour it came from. And the `(N,)` radius vector is gathered by neighbour
id, so `nbr_radii[k]` is always the radius of the atom at `cart_vecs[k]`.

---

## 8. Edge selection: four gates

Every candidate `(i, j, offset, d)` in `per_center_filt` has to pass a series of
gates (`crystal_graph_v4.py:1306-1366`). Two per-centre reference distances
are computed first:

* `d_min_filt[i]`: the shortest candidate distance from *i*
  (`crystal_graph_v4.py:1256-1261`).
* `d_sr_all[i]`: the closest *same-role* geometric distance from *i*,
  including periodic self-images, so that one-atom-per-element cells such as
  NaCl still get a finite reference (`crystal_graph_v4.py:1279-1299`).

```
 candidate (i, j, off, d)
        │
        ▼
 ┌─────────────────────────────┐   fail
 │ G1  d ≤ 2.0 · d_min(i)      │ ─────────▶ drop
 └──────────────┬──────────────┘
                ▼
       roles of i, j both charged?
        │ same role                          │ opposite role
        ▼                                    ▼
 ┌──────────────────────────────┐   ┌─────────────────────────────────────┐
 │ G2  d ≤ 1.15·max(dmin_i,j)   │   │ G3  d ≤ 1.2·max(d_sr(i), d_sr(j))   │──fail──▶ drop
 │     else rescue if           │   └──────────────────┬──────────────────┘
 │     max(w_ij,w_ji) ≥ 0.08    │──fail──▶ drop        │
 └──────────────┬───────────────┘                      │
                └────────────────┬─────────────────────┘
                                 ▼
                 ┌──────────────────────────────────┐   fail
                 │ G4  max(w_ij, w_ji) ≥ 0.005      │ ─────────▶ drop
                 └─────────────────┬────────────────┘
                                   ▼
                      selected_edges[canonical key]
```

The four gates combine into one admission predicate. Write
$\bar w=\max(w_{i\to j},w_{j\to i})$, let $d^{\min}_i$ be the shortest
candidate distance at $i$, and let $d^{\text{sr}}_i$ be the shortest
same-role distance at $i$:

$$
\text{admit}(i,j,\mathbf t)=
\underbrace{\big[d\le 2.0\,d^{\min}_i\big]}_{G1}\wedge
\begin{cases}
\underbrace{\big[d\le1.15\max(d^{\min}_i,d^{\min}_j)\ \vee\ \bar w\ge0.08\big]}_{G2}, & \rho_i=\rho_j\in\{\pm\}\\[4pt]
\underbrace{\big[d\le1.2\max(d^{\text{sr}}_i,d^{\text{sr}}_j)\big]}_{G3}, & \rho_i\ne\rho_j,\ \rho_i,\rho_j\in\{\pm\}\\[4pt]
\text{true}, & \text{either neutral}
\end{cases}
\wedge
\underbrace{\big[\bar w\ge0.005\big]}_{G4}
$$

**Terms.**
- $(i,j,\mathbf t)$: a candidate bond from $i$ to the copy of $j$ in image $\mathbf t$, of length $d$.
- $\bar w$: the larger of the two directional Voronoi weights (§7). The bond passes if *either* atom sees a substantial face.
- $d^{\min}_i$: the shortest candidate bond at $i$, i.e. its nearest-neighbour distance.
- $d^{\text{sr}}_i$: the distance from $i$ to its nearest atom of the **same role** (cation to cation, or anion to anion), including its own periodic copies. It sets the natural lattice spacing.
- $\rho_i=\rho_j\in\{\pm\}$: both atoms are charged with the same sign. $\rho_i\ne\rho_j$: one is a cation and the other an anion.
- $[\cdot]$: true or false. $\wedge$: and. $\vee$: or.
- $2.0,\ 1.15,\ 1.2$: distance ratios. $0.08,\ 0.005$: Voronoi-weight thresholds.

**Origin.** **Project heuristics.**
- The idea that ionic crystals have cation–anion bonds, and like-charged ions avoid each other, is Pauling's (*J. Am. Chem. Soc.* 51, 1010 (1929)).
- The specific ratios were tuned on test cases, as recorded in the docstring at `crystal_graph_v4.py:980-1017`: SrTiO₃ O–O, KPSe₃ P–P, BaNiSn₃ Sn–Sn and BaCO₃ Ba–O.

**G1, the global distance guard**, rejects anything more than twice the
shortest bond at the centre:

> `crystal_graph_v4.py:1307-1310`
```python
        max_d_i = max_bond_ratio * d_min_filt[i]
        for j, offset, _, d_ij in per_center_filt[i]:
            if d_ij > max_d_i:
                continue
```

**G2, the same-role guard with a Voronoi rescue.** Ionic next-nearest
same-role contacts (O–O in SrTiO₃ at about 1.42× Ti–O) are rejected. Covalent
or metallic same-role bonds survive, either because they *are* the shortest
contact (P–P in KPSe₃, B–B in borides) or because their Voronoi face is large
(Sn–Sn in BaNiSn₃):

> `crystal_graph_v4.py:1322-1337`
```python
                    if ri == rj:
                        ref = max(d_min_filt[i], d_min_filt[j])
                        if ref > 0 and d_ij > same_role_max_bond_ratio * ref:
                            ...
                            w_ij_probe = voronoi_weights[i].get((j, offset), 0.0)
                            w_ji_probe = voronoi_weights[j].get(
                                (i, (-offset[0], -offset[1], -offset[2])), 0.0,
                            )
                            if max(w_ij_probe, w_ji_probe) < same_role_strong_voronoi_threshold:
                                continue
```

**G3, the opposite-role cap**, limits how far a cation–anion bond can reach,
using the like-charge lattice spacing as the yardstick. This is the BaCO₃ fix:
Ba–O at 4.14 Å is above 1.2 × 3.25 Å (Ba–C):

> `crystal_graph_v4.py:1345-1348`
```python
                        ref_sr = max(d_sr_all[i], d_sr_all[j])
                        if (ref_sr < float("inf")
                                and d_ij > opposite_role_max_bond_ratio * ref_sr):
                            continue
```

Neutral atoms skip both G2 and G3, because the `if ri in ("cation", "anion") and
rj in (...)` test at `crystal_graph_v4.py:1321` fails for them.

**G4, the Voronoi weight threshold.** An edge is kept if *either* endpoint
sees a face of at least 0.5 %. The reverse weight is looked up under the
negated offset:

> `crystal_graph_v4.py:1349-1354`
```python
            w_ij = voronoi_weights[i].get((j, offset), 0.0)
            neg: Tuple[int, int, int] = (-offset[0], -offset[1], -offset[2])
            w_ji = voronoi_weights[j].get((i, neg), 0.0)

            if max(w_ij, w_ji) < extended_weight_threshold:
                continue
```

Survivors are stored under the canonical key, with the weights reordered so that
`w_src` always belongs to the canonical source (`crystal_graph_v4.py:1356-1366`).

The legacy-mode isolated-node rescue at `crystal_graph_v4.py:1377-1414` reruns
G1 and G4 without the role filter for atoms that ended up with no edges. It
only runs when `legacy_strict_role_filter=True`.

**Shapes and operations**
```
d_min_filt[i]     = min_k d_k over per_center_filt[i]           (K_i,) → scalar ⇒ (N,)   min-reduce
self_image_min[i] = min d over i's own periodic images          → (N,)                    min-reduce
d_sr_all[i]       = min(self_image_min[i], min_{j: role j = role i} ‖cart_vec‖)  → (N,)  masked min-reduce
per candidate (i, j, t, d):
  G1: d ≤ 2.0 · d_min_filt[i]                                   scalar compare
  G2: d ≤ 1.15 · max(d_min_filt[i], d_min_filt[j])              gather 2 values from (N,), max, compare
      else max(vw[i][(j,t)], vw[j][(i,−t)]) ≥ 0.08
  G3: d ≤ 1.2 · max(d_sr_all[i], d_sr_all[j])                   gather 2 values from (N,), max, compare
  G4: max(vw[i][(j,t)], vw[j][(i,−t)]) ≥ 0.005                  two dict lookups, max
selected_edges : {(src, tgt, t(3,)) → (w_src, w_tgt, max_w, d)}   ≤ Σ K_i entries; duplicate keys keep the larger max_w
```
Every gate is a scalar comparison between one candidate's distance and
per-node references gathered from `(N,)` vectors at its two endpoints. The
reverse weight is looked up with `−t` because `vw[j]` was built from *j*'s own
neighbour list, where *i* appears at the negated offset (§6). This lookup is
what pairs the two directional weights of the same physical bond.

---

## 9. Hard cap

No atom may have more than `hard_cap` (14) incident edges. Each atom ranks its
edges by `max_w` and marks the excess for removal. Removal is global, so an
edge dropped by one endpoint disappears for the other endpoint too:

> `crystal_graph_v4.py:1425-1432`
```python
    keys_to_remove: set = set()
    for edge_list in node_incident.values():
        if len(edge_list) > hard_cap:
            edge_list.sort(reverse=True)
            for _, key in edge_list[hard_cap:]:
                keys_to_remove.add(key)
    for key in keys_to_remove:
        selected_edges.pop(key, None)
```

$$
\mathcal E_{\text{final}}=\mathcal E\ \setminus\ \bigcup_{i}\ \operatorname{bottom}_{\,\deg_i-14}\big(\{e\ni i\},\ \bar w_e\big),
\qquad\text{(nothing is removed at } i \text{ if } \deg_i\le14)
$$

**Terms.**
- $\mathcal E$: the set of admitted edges. $\{e\ni i\}$: the edges touching atom $i$. $\deg_i$: how many there are.
- $\bar w_e$: the edge's larger Voronoi weight.
- $\operatorname{bottom}_k(\cdot,\bar w)$: the $k$ edges with the smallest $\bar w$.
- $\setminus$: set difference. $\bigcup_i$: union over all atoms.

**Origin.** **Project rule.** 14 is about the largest coordination seen in
ordinary inorganic structures: body-centred cubic metals have 8 + 6, and
12 is common for large cations.

**Shapes and operations**
```
node_incident[i] : list of (max_w, key) for edges touching i     Σ_i lengths = 2·|selected_edges|   (each edge listed at both ends)
per node         : sort by max_w descending, slice [14:]          → keys to drop                      (top-k selection)
keys_to_remove   : union over all nodes                           (set union)
output           : selected_edges minus keys_to_remove            → E entries, deg_i ≤ 14
```
Each edge appears in two incident lists, so it can be dropped from either
end. Removing it from the shared dict removes it for both endpoints, which
keeps `Σ deg_i = 2E` true afterwards.

---

## 10. Materialising edges

Edges are emitted in sorted key order, which gives deterministic edge IDs. Each
edge stores geometric and chemical descriptors. `coordination_sphere` and the
ECoN weights are placeholders until §11:

> `crystal_graph_v4.py:1467-1488`
```python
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
```

For edge $e=(s,t,\mathbf t)$:

$$
\mathbf v_e=(\mathbf f_t+\mathbf t-\mathbf f_s)M,\quad
\ell_e=\lVert\mathbf v_e\rVert,\quad
\beta_e=\frac{\ell_e}{r^{(1)}_s+r^{(1)}_t}\in(0,\infty),\quad
\Delta\chi_e=\lvert\chi_s-\chi_t\rvert\in[0,\infty)
$$

**Terms.**
- $s,t$: the source and target atoms. $\mathbf v_e$: the bond vector. $\ell_e$: the bond length (Å).
- $r^{(1)}$: the CN-specific Shannon radii from §7.
- $\beta_e$: **bond length over the sum of radii**. About 1 means a normal ionic contact, well below 1 a compressed bond, and above 1 a stretched or weak contact.
- $\chi$: **electronegativity**, an atom's tendency to attract bonding electrons. $\Delta\chi_e$ is the difference across the bond. A large $\Delta\chi$ means an ionic bond and a small one a covalent or metallic bond.

**Origin.**
- Bond lengths and the comparison with the sum of ionic radii are classical (Pauling; Shannon 1976).
- Pauling electronegativity: Pauling, *J. Am. Chem. Soc.* 54, 3570 (1932).
- Allen electronegativity (the average valence-electron energy): Allen, *J. Am. Chem. Soc.* 111, 9003 (1989).
- Linking $\Delta\chi$ to ionic character is Pauling's.

```
            cart_vec  (source → target image)
   source ●━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━▶● target @ to_jimage
          │ voronoi_weight_source           │ voronoi_weight_target
          │ ecn_weight_source               │ ecn_weight_target
          └── bond_length / (r_src + r_tgt) = bond_length_over_sum_radii
              |χ_src − χ_tgt| = delta_chi_{pauling,allen}
```

The pipeline then enforces an invariant: every atom must have at least one
edge. Otherwise the structure is treated as broken and the build raises
(`crystal_graph_v4.py:1495-1501`), so batch drivers log it to `failed.txt`
instead of caching a node with no geometry.

**Shapes and operations** (`edges[]` viewed as tensors)
```
sorted(selected_edges.keys())        → E keys, edge id = position in sorted order
edge_index = (src, tgt)              → (2,E)       to_jimage n → (E,3)
cart_vec   = (F[tgt] + t − F[src]) @ M            (E,3)@(3,3) → (E,3)   same map as §6, row-wise
bond_length = ‖cart_vec‖ row-wise                  (E,3) → (E,)         L2 norm over the 3-axis
bond_length_over_sum_radii = bond_length / (r[src] + r[tgt])
                             (E,) / ((E,) + (E,)) → (E,)               two gathers from r (N,) by edge_index, add, divide
delta_chi_* = |χ[src] − χ[tgt]|      (E,) − (E,) → (E,)                two gathers from χ (N,), subtract, abs
voronoi_weight_src/tgt               → (E,) each   (copied from selected_edges)
adjacency[i] : (eid, nbr, +cart_vec) at src, (eid, nbr, −cart_vec) at tgt   Σ lengths = 2E
```
All per-edge features come from gathering per-node `(N,)` vectors with the
two rows of `edge_index` and combining them element-wise, which gives `(E,)`.
Seen from the target, a bond is the source's vector negated. That is why
`adjacency` stores `−cart_vec` at the target end: every stored vector then
points away from the node holding it.

---

## 11. Hoppe ECoN: continuous bond strength and core/extended labels

Once the edge set is fixed, each atom computes Hoppe's effective coordination
number over its own incident bonds. The weighted mean bond length `l_av` is
solved by fixed-point iteration, starting from the shortest bond:

> `crystal_graph_v4.py:895-907`
```python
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
```

For atom $i$ with incident bond lengths $\ell_1,\dots,\ell_{\deg_i}>0$:

$$
\ell_{\text{av}}^{(0)}=\min_k \ell_k,\qquad
\ell_{\text{av}}^{(t+1)}=\frac{\sum_k \ell_k\,\exp\!\big(1-(\ell_k/\ell_{\text{av}}^{(t)})^6\big)}{\sum_k \exp\!\big(1-(\ell_k/\ell_{\text{av}}^{(t)})^6\big)},
\qquad \text{stop when } \big|\ell_{\text{av}}^{(t+1)}-\ell_{\text{av}}^{(t)}\big|<10^{-6}\ \text{or } t=20
$$

$$
w_k=\exp\!\big(1-(\ell_k/\ell_{\text{av}})^6\big)\in(0,e),\qquad
\text{ECoN}_i=\sum_k w_k\in(0,\,e\cdot\deg_i)
$$

$w_k=1$ at $\ell_k=\ell_{\text{av}}$, $w_k>1$ for bonds shorter than
$\ell_{\text{av}}$, and $w_k\to0$ as $\ell_k/\ell_{\text{av}}\to\infty$.

**Terms.**
- $\ell_k$: length of the $k$-th bond at atom $i$. $\deg_i$: the number of bonds.
- $\ell_{\text{av}}$: the **weighted mean bond length**. Its superscript $(t)$ is the iteration number, starting from the shortest bond.
- $w_k$: the **ECoN bond weight**, which says how much bond $k$ counts toward the coordination. $e\approx2.718$ is its upper bound (reached only as $\ell_k\to0$).
- $\text{ECoN}_i$: the **effective coordination number**, a continuous version of CN. It is about 6 for a regular octahedron and less than 6 when some bonds are long.
- The exponent 6 makes the weight fall steeply, so bonds only about 10 % longer than average already count for less than half.

**Origin.** **Established method.** Hoppe, *Z. Kristallogr.* 150, 23 (1979).
The weight formula and the self-consistent mean are Hoppe's. Only the
iteration cap (20) and the tolerance ($10^{-6}$) are implementation choices.

The sixth power makes the weight drop off very steeply:

![ECoN weight w = exp(1 − (ℓ/ℓ_av)^6) against ℓ/ℓ_av, with the 0.5 core/extended threshold](figures/econ_weight.svg)

The curve crosses the 0.5 threshold at
$\ell/\ell_{\text{av}}=(1+\ln 2)^{1/6}\approx1.092$. Bonds more than about
9 % longer than the weighted mean count as "extended" from that atom's
point of view.

$$
\begin{array}{|c|c|l|}
\hline
\ell/\ell_{\text{av}} & w & \\
\hline
1.00 & 1.00 & \text{core}\\
1.05 & 0.71 & \text{core}\\
1.10 & 0.46 & \text{extended}\\
1.20 & 0.14 & \text{extended}\\
1.42 & \approx 0.0007 & \text{extended (SrTiO}_3\text{ Sr--O seen from O)}\\
\hline
\end{array}
$$

<details>
<summary>pgfplots source (<code>figures/econ_weight.tex</code>)</summary>

The figure is generated from this source. To rebuild it:
`latex econ_weight.tex && dvisvgm --no-fonts --exact-bbox -o econ_weight.svg econ_weight.dvi`.
The SVG stores glyphs as paths, so it displays without any TeX fonts
installed.

```latex
\begin{axis}[
  width=11cm, height=6.5cm,
  xmin=0.95, xmax=1.5, ymin=0, ymax=1.25,
  xlabel={$\ell/\ell_{\mathrm{av}}$},
  ylabel={$w=\exp\!\big(1-(\ell/\ell_{\mathrm{av}})^6\big)$},
  grid=major, axis lines=left,
]
  % core / extended regions split at w = 0.5  <=>  x = (1 + ln 2)^{1/6}
  \fill[blue!6]   (axis cs:0.95,0)   rectangle (axis cs:1.0917,1.25);
  \fill[orange!8] (axis cs:1.0917,0) rectangle (axis cs:1.5,1.25);
  \addplot[domain=0.95:1.5, samples=300] {exp(1 - x^6)};
  \addplot[dashed, red!70!black, domain=0.95:1.5] {0.5};
  \addplot[only marks, mark=*]
    coordinates {(1.00,1.00) (1.05,0.712) (1.10,0.462) (1.20,0.137) (1.42,0.00075)};
\end{axis}
```
</details>

Each edge receives a weight from *each* endpoint's perspective. The edge is
labelled `"core"` if either endpoint considers it a primary bond:

> `crystal_graph_v4.py:1529-1537`
```python
    for edge in edges:
        src, tgt, eid = edge["source"], edge["target"], edge["id"]
        ws = round(ecn_ws[src].get(eid, 0.0), 6)
        wt = round(ecn_ws[tgt].get(eid, 0.0), 6)
        edge["ecn_weight_source"] = ws
        edge["ecn_weight_target"] = wt
        edge["coordination_sphere"] = (
            "core" if max(ws, wt) >= ecn_core_threshold else "extended"
        )
```

$$
\text{sphere}(e)=\begin{cases}\text{core}, & \max\big(w^{\text{ECoN}}_{s\to e},\,w^{\text{ECoN}}_{t\to e}\big)\ge 0.5\\ \text{extended}, & \text{otherwise}\end{cases}
$$

**Terms.**
- $w^{\text{ECoN}}_{s\to e}$: edge $e$'s ECoN weight computed among the bonds of its source atom $s$. $w^{\text{ECoN}}_{t\to e}$: the same among the bonds of its target $t$.
- **Core** means a primary (first-shell) bond. **Extended** means a weaker, longer contact.

**Origin.** **Project rule.** The 0.5 threshold separates the two bond
shells of a distorted octahedron (see the docstring at
`crystal_graph_v4.py:961-965`).

The `max` matters. Take cubic SrTiO₃ (a = 3.905 Å, values from an actual build
with `build_crystal_graph_from_structure`). O sees two Ti at 1.952 Å and four
Sr at 2.761 Å. From O's side the Sr–O bonds have weight 0.001, but from Sr's
side all twelve Sr–O bonds are equal and weigh 1.0. Sr–O is therefore `core`.
The node `ecn_value` (Σ of the node's own weights) is 6.0 for Ti, 12.0 for Sr
and 2.013 for O.

The module docstring also gives the reason for v4's change. The label is
derived from ECoN rather than from the raw Voronoi face fraction, "making it
invariant to differences in how the Voronoi distributes face area across
element pairs" (`crystal_graph_v4.py:44-47`).

**Shapes and operations**
```
bl_by_node[i]         : bond_length gathered by i's incident edge ids         → l (deg_i,)
_compute_econ_weights(l (deg_i,)):
  l_av⁽⁰⁾ = min(l)                                  (deg_i,) → scalar          min-reduce
  repeat ≤ 20×:
    w      = exp(1 − (l / l_av)⁶)                   (deg_i,) / scalar → (deg_i,)  scalar-broadcast divide, element-wise pow and exp
    l_av   = (l · w) / Σ w                          (deg_i,)·(deg_i,) → scalar    weighted mean (dot product, sum-reduce)
  return w                                          → (deg_i,)
ecn_values[i] = Σ_k w_k                             (deg_i,) → scalar ⇒ (N,)   sum-reduce
ecn_ws[i]     = {eid → w_k}                         Σ_i sizes = Σ deg_i = 2E
ecn_weight_source[e] = ecn_ws[src_e][e],  ecn_weight_target[e] = ecn_ws[tgt_e][e]   → (E,) each
coordination_sphere  = max(ws, wt) ≥ 0.5            (E,),(E,) → (E,) bool    element-wise max, threshold
```
ECoN is a per-node fixed-point iteration. The vector `l` is divided by a scalar
`l_av`, passed through an element-wise `exp(1 − x⁶)`, and then collapsed back
to a new scalar `l_av` by a weighted mean. Each edge id appears in exactly two
nodes' `(deg_i,)` vectors (`Σ deg_i = 2E`), so the `2E` per-node weights fill
exactly two `(E,)` columns, one from each endpoint.

---

## 12. Polyhedral edges: how polyhedra connect

A polyhedral edge links two atoms A and C that share one or more bonded
"bridge" atoms B. This replaces v3's separate triplet and
polyhedral-connection lists.

### 12.1 Enumerating A–B–C paths

For every middle atom, every unordered pair of its neighbours forms a path.
Each path is classified by role and grouped under a canonical (A, C, Δimage)
key:

> `crystal_graph_v4.py:1658-1671`
```python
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
```

For a bridge $m$ with outward bond vectors $\mathbf u_a,\mathbf u_b$ to two of
its neighbours (at image offsets $\mathbf t_a,\mathbf t_b$):

$$
\theta_{amb}=\arccos\!\left(\operatorname{clip}_{[-1,1]}\frac{\mathbf u_a\cdot\mathbf u_b}{\lVert\mathbf u_a\rVert\,\lVert\mathbf u_b\rVert}\right)\in[0^\circ,180^\circ],
\qquad
L_{amb}=\lVert\mathbf u_a\rVert+\lVert\mathbf u_b\rVert,
\qquad
\text{key}=(a,\,b,\,\mathbf t_b-\mathbf t_a)
$$

**Terms.**
- $m$: the **bridge** atom, bonded to both $a$ and $b$ (in Ti–O–Ti, the O).
- $\mathbf u_a,\mathbf u_b$: bond vectors from $m$ to $a$ and to $b$.
- $\theta_{amb}$: the **bridging angle** at $m$. It is 180° for a straight Ti–O–Ti link and smaller when the octahedra are tilted.
- $\operatorname{clip}_{[-1,1]}$: limits the value to $[-1,1]$, so rounding errors cannot make $\arccos$ undefined.
- $L_{amb}$: the path length $a\to m\to b$.
- $\mathbf t_b-\mathbf t_a$: the image offset from $a$ to $b$. Both offsets are measured from $m$'s cell, so their difference is the offset between $a$ and $b$.

**Origin.** The angle between two vectors via the dot product is standard
geometry. The M–X–M bridging angle is a classic structural descriptor for
perovskites and other framework oxides.

The image offset between A and C is `img_b − img_a`, because both images are
expressed relative to the bridge atom's cell (`crystal_graph_v4.py:1583`).

### 12.2 Sharing mode = number of bridges

Every path that shares a key is a different bridge between the same pair of
polyhedra. The number of bridges determines the sharing mode:

> `crystal_graph_v4.py:1683`
```python
    _MODE_LABELS: Dict[int, str] = {1: "corner", 2: "edge", 3: "face"}
```

$$
s_{ac}=\big|\{m : (a,c)\text{ bridged by } m\}\big|\in\mathbb Z_{\ge1},
\qquad
\text{mode}(s)=\begin{cases}\text{corner}, & s=1\\ \text{edge}, & s=2\\ \text{face}, & s=3\\ \text{multi}_s, & s>3\end{cases}
$$

$$
\bar\theta=\frac1s\sum_{m}\theta_{amc},\qquad
\sigma_\theta=\sqrt{\frac1s\sum_m(\theta_{amc}-\bar\theta)^2}\quad(\text{population std, }0\text{ if } s=1)
$$

**Terms.**
- $s_{ac}$: the number of distinct bridge atoms shared by $a$ and $c$, i.e. how many corners their polyhedra share. $\mathbb Z_{\ge1}$: positive integers.
- **Corner / edge / face sharing**: two coordination polyhedra (such as TiO₆ octahedra) share 1 vertex, 2 vertices (an edge), or 3 vertices (a face).
- $\bar\theta$, $\sigma_\theta$: the mean and the population standard deviation (dividing by $s$, not $s-1$) of the bridging angles.

**Origin.** Classifying polyhedral linkage as corner, edge or face sharing is
**Pauling's third rule** (*J. Am. Chem. Soc.* 51, 1010 (1929)). Sharing edges
and especially faces brings cations closer together and destabilises ionic
structures. Mean and standard deviation are elementary statistics.

```
   corner-sharing (1 bridge)    edge-sharing (2 bridges)    face-sharing (3 bridges)

      ◇───O───◇                    ◇═══O═══◇                   ◇≡≡≡O≡≡≡◇
      Ti      Ti                   │╲     ╱│                   │╲  O  ╱│
                                   Ti  ╳  Ti                   Ti  ─┼─  Ti
   e.g. TiO6–TiO6 in              │╱     ╲│                    │╱  O  ╲│
   perovskite, ∠Ti–O–Ti ≈ 180°     ◇═══O═══◇                   ◇≡≡≡≡≡≡≡◇
                                  e.g. rutile chains           e.g. hexagonal perovskites
```

The mode is computed twice. `shared_count_all` counts every bridge.
`shared_count_core` counts only bridges where both A–B and B–C are core bonds
(`crystal_graph_v4.py:1688`). Long extended contacts can therefore turn a true
corner share into an apparent "edge" share in `mode_all`, while `mode_core`
still reads "corner".

Each record also carries the sorted bridge angles and path lengths, their
mean and standard deviation, and the direct A→C distance
(`crystal_graph_v4.py:1689-1702`). The majority path type across the bridges
becomes the edge's `path_type` (`crystal_graph_v4.py:1704-1707`).

### 12.3 Octahedral tilt as torsion

For a *single-bridge* cation–anion–cation link (one corner share), the builder
measures how far the two polyhedra are rotated relative to each other about the
bridge. Each cation's other ligands are projected onto the plane perpendicular
to the M→A axis, and the smallest angle between the two projected sets is
returned:

> `crystal_graph_v4.py:1608-1632`
```python
        u = vec_mid_a / float(np.linalg.norm(vec_mid_a))

        def equatorial_dirs(vecs: List[np.ndarray]) -> List[np.ndarray]:
            dirs = []
            for v in vecs:
                ...
                perp = v - float(np.dot(v, u)) * u
                ...
        min_ang = 180.0
        for da in dirs_a:
            for db in dirs_b:
                cos_t = float(np.clip(np.dot(da, db), -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cos_t)))
                if ang < min_ang:
                    min_ang = ang
        return min_ang
```

With unit bridge axis $\hat{\mathbf u}=\mathbf u_{ma}/\lVert\mathbf u_{ma}\rVert$ and
ligand vectors $\mathbf x$ of cation $A$ (set $X_A$) and cation $B$ (set $X_B$),
bridge excluded:

$$
P(\mathbf x)=\frac{\mathbf x-(\mathbf x\cdot\hat{\mathbf u})\,\hat{\mathbf u}}{\big\lVert\mathbf x-(\mathbf x\cdot\hat{\mathbf u})\,\hat{\mathbf u}\big\rVert}
=\frac{(I-\hat{\mathbf u}\hat{\mathbf u}^{\!\top})\,\mathbf x}{\lVert(I-\hat{\mathbf u}\hat{\mathbf u}^{\!\top})\,\mathbf x\rVert}
$$

$$
\phi_{\text{torsion}}=\min_{\mathbf x\in X_A,\ \mathbf y\in X_B}\ \arccos\!\big(P(\mathbf x)\cdot P(\mathbf y)\big)\in[0^\circ,180^\circ]
$$

The projector $I-\hat{\mathbf u}\hat{\mathbf u}^{\!\top}$ removes the
component along the bridge. Because the minimum is taken over all ligand pairs,
symmetric polyhedra in practice give values in $[0^\circ,45^\circ]$ for
4-fold units and $[0^\circ,90^\circ]$ for 2-fold units.

**Terms.**
- $\hat{\mathbf u}$: the unit vector along the bridge (from the shared anion to cation $A$).
- $X_A, X_B$: the other ligand vectors of cations $A$ and $B$, i.e. bonds to their remaining anions, excluding the shared one.
- $I$: the 3×3 identity matrix. $\hat{\mathbf u}\hat{\mathbf u}^{\top}$: the 3×3 projector onto the bridge direction. $I-\hat{\mathbf u}\hat{\mathbf u}^{\top}$ keeps only the part perpendicular to the bridge.
- $P(\mathbf x)$: the projected ligand direction, normalised to unit length.
- $\phi_{\text{torsion}}$: the smallest rotation angle between any ligand of $A$ and any ligand of $B$, seen looking down the bridge.

**Origin.** Orthogonal projection is standard linear algebra. Octahedral
tilting in perovskites is a well-established concept (Glazer, *Acta Cryst.*
B28, 3384 (1972)). **This specific metric** (the minimum projected angle
between ligands) is **project-specific**. It is related to Glazer tilts but
is not Glazer's notation.

```
   looking down the Ti–O–Ti bridge axis

     untilted (0°)                   tilted (θ)
        ↑   ↑                          ↑   ↗
     ←  ●  →  ← A's and B's         ←  ●   B rotated by θ
        ↓   ↓    equatorial            ↓ ↙
                 ligands overlap
```

The bridge itself is excluded from each cation's ligand list
(`excl_a`, `excl_b` at `crystal_graph_v4.py:1717-1718`). `torsion_core_deg`
uses only core ligands and `torsion_all_deg` uses all of them. Both are `None`
when the link is not a single cation–anion–cation bridge.

### 12.4 Per-node sharing histograms

Each polyhedral edge adds a count to both endpoints' histograms, *even when
both endpoints are the same atom* (a self-image). The comment explains why:
without this, the same crystal would give a different histogram for its unit
cell than for a supercell:

> `crystal_graph_v4.py:1784-1789`
```python
        sharing_hists_all[na][key_all] += 1
        sharing_hists_all[nb][key_all] += 1
        if pedge["shared_count_core"] > 0:
            key_core = _MODE_LABELS.get(pedge["shared_count_core"], "other")
            sharing_hists_core[na][key_core] += 1
            sharing_hists_core[nb][key_core] += 1
```

$$
H_i[\mu]=\sum_{p\in\mathcal P}\Big(\mathbb 1[a_p=i]+\mathbb 1[c_p=i]\Big)\,\mathbb 1[\text{mode}(p)=\mu],
\qquad \mu\in\{\text{corner},\text{edge},\text{face},\text{other}\},
\qquad \sum_i\sum_\mu H_i[\mu]=2P
$$

(A self-image edge with $a_p=c_p=i$ adds 2 at $i$.)

**Terms.**
- $\mathcal P$: the set of polyhedral edges. $a_p,c_p$: the two endpoint atoms of polyhedral edge $p$.
- $\mu$: a sharing mode ("other" collects $s>3$).
- $H_i[\mu]$: how many polyhedral connections of type $\mu$ atom $i$ takes part in.
- $\mathbb 1[\cdot]$: indicator (1 if true, otherwise 0).

**Origin.** **Project descriptor.** Counting both endpoints, including
self-images, keeps the histogram the same whichever cell size is used (see the
comment at `crystal_graph_v4.py:1776-1783`).

**Shapes and operations**
```
poly_adj[m]     : deg_m × (nbr, t(3,), v(3,), is_core)     v points away from bridge m (± as in §10)
for each bridge m, each unordered pair (a, b) of its neighbours   → C(deg_m, 2) pairs  (upper triangle of deg_m × deg_m)
  cos θ         = (v_a · v_b) / (‖v_a‖ ‖v_b‖)            (3,)·(3,) → scalar   dot product over the 3-axis, divided by norms
  θ             = degrees(arccos(clip(cos θ, −1, 1)))    scalar
  path_len      = ‖v_a‖ + ‖v_b‖                          scalar
  key           = (a, b, n_b − n_a)                      offset difference (3,) − (3,) → (3,)   both offsets are relative to m's cell
Π = Σ_m C(deg_m, 2) paths  →  group-by key  →  P polyhedral edges,  Σ_p shared_count_all_p = Π
per polyhedral edge p (s = shared_count_all):
  angles_deg, path_lengths = sort(paths)                 → (s,) each
  mean, std                                              (s,) → scalar   reductions over bridges
  direct_distance = ‖(F[b] + Δn − F[a]) @ M‖             (3,)@(3,3) → (3,) → scalar   same map as §6
  path_type       = mode of the per-path labels          (s,) → label    majority vote
_corner_torsion(v_ma (3,), ligands_a (L_a,3), ligands_b (L_b,3)):
  u        = v_ma / ‖v_ma‖                               (3,)   unit bridge axis
  proj(V)  = V − (V u) ⊗ u                               (L,3)@(3,) → (L,), outer product with u → (L,3)
                                                        removes the component along the bridge
  normalise rows                                         (L_a,3), (L_b,3)
  cos      = proj_a @ proj_bᵀ                            (L_a,3)@(3,L_b) → (L_a,L_b)   all pairwise cosines
  torsion  = min over arccos(cos)                        (L_a,L_b) → scalar
sharing_hists_{all,core}[i][mode] += 1 at both endpoints  → (N,4) counts,  Σ all entries = 2P
```
Every quantity here comes from dot products and norms of 3-vectors that all
point away from the same bridge atom, so they share one origin. The torsion is
a projection onto the plane perpendicular to the bridge followed by a pairwise
cosine matrix. Contracting over the 3-axis is what turns two ligand sets of
different sizes, `L_a` and `L_b`, into one `(L_a, L_b)` matrix.

---

## 13. Node finalisation and baked-in physics

### 13.1 Counts, radii, nearest neighbours

Each node receives its edge counts, its ECoN sum, its histograms, and a
Shannon radius looked up at the *final* CN (`crystal_graph_v4.py:1864-1879`).

`nearest_neighbors` is independent of edge selection. It lists the 20 closest
contacts of any atom type from `per_center_all` and deliberately keeps
duplicate IDs at different images, which the GED walk-admission needs in
small primitive cells:

> `crystal_graph_v4.py:1816-1825`
```python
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
```

$$
\texttt{nearest\_neighbors}(i)=\big((j,\mathbf t)_{(1)},\dots,(j,\mathbf t)_{(\min(20,K_i))}\big),
\qquad d_{(1)}\le d_{(2)}\le\cdots,\quad (j,\mathbf t)\in\mathcal N(i)
$$

**Terms.** The subscript $(k)$ means "the $k$-th closest" (order-statistic
notation). $d_{(k)}$ is its distance. $K_i=|\mathcal N(i)|$ is the number of
contacts within 8 Å. The same atom $j$ can appear several times with
different $\mathbf t$.

**Origin.** A plain sorted nearest-neighbour list. The cut at 20 is a
**project choice**.

### 13.2 Two neighbour gathers with different role rules

The crystal-field and bond-valence features need different neighbour sets, so
each edge feeds two separate gathers:

> `crystal_graph_v4.py:1846-1862`
```python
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
            ...
            bvs_neighbors[src].append({"dist": d, "ligand": nodes[tgt]["element"],
                                       "ligand_oxi": nodes[tgt]["oxidation_state"]})
            bvs_neighbors[tgt].append({"dist": d, "ligand": nodes[src]["element"],
                                       "ligand_oxi": nodes[src]["oxidation_state"]})
```

$$
\mathcal L^{\text{CF}}_i=\big\{(\pm\mathbf v_e,\ w^{\text{ECoN}}_{i\to e}) : e\ni i,\ \rho_{\text{other}(e)}=\text{anion}\big\},
\qquad
\mathcal L^{\text{BVS}}_i=\big\{\ell_e : e\ni i,\ \rho_s\ne\rho_t\big\}
$$

**Terms.**
- $\mathcal L^{\text{CF}}_i$: the **ligands** of atom $i$ for the crystal-field calculation. A ligand is an anion bonded to the metal. Each one is given by its direction ($+\mathbf v_e$ if $i$ is the source, $-\mathbf v_e$ if $i$ is the target, so it always points away from $i$) and its ECoN weight seen from $i$.
- $\text{other}(e)$: the atom at the far end of edge $e$.
- $\mathcal L^{\text{BVS}}_i$: the lengths of $i$'s bonds to atoms of the opposite role.
- $\rho_s\ne\rho_t$: the two ends have different roles.

**Origin.** **Project gates.** In crystal-field theory only the anions
(ligands) create the electric field that splits a metal's d orbitals. The
calibration note at `crystal_graph_v4.py:1831-1836` describes what happened
without the gate. Bond valence is defined between cation–anion pairs.

```
                    ┌──────────── edge (src → tgt) ────────────┐
                    │                                          │
  CF gather   : only an ANION neighbour acts as a ligand;      │  vec points away from centre,
                metal–metal edges are ignored                  │  weighted by centre's own ECoN
  BVS gather  : any OPPOSITE-ROLE pair, in both directions     │  raw distance + ligand oxi
                (cation sums over anions, anion over cations)  │
                    └──────────────────────────────────────────┘
```

The comment block at `crystal_graph_v4.py:1831-1836` explains the anion gate
on the CF side. Without it, the MPtrj-magmom calibration showed the model
inventing local moments on intermetallic sites.

These gathers then feed the external modules:

> `crystal_graph_v4.py:1889-1903`
```python
        node["valence"] = site_valence_subshells(
            species_infos[idx], default_oxidation=node["oxidation_state"])
        node.update(site_cf_features(
            species_infos[idx], cf_neighbors[idx],
            default_oxidation=node["oxidation_state"]))
        ...
        _bvs = site_bvs_mixed(species_infos[idx], bvs_neighbors[idx],
                              default_oxidation=node["oxidation_state"],
                              center_role=ion_roles[idx])
        node["bvs"] = round(float(_bvs), 6)
        node["bvs_mismatch"] = round(float(_bvs - node["oxidation_state"]), 6)
```

$$
\mathbf n^{\text{val}}_i=\frac{\sum_s o_s\,(n_s,n_p,n_d,n_f)_s}{\sum_s o_s}\in\mathbb R_{\ge0}^4
\qquad(\text{vacancy entries skipped})
$$

$$
\text{BVS}_{i,s}=\sum_{e\in\mathcal L^{\text{BVS}}_i}\pm\exp\!\left(\frac{R_0-0.984\,\ell_e}{b}\right),
\qquad
\text{bvs}_i=\frac{\sum_s o_s\,\text{BVS}_{i,s}}{\sum_s o_s},
\qquad
\text{bvs\_mismatch}_i=\text{bvs}_i-q_i
$$

$R_0$ and $b$ are the bond-valence parameters for the (centre, ligand) pair.
The sign follows the centre's role, and bonds whose electronegativity
ordering contradicts the role contribute 0 (see `bond_valence.py`).

**Terms (valence vector).**
- $(n_s,n_p,n_d,n_f)$: the number of **valence electrons** in the s, p, d and f subshells of a species *after* its formal charge is removed. Ti⁴⁺ is $(0,0,0,0)$ (d⁰). O²⁻ is $(2,6,0,0)$, a filled 2s²2p⁶ shell. Fe³⁺ is $(0,0,5,0)$.
- $\mathbb R_{\ge0}^4$: four non-negative numbers. Vacancy entries are skipped because an empty site has no electrons.

**Origin.** Electron configurations and subshell filling (the Aufbau
principle, with the usual transition-metal exception that s electrons are lost
first on ionisation) are textbook atomic physics. Occupancy-averaging them is
the virtual-crystal idea of §2. The per-ion counts come from
`crystal_field_aom.py`.

**Terms (bond valence).**
- **Bond valence** $\exp\!\big((R_0-\ell)/b\big)$: the amount of charge (in valence units) carried by one bond. Short bonds carry more.
- $R_0$ (Å): the bond length that carries exactly 1 valence unit for that pair of elements.
- $b$ (Å): the softness constant. The code uses $b=0.31$ with the universal $R_0$ scheme, and $b=0.37$ for the per-valence Brown–Altermatt override rows (e.g. Cu²⁺).
- $0.984$: a project scale factor that corrects DFT bond lengths, which are slightly too long, before they enter the formula.
- $\pm$: positive for a cation centre and negative for an anion centre.
- $\text{BVS}_{i,s}$: the **bond-valence sum** of species $s$ at site $i$, i.e. the oxidation state "measured" from the bond lengths.
- $\text{bvs}_i$: the occupancy-weighted site value. $\text{bvs\_mismatch}_i$: its difference from the formal charge $q_i$. Non-zero values signal strain, doping or a wrong oxidation-state guess.

**Origin.** **Established method.**
- The ancestor is Pauling's electrostatic valence rule (1929).
- The exponential form and the $b=0.37$ parameters: Brown & Altermatt, *Acta Cryst.* B41, 244 (1985).
- The universal $R_0$ scheme: O'Keeffe & Brese, *J. Am. Chem. Soc.* 113, 3226 (1991), as implemented in pymatgen.
- The 0.984 scale factor and the role/electronegativity zeroing rule are **project calibrations**.

The CF block adds `cf_levels`, `cf_occ`, `cf_frontier_gap` and `cf_unpaired`
(see `crystal_field_aom.py`). The unstripped `species_infos` is passed on
purpose so that the `has_explicit_oxi` flag reaches those modules
(`crystal_graph_v4.py:1885-1888`). Because these features are computed at
build time, any change to `crystal_field_aom.py` or `bond_valence.py` requires
rebuilding the graph cache.

**Shapes and operations**
```
coordination_number[i] = Σ_e [i ∈ {src_e, tgt_e}]     scatter-add 1 per endpoint  → (N,)
cn_core / cn_extended  = same, masked by coordination_sphere                     → (N,) each, sum = CN
nearest_neighbors[i]   = sort per_center_all[i] by ‖cart_vec‖, take first 20     (K_i,) → (≤20,)   sort + truncate
cf_neighbors[i]        : rows {±cart_vec (3,), ecn weight seen from i, ligand, χ}  filter: neighbour role = anion
bvs_neighbors[i]       : rows {‖cart_vec‖, ligand, ligand_oxi}                     filter: roles differ
site_valence_subshells : Σ_s occ_s · [n_s,n_p,n_d,n_f]_s / Σ occ    (S_i,)·(S_i,4) → (4,)   weighted sum over species
site_cf_features       : AOM ligand-field model on cf_neighbors (see crystal_field_aom.py) → cf_levels (5,), cf_occ (5,), 2 scalars
site_bvs_mixed         : per species s: BVS_s = Σ_k exp((R0 − 0.984·d_k)/b)   (#bonds,) → scalar   element-wise exp, sum-reduce
                         site value = Σ_s occ_s · BVS_s / Σ occ             (S_i,) → scalar        weighted average
bvs_mismatch           = bvs − oxidation_state                             (N,) − (N,) → (N,)
```
The node features come from the same two contractions used throughout: a sum
over a node's incident bonds, then an occupancy-weighted average over its
species. The `(4,)` valence vector is a weighted sum of `(S_i, 4)` rows over
the species axis. In `cf_neighbors`, each vector is paired with the ECoN
weight from the same endpoint (`+vec` with `ecn_weight_source`, `−vec` with
`ecn_weight_target`), so every ligand row is seen from a single centre.

---

## 14. Higher-order geometry: angles and dihedrals

### 14.1 Angle triplets (3-body)

For every atom, every pair of its incident edges gives one triplet that stores
cos θ. The bond vector always points *away* from the centre: `+cart_vec` at
the source and `−cart_vec` at the target:

> `crystal_graph_v4.py:1934-1958`
```python
    for e in edges:
        v = np.asarray(e["cart_vec"], dtype=float)
        incident[e["source"]].append((e["id"], e["target"], v))
        incident[e["target"]].append((e["id"], e["source"], -v))
    ...
                cos_t = float(np.dot(va, vb) / (na * nb))
                cos_t = max(-1.0, min(1.0, cos_t))
                angle_triplets.append({
                    "center": int(center),
                    "edge_a": int(eid_a),
                    "edge_b": int(eid_b),
                    "cos_angle": round(cos_t, 6),
                })
```

$$
\mathbf u_{i\to e}=\begin{cases}+\mathbf v_e, & i=s_e\\ -\mathbf v_e, & i=t_e\end{cases},
\qquad
\cos\theta_{i;e,e'}=\operatorname{clip}_{[-1,1]}\frac{\mathbf u_{i\to e}\cdot\mathbf u_{i\to e'}}{\lVert\mathbf u_{i\to e}\rVert\,\lVert\mathbf u_{i\to e'}\rVert},
\qquad e<e'\ \text{(in incident order)},\quad T=\sum_i\binom{\deg_i}{2}
$$

**Terms.**
- $\mathbf u_{i\to e}$: edge $e$'s vector oriented to point away from atom $i$. $s_e,t_e$: the edge's source and target.
- $\theta_{i;e,e'}$: the **bond angle** at atom $i$ between edges $e$ and $e'$, such as the O–Ti–O angle (90° or 180° in an ideal octahedron).
- $\binom{\deg_i}{2}=\deg_i(\deg_i-1)/2$: the number of unordered pairs of bonds at $i$.
- $T$: the total number of triplets.

**Origin.** The bond angle from a dot product is standard geometry. Storing
three-body angle terms for a graph neural network follows established models
such as DimeNet (Gasteiger et al., 2020), ALIGNN (Choudhary & DeCost, 2021)
and M3GNet (Chen & Ong, 2022). Their use here (raw cosines, expanded
downstream) is a **project design**.

```
            edge_b
              ● 
             ╱
            ╱ θ        cos_angle = (va · vb) / |va||vb|
   center  ●───────● edge_a
```

Triplets refer to edge IDs, not node IDs. The consumer is expected to expand
cos θ in a radial basis and attach it to the two edges, so no line graph is
built here (`crystal_graph_v4.py:1923-1931`).

### 14.2 Dihedrals (4-body)

For each central bond j–k, the nearest `dihedral_neighbors_per_side` (3)
side-bonds at each end define two planes. The dihedral is the angle between
those planes:

> `crystal_graph_v4.py:1989-2003`
```python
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
                ...
                cos_d = float(np.dot(n1, n2) / (nn1 * nn2))
```

For central bond $\mathbf b_2=\mathbf v_{j\to k}$, side bonds
$\mathbf b_1=\mathbf v_{i\to j}$ and $\mathbf b_3=\mathbf v_{k\to l}$:

$$
\mathbf n_1=\mathbf b_1\times\mathbf b_2,\qquad
\mathbf n_2=\mathbf b_2\times\mathbf b_3,\qquad
\cos\varphi=\operatorname{clip}_{[-1,1]}\frac{\mathbf n_1\cdot\mathbf n_2}{\lVert\mathbf n_1\rVert\,\lVert\mathbf n_2\rVert}\in[-1,1]
$$

$$
\text{skip if }\ \lVert\mathbf n_1\rVert<10^{-9}\ \text{or}\ \lVert\mathbf n_2\rVert<10^{-9}\ (\text{collinear}),
\qquad
D\le\sum_{e}\min(3,\deg_{j}-1)\cdot\min(3,\deg_{k}-1)\le 9E
$$

**Terms.**
- $i\!-\!j\!-\!k\!-\!l$: a chain of four atoms joined by three bonds. $\mathbf b_1,\mathbf b_2,\mathbf b_3$: the bond vectors along the chain, head to tail.
- $\times$: the **cross product**. $\mathbf n_1$ is perpendicular to the plane through $i,j,k$, and $\mathbf n_2$ to the plane through $j,k,l$.
- $\varphi$: the **dihedral (torsion) angle**, the angle between those two planes, i.e. how much the chain twists about the central bond $j\!-\!k$.
- Only $\cos\varphi$ is stored, so the sense of the twist (clockwise or anticlockwise) is lost. The stored value corresponds to $\varphi\in[0^\circ,180^\circ]$.
- The "skip" rule drops chains where a side bond lies along the central bond, since then no plane is defined.
- $\deg_j-1$: the bonds at $j$ other than the central one. At most 3 nearest ones are used on each side.

**Origin.** The dihedral angle from two plane normals is the standard IUPAC
definition used throughout chemistry and molecular mechanics. The
nearest-3-per-side cap is a **project choice** to limit graph size.

```
        i                          l
         ╲  plane (i,j,k)         ╱   plane (j,k,l)
          ╲  n1 = b1 × b2        ╱    n2 = b2 × b3
           j ━━━━━━━━━━━━━━━━━━ k
                  b2 (central edge)

        cos_dihedral = n1·n2 / |n1||n2|
```

Degenerate cases are filtered by geometry (a zero-norm cross product), not by
node ID. The comment at `crystal_graph_v4.py:1969-1976` explains that filtering
by ID would wipe out every torsion in a monatomic cell. Dihedrals are stored
but not yet consumed by any model.

**Shapes and operations**
```
incident[i]   : deg_i × (eid, nbr, v)   v = +cart_vec at src, −cart_vec at tgt   (outward from i, as in §10)
angle triplets: every unordered pair (a, b) of rows in incident[i]  → C(deg_i, 2) pairs
  cos θ       = (v_a · v_b) / (‖v_a‖‖v_b‖)          (3,)·(3,) → scalar   dot product over the 3-axis
  T = Σ_i C(deg_i, 2)  →  (center, edge_a, edge_b) (T,3) ints + cos (T,)
dihedrals, per central edge e = (j → k), b2 = cart_vec_e (3,):
  side_j, side_k = other rows of incident[j], incident[k], sorted by ‖v‖, first 3   (deg−1,) → (≤3,)
  b1 = −v_i  (i → j)  (3,);   b3 = v_l  (k → l)  (3,)
  n1 = b1 × b2,  n2 = b2 × b3                       (3,)×(3,) → (3,)   cross product = normal of each plane
  cos φ = (n1 · n2) / (‖n1‖‖n2‖)                    (3,)·(3,) → scalar
  D ≤ Σ_e 3·3 = 9E  →  (central, edge_i, edge_l) (D,3) ints + cos (D,)
```
An angle is the cosine between two outward 3-vectors at one atom. A dihedral
is the cosine between the normals of two planes, and each normal is the cross
product of two consecutive bond vectors. `b1` is negated so that the chain
`b1 → b2 → b3` runs head to tail (i→j→k→l). Both tables store edge ids in
`[0, E)`, so a consumer can scatter `(T,)` or `(D,)` values onto the `(E, ·)`
edge tensors of §10 by those ids.

---

## 15. The output

The function returns one JSON-serialisable dict (`crystal_graph_v4.py:2011-2048`):

```
graph
├── metadata
│   ├── graph_schema_version      "v4.3"
│   ├── formula, spacegroup_{symbol,number}, num_sites, lattice_matrix
│   ├── edge_method               voronoi_v4_radical_econ | voronoi_v4_scipy_econ
│   ├── oxidation_state_source, ion_role_source
│   ├── all tuning params (thresholds, ratios, caps)
│   ├── non_shannon_crystal_radius_nodes[]
│   └── num_polyhedral_edges, num_angle_triplets, num_dihedrals
├── nodes[]                      one per site
│   ├── identity   id, element, species, species_vec, vacancy_fraction, is_disordered
│   ├── chemistry  oxidation_state, ion_role, chi_pauling, chi_allen
│   ├── position   frac_coords, cart_coords
│   ├── topology   coordination_number, cn_core, cn_extended, ecn_value,
│   │              sharing_mode_hist_all/core, nearest_neighbors[20]
│   ├── size       shannon_radius_angstrom, shannon_radius_source
│   └── physics    valence[4], cf_levels[5], cf_occ[5], cf_frontier_gap,
│                  cf_unpaired, bvs, bvs_mismatch
├── edges[]                      bonding (first-neighbour) edges
│   └── id, source, target, to_jimage, periodic, coordination_sphere,
│       bond_length, cart_vec, raw_neighbor_distance, bond_length_over_sum_radii,
│       delta_chi_{pauling,allen}, voronoi_weight_{source,target},
│       ecn_weight_{source,target}
├── polyhedral_edges[]           second-neighbour via shared bridges
│   └── node_a, node_b, to_jimage, path_type, shared_count_{all,core},
│       mode_{all,core}, angles_deg[], path_lengths[], mean/std stats,
│       direct_distance, torsion_{core,all}_deg
├── angle_triplets[]             {center, edge_a, edge_b, cos_angle}
└── dihedrals[]                  {central_edge, edge_i, edge_l, cos_dihedral}
```

Spacegroup detection is metadata only and can be turned off with
`compute_spacegroup=False`. The comment at `crystal_graph_v4.py:1905-1909`
notes that spglib can hang on off-equilibrium MPtrj frames.

**Shapes** (summary). Nothing new is computed here. The lists from §1–§14 are
placed into one dict, and each list's length is its leading dimension:
```
nodes      : scalars (N,), frac/cart_coords (N,3), valence (N,4), cf_levels/cf_occ (N,5),
             sharing hists (N,4), species_vec [N][S_i(+1)] ragged, nearest_neighbors [N][≤20]
edges      : index (2,E), to_jimage (E,3), cart_vec (E,3), scalars (E,)
polyhedral : index (2,P), to_jimage (P,3), scalars (P,), angles/path_lengths ragged [P][shared_count]
triplets   : (T,3) indices + (T,) cos         dihedrals : (D,3) indices + (D,) cos
```

---

## 16. Tuning knobs at a glance

$$
\begin{array}{|l|c|l|l|}
\hline
\textbf{Parameter} & \textbf{Default} & \textbf{Where it acts} & \textbf{Effect}\\
\hline
\texttt{max\_search\_radius} & 8.0\,\mathring{\mathrm A} & \S6 \text{ neighbour list} & \text{Outer bound on any contact}\\
\texttt{voronoi\_max\_neighbors} & 80 & \S7 & \text{Points fed to each local tessellation}\\
\texttt{extended\_weight\_threshold} & 0.005 & \S7 \text{ tentative CN, } \S8 \text{ G4} & \text{Minimum face fraction to count as a contact}\\
\texttt{max\_bond\_ratio} & 2.0 & \S8 \text{ G1} & d\le 2\,d^{\min}_i\\
\texttt{same\_role\_max\_bond\_ratio} & 1.15 & \S8 \text{ G2} & \text{Same-role distance gate}\\
\texttt{same\_role\_strong\_voronoi\_threshold} & 0.08 & \S8 \text{ G2} & \text{Rescue for metallic/Zintl same-role bonds}\\
\texttt{opposite\_role\_max\_bond\_ratio} & 1.2 & \S8 \text{ G3} & \text{Cation-anion reach vs like-charge spacing}\\
\texttt{hard\_cap} & 14 & \S9 & \text{Maximum edges per atom}\\
\texttt{ecn\_core\_threshold} & 0.5 & \S11 & \text{ECoN weight above which an edge is } \texttt{core}\\
\texttt{dihedral\_neighbors\_per\_side} & 3 & \S14.2 & \text{Side-bonds per end of each dihedral (0 = all)}\\
\texttt{legacy\_strict\_role\_filter} & \texttt{False} & \S6,\ \S8 & \text{Old cation} \leftrightarrow \text{anion-only mode}\\
\texttt{compute\_spacegroup} & \texttt{True} & \S15 & \text{Skip spglib for off-equilibrium frames}\\
\hline
\end{array}
$$

The CLI (`main`, `crystal_graph_v4.py:2064`) exposes a subset of these and
prints a per-node summary table:

```
python crystal_graph_v4.py path/to/file.cif [--output g.json] [--full]
```
