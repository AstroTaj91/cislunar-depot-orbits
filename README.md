# Cislunar propellant depot orbits: code and data

Code, results and verification files for the preprint:

> Sarin, T. (2026). *Screening Cislunar Propellant Depot Orbits Across the Full Periodic-Orbit Catalog: A Flat Logistics Floor, a Flyby Screening Bias, and a Real-Model Persistence Test.* Tempus Innovation Corp. Preprint, Zenodo. https://doi.org/10.5281/zenodo.24718318

Author: Taj Sarin, Tempus Innovation Corp.
Code licence: MIT (see `LICENSE`). Data, tables and figures: CC BY 4.0 (see `LICENSE-DATA.md`).

## What this does, in plain words

A fuel depot parked near the Moon has to sit on an orbit that tankers from Earth can reach cheaply, that landers can leave quickly for the surface, and that does not drift away. We took every Earth-Moon periodic orbit in the JPL catalog (272,008 orbits), screened them in the standard simplified model (the circular restricted three-body problem), costed the full tanker-and-lander supply chain for 461 representative orbits, and then re-tested the leaders in a high-fidelity model (JPL DE421 ephemeris plus a degree-3 lunar gravity field). The high-fidelity propagation was reproduced in NASA's open source GMAT (R2026a).

Main results: a nearly flat cost floor (4,759 to 4,836 m/s across all perilune classes); powered lunar flybys reshuffle family rankings by up to 19 places; the 9:2 NRHO is Pareto-optimal once perilunes below 300 km are excluded; axial L4/L5 orbits look about 100 m/s cheaper in the simple model but do not persist in the real one (period-doubling bifurcation near 1,040 km perilune), and holding them costs about 115 to 190 m/s per year against about 1 to 30 m/s per year for the NRHO.

## Getting the files

On Zenodo this folder is split into three zips to keep each under the upload size limit: `1_code_results` (code, tables, figures, GMAT kit, logs), `2_data_tanker_legs` and `3_data_other` (intermediate data files for `pipeline/`). Unzip all three into the same place; they rebuild one `cislunar-depot-orbits` folder. On GitHub everything is in the repo.

## Folder layout

| Folder | Contents |
|---|---|
| `pipeline/` | All analysis scripts plus the intermediate files needed to rerun later stages without redoing the slow ones. Run every script from inside this folder. |
| `pipeline/archive_failed_controllers/` | Four early station-keeping controllers (e2 to e5) that failed the NRHO benchmark. Kept for transparency; not used in the paper. |
| `results/` | Final tables: `final_scores.csv` (461 scored orbits), `axial_bifurcation.csv` (Floquet scan), audit and verification tables. |
| `figures/` | Figures 1 to 6 of the paper. |
| `gmat_kit/` | GMAT scripts, initial states, batch file and GMAT output reports for the independent check. |
| `logs/` | Run logs for the high-fidelity transition and maintenance runs (`maintenance_results.log` holds Table 5). |

## Requirements

Python 3.11 or newer (tested on 3.13). Install with:

```
pip install -r requirements.txt
```

`pull.sh` needs `curl` and internet access to the JPL Three-Body Periodic Orbits API.

## How to reproduce, step by step

All commands run from inside `pipeline/`.

1. **Download the catalog.** `bash pull.sh` saves 42 JSON files into `pipeline/data/` (about 57 MB). The raw catalog is not redistributed here; it belongs to JPL Solar System Dynamics.
2. **Build the catalog table.** `python s1_catalog.py` re-propagates every orbit, audits closure and writes `catalog.parquet`.
3. **Two-burn tanker and lander legs.** `python s2_transfers.py 12 0 main` (then `s2b_audit.py`, `s2c_third.py` for the denser and rotated grids). Slow: hours on a laptop. The resulting `legs_*.npz` files are included, so you can skip this.
4. **Rank and verify.** `python s3_rank.py main`, `python s4_verify.py main`, `python s4b_polish.py main`.
5. **Powered-flyby tanker legs.** `python s5_flyby.py`, `python s7_all.py`, `python s7_verify_fb.py`, then `python s8_merge.py`, `python s10_slow.py`, `python s11_bound.py`. Slow; `fb_*.npz` outputs are included.
6. **Cadence and synchronisation.** `python s6_sync.py`, `python s6b_struct.py`.
7. **Final scoring.** `python s12_final.py`, `python s16_robust.py` (twin return legs for L4/L5 families), `python s14_pareto.py`, `python s9_law.py`.
8. **Axial L4 detail.** `python s17_axial.py`, `python s18_wait.py`, `python s19_efold.py`.
9. **Independent checks.** `python s15_audit.py` (closure and stability with SciPy's integrator).
10. **Figures 1 to 5.** `python s13_figs.py`.
11. **High-fidelity model.** `python e0_check.py` checks the model (Earth-Moon distance range, librations). `python e1_transition.py <id> <days> <patches_per_rev>` runs the multiple-shooting persistence test. Example for the NRHO: `python e1_transition.py 64788 85 6`.
12. **Maintenance cost (Table 5).** `python e6_run.py <id> <days> <mu> <maxit>`. Example: `python e6_run.py 64788 120 0.01 40` (mu sets how tightly the orbit is held to its nominal shape: smaller is looser). Results are written as `mindv_*.npz` and RESULT lines in the log.

Orbit IDs used in the paper: NRHO 9:2 = 64788; axial L4 #6838 = 18533; #6799 = 18494; #6713 = 18408.

## Independent check in GMAT

See `gmat_kit/README.md`. The high-fidelity coasting arcs were reproduced in NASA's open source GMAT (R2026a, DE421 ephemeris, LP165P lunar gravity truncated to 3x3, Prince-Dormand 7(8) integrator). This is a reproduction in an independent tool, not a verification by NASA.

## Trust levels

- T2 (full model): catalog screen, flat floor, flyby bias, Pareto and cadence results.
- T3 (independently reproduced): high-fidelity force model and persistence test (GMAT).
- Maintenance costs are benchmarked against published NRHO budgets but have not yet been replayed as burn sequences in GMAT.

## AI assistance

This work was carried out with substantial help from Claude (Anthropic), which wrote and ran the analysis code under the author's direction. The author chose the research questions, reviewed the results and is responsible for the content.

## Credit

Periodic-orbit initial conditions: JPL Solar System Dynamics Three-Body Periodic Orbits catalog (https://ssd.jpl.nasa.gov/tools/periodic_orbits.html). Ephemeris: JPL DE421 via the `jplephem` and `de421` packages. Prior work is cited in the paper.
