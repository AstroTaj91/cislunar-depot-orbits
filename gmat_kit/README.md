# GMAT kit: independent check of depot orbit persistence

These files reproduce the paper's high-fidelity coasting arcs in NASA's open source General Mission Analysis Tool (GMAT R2026a). This is a reproduction in an independent tool, not a verification by NASA.

## Files

- `initial_states_MoonMJ2000Eq.csv`: start states for five orbits (Moon-centred, J2000 equator axes, km and km/s, epoch 2027-01-01 00:00 TDB, TDBModJulian 31406.5). Each was converged as a four-revolution coasting arc in the Python model (`pipeline/e1_transition.py`).
- `persist_<orbit>.script`: one GMAT script per orbit. Each coasts the orbit for 12 revolutions with the DE421 ephemeris, Earth and Sun point masses, the LP165P lunar gravity field truncated to degree and order 3, and the Prince-Dormand 7(8) integrator. It reports the epoch and distance from the Moon's centre at every perilune and apolune.
- `run_persist.bat`: Windows batch file that runs all five scripts with `GmatConsole.exe`. Edit the two paths at the top to match your GMAT install and this folder.
- `depot_<orbit>.txt`: the GMAT reports from our run. `log_<orbit>.txt`: console logs.

## How to rerun

1. Install GMAT R2026a.
2. Either open each `persist_*.script` in the GMAT GUI and press Run, or edit and double-click `run_persist.bat`.
3. Compare the perilune and apolune distances in the new `depot_*.txt` reports with ours, and with the Python model's arcs.

## What to expect

The NRHO and the L2 halo keep a steady perilune distance for many revolutions. The axial L4 members hold their shape for about three to four revolutions and then drift, matching the paper's persistence test (Section 3.7). Agreement with the Python model is at the kilometre level over the converged arcs.
