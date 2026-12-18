# Journal extension: status report

18 December 2026

## Summary

- The simulation now uses field_jax, an in-vivo validation on Open-H-RF is ready to run, and the mistakes listed below are fixed.
- There are no valid results on field_jax data yet. The full runs are in progress on another system.
- **Correction:** an earlier version of this report warned that both methods do much worse on field_jax data. That was wrong: the stopped run had used the old code by accident (see below).
- Open-H-RF has no cardiac data that repeats a transmit at a high rate. The best match is calf muscle data at 500 Hz.

## Results so far

### The stopped run is invalid

The 3 ring frames from the stopped run had a large error at location B (2.62 /s). The cause was not field_jax:

- `.venv` in this folder was copied from the older `strain-off-grid` project, and its `activate` script still points there. The run therefore used the old `simulate_phantom` and `solve`.
- The old `simulate_phantom` has other defaults: 200 scatterers instead of 10,000, 1 ms between transmits instead of 0.5 ms, and steps of 1° between transmits instead of 0°.
- The solver found only 84 to 124 starting points per frame, against about 460 in the conference solves. Only about 10 were left near B for the strain fit.
- Thinning the conference solves to 60 points gives the same failure, with the largest error at B (median 2.6 /s, against 0.5 /s with all points).

One frame simulated with the new code gives dense speckle and 554 starting points. Its accuracy has not been tested with a full solve.

The conference simulator and the solver used nearly the same model, so results on field_jax data may still be worse than in the conference paper.

### Conference solutions, scored again

Mean error over the full cycle in 1/s, conference → corrected evaluation.

| | CDT | Speckle tracking |
|---|---|---|
| Ring circumferential A | 0.07 → 0.08 | 0.19 → 0.22 |
| Ring circumferential B | 0.18 → 0.17 | 0.38 → 0.38 |
| Ring circumferential C | 0.14 → 0.15 | 0.31 → 0.31 |
| Ring radial A | 0.46 → 0.50 | 0.98 → 0.95 |
| Ring radial B | 0.13 → 0.14 | 1.27 → 1.30 |
| Ring radial C | 0.36 → 0.38 | 1.41 → 1.38 |
| Ischemic A | 0.01 → 0.01 | 0.06 → 0.06 |
| Ischemic B | 0.11 → 0.13 | 0.18 → 0.36 |

- The ring comparison is approximate: the published numbers came from solves with other settings than the stored sweep I scored, and I used a coarser map (0.5 mm instead of 0.2 mm).
- The ischemic strain is now measured along the wall. The conference code always used the vertical direction, and this explains most of the change at B.
- CDT stays ahead of speckle tracking everywhere in this table.
- **Radial strain in the ring does not work yet.** The true rate is only about 0.05 /s, so always predicting zero beats both methods.

## What I did

### 1. Simulation with field_jax

- `simulate_phantom` is rewritten around field_jax. The code is in `src/strain_off_grid/simulation/`.
- Attenuation matches theory within about 0.2 dB between 2.9 and 4.9 MHz. Point targets appear within 0.1 mm of their true position.
- The project now uses JAX with CUDA 13. The old lockfile is `uv.lock.before-field-jax.lock`.

### 2. In-vivo validation

| | Calf muscle | Cardiac |
|---|---|---|
| Subjects | 5, two recordings each | 12, three moments each |
| Transmit | Same plane wave at 500 Hz | Same wave repeats only at 33 Hz |
| Solver input | 3 transmits over 8 ms | 3 transmits with different angles over about 1 ms |
| Reference | Tracked muscle thickness; phase shift between transmits | Speckle tracking between full frames |
| Strength of evidence | Moderate | Weak |

- The phase reference recovers known simulated motion within about 3%. It uses the same channel data as the solver, so it is not fully independent.
- The tracked fascicle length is also compared, but it is too noisy to be the main reference.
- The calf muscle data is downloaded. One of the 36 cardiac windows is downloaded, and the script fetches the rest.
- Both pipelines ran end to end on one burst with very few iterations. That tests the code, not the accuracy.

### 3. Mistakes fixed

| Mistake | Effect |
|---|---|
| Simulator attenuation in the wrong unit | About 8.7 times too weak |
| Solver attenuation converted twice | Any value had no effect |
| Pulse delay multiplied by zero | Depth error of about 0.5 mm on field_jax data |
| Ground truth sampled at time 0 instead of the current time | Up to 48% of the points outside the ring |
| Ring edge brightness ignored the ring centre | Bright edges in the wrong place |
| Ischemic edge brightness failed silently | No bright edges |
| Curve smoothing padded with zeros | First and last points too low |
| Ischemic strain direction fixed to vertical | Not the strain along the wall |
| In-vivo frame 18 used the outline of frame 34 | Mean rate −4.2 instead of −1.2 /s for CDT, −23 instead of −3.5 /s for speckle tracking |
| In-vivo script could not read the timing in your older file format | Script stopped with an error |
| Transmit settings in the wrong order for several frames | Only affects solves with more than one frame |
| Evaluation and plot scripts overwrote each other and the MICCAI figures folder | Each experiment now has its own folder |

There are 12 regression tests in `tests/`, and all pass.

## Differences between the paper and the code

| | Paper | Code |
|---|---|---|
| Iterations per stage | 6000 | 7000 |
| Maximum ring rotation | 10° | 12° |
| Pulse | Gaussian | Hann, 3 cycles |
| Speckle tracking metric | Normalized cross-correlation | Squared differences |
| Speckle tracking search range | 42 × 42 | ±10 pixels |

I kept the code's speckle tracking settings, because those from the paper gave clearly larger errors for radial ring strain. The journal paper should describe what was used.

## Known problems, not fixed

- On this machine, `.venv` must be made again before running anything after `source .venv/bin/activate`. The files from the stopped run in `source/journal` and `out/journal/sweep/ring` must be removed, because the script skips files that exist.
- The local strain fit accepts 3 points that are almost on a line, which can give extreme values. Speckle tracking reached 953 /s on one cardiac burst. The in-vivo validation uses medians to limit this, but the simulation maps still use the original fit.
- The ground truth in the plots is smoothed like the estimates, which hides smoothing errors. `evaluate_strain` now also saves an unsmoothed version as `exact`, but the figures and tables do not use it yet.
- The solver config still has attenuation set to 0. The simulated data is gain-compensated at the centre frequency only.
- I expect the Docker image build to fail, because the `Dockerfile` does not copy `field_jax`.
- `ring-simulate.sh` and `ischemic-simulate.sh` overwrite the conference simulations in `source/`. Use the scripts in `shell/journal/` instead.

## Next steps

1. **Check that the other system uses the new code.** `which solve` should point to `strain-off-grid-journal/.venv`, and the log should show about 500 detected peaks per ring frame.
2. **Check `out/journal/ring/ring_curves.png`** when the simulations are done.
3. **Only then run the in-vivo validation:** `./shell/journal/in-vivo.sh gastrocnemius 2`, then `./shell/journal/in-vivo.sh cardiac` (about 3 GB of downloads).
4. **Bring back `out/journal`**, so that I can write the results report with figures.

### Decisions for you

- Is an elevation focus of 70 mm right for your probe? I assumed it.
- Is calf muscle acceptable as the main in-vivo validation? If the paper needs cardiac evidence, you would need your own recordings that repeat one transmit at a high rate.
- Should radial ring strain stay in the paper? A phantom with more wall thickening would test it better.
- Should the strain fit require more points? It would change the method as published.

Nothing is committed yet.
