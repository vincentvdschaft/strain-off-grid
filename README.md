# strain-off-grid

Off-grid strain-rate estimation from ultrasound RF data.

Instead of beamforming to a pixel grid, the solver (`solve`) fits a set of point scatterers (positions, amplitudes, waveform) directly to the raw RF data of a few consecutive transmits, using JAX on the GPU. The motion of the fitted scatterers between transmits gives velocities, and from those the evaluation tools compute strain-rate maps and curves. The results are compared against a DAS + block-matching baseline and, for simulated phantoms, the ground truth.

The repo includes four experiments:

| Experiment | Data | Scripts |
|---|---|---|
| **Ring** | Simulated rotating/contracting ring phantom | [shell/ring/](shell/ring/) |
| **Ischemic** | Simulated cardiac (polygon) phantom with an ischemic region | [shell/ischemic/](shell/ischemic/) |
| **In vivo** | Apical 4-chamber cardiac acquisition | [shell/in-vivo/](shell/in-vivo/) |
| **Journal** | Both phantoms simulated with Field II, and in-vivo data from Open-H-RF | [shell/journal/](shell/journal/) |

## Requirements

- Linux with an NVIDIA GPU (JAX is installed with CUDA 13)
- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Installation

```bash
uv sync
```

This installs the package plus the local workspace libraries in [libs/](libs/):

| Library | Purpose |
|---|---|
| `zea` | Ultrasound data format (HDF5), beamforming and RF simulation |
| `imagelib` | `Image` class with physical extent, log compression and saving |
| `plotlib` | Matplotlib styles and figure layout helpers |
| `storepari` | Saving and reopening napari viewer states |
| `latextoolkit` | LaTeX table helpers |
| `ulmtools` | Prebuilt wheel ([libs/ulmtools-0.1.1-...whl](libs/)) |

The shell scripts call the command-line tools directly (`solve`, `evaluate_strain`, ...), so activate the environment first:

```bash
source .venv/bin/activate
```

Or put `uv run` in front of each command.

### Docker

```bash
docker build -t strain .
./shell/run-docker.sh            # interactive shell on the GPU with the most free memory
./shell/run-docker.sh solve ...  # or run a single command
```

[shell/run-docker.sh](shell/run-docker.sh) mounts the repo at `/workdir` and `~/data` at `/mnt/nvme/data`. It also reads an env file from `~/1-projects/channel_ulm/.env`; change that path if you don't have it.

The image is built from `uv.lock`, which is not committed. Run `uv lock` first on a fresh checkout.

#### Claude Code

[docker/claude/Dockerfile](docker/claude/Dockerfile) adds Claude Code to this image, so you can work on the repo from the Claude app:

```bash
./shell/claude-remote.sh build   # build both images
./shell/claude-remote.sh setup   # once: log in, answer the prompts, then Ctrl-C
./shell/claude-remote.sh start   # run in the background; open "strain-off-grid" in the app's Code tab
./shell/claude-remote.sh stop
```

The container can use all GPUs, but every command uses only one: the one with the least memory in use when the command starts. Put `CUDA_VISIBLE_DEVICES=2` in front of a command to choose one yourself, or start the container with `GPU=2` to allow only that GPU. The login is kept in the Docker volume `strain-claude-config`.

## Folder layout

```
config/       Solver settings (TOML)
source/       Input data: simulated and in-vivo RF files (zea HDF5)
out/          Everything the tools write: solutions, strain maps, figures, tables
shell/        End-to-end pipelines per experiment
src/strain_off_grid/
  cli/        Command-line tools (listed below)
  solver/     JAX forward model, initialization and optimizer
  phantoms/   Ring, polygon, chained-boxes and other moving phantoms
  strain/     Strain-rate maps and curves
libs/         Local workspace libraries
```

All tools use paths relative to the repo root, so run them from there.

## Quick start: run a full experiment

Each experiment has an `all.sh` that simulates the data, runs the solver over every frame and evaluates the result:

```bash
./shell/ring/all.sh
./shell/ischemic/all.sh
```

The steps can also be run one at a time:

```bash
./shell/ischemic/ischemic-simulate.sh            # -> source/simulated_phantom_ischemic.hdf5
./shell/ischemic/ischemic-sweep.sh ischemic_00   # -> out/sweep/ischemic_00/*.hdf5 (one solution per frame)
./shell/ischemic/ischemic-evaluate.sh            # -> strain maps and figure in out/ischemic/
```

The argument to the sweep script is the name of the output folder under `out/sweep/`. The evaluate scripts expect `ring_00` and `ischemic_00`.

### In vivo

The in-vivo data is not simulated; place the acquisition at `source/20251222_s3_a4ch_line_dw_0000.hdf5`. Then:

```bash
./shell/in-vivo/in-vivo-sweep.sh in_vivo_01   # -> out/sweep/in_vivo_01/frame-XXX/txAAA-BBB.hdf5
./shell/in-vivo/in-vivo-evaluate.sh           # -> out/strain_maps_invivo.hdf5
plot_in_vivo                                  # -> out/strain_rate_maps_in_vivo.png
```

`plot_in_vivo` also needs a beamformed background image at `source/beamformed_all.hdf5`, which you can make with `beamform`.

### Journal

```bash
./shell/journal/simulation.sh                # -> out/journal/{ring,ischemic}/
./shell/journal/in-vivo.sh gastrocnemius     # -> out/journal/open_h_rf/gastrocnemius/validation.json
./shell/journal/in-vivo.sh cardiac           # -> out/journal/open_h_rf/cardiac/validation.json
```

The in-vivo script downloads only the transmits it needs from [Open-H-RF](https://huggingface.co/datasets/nvidia/Open-H-RF), and needs `HF_TOKEN` in `.env`. Finished solutions are skipped, so an interrupted run can be restarted.

- **gastrocnemius**: calf muscle, one plane wave repeated at 500 Hz. References: the tracked muscle thickness and fascicle length, and the phase shift between transmits.
- **cardiac**: diverging waves, where a transmit repeats only at 33 Hz. The solver uses three transmits with different angles; the reference is speckle tracking between full frames.

## Command-line tools

Run any tool with `--help` for all options.

### `make_cardiac_phantom`

Builds the cardiac (polygon) phantom from hard-coded wall segments and saves it to `out/miccai_cardiac_phantom.hdf5`. Needed before simulating with `--phantom polygon`.

### `simulate_phantom`

Simulates RF data for a moving phantom with [field_jax](field_jax/), a port of Field II to JAX, and writes a zea HDF5 file.

```bash
simulate_phantom --phantom ring --n-tx 5 --n-frames 20 --scatterers 10000 \
    --prf 2000 --focal-type diverging --angle-delta-deg 0.0 \
    --out source/simulated_phantom_ring.hdf5
```

| Option | Meaning |
|---|---|
| `--phantom` | `ring`, `polygon`, `static` or `rectangle` |
| `--n-tx` | Transmits per frame |
| `--n-frames` | Number of frames |
| `--scatterers` | Number of scatterers |
| `--prf` | Pulse repetition frequency (Hz), i.e. time between transmits within a frame |
| `--focal-type` | `diverging`, `focused` or `planewave` |
| `--attenuation` | Attenuation in dB/cm/MHz (default 0.54) |

The ground-truth phantom is stored in the output file, which the evaluation tools use later.

### `solve`

Fits scatterers to the RF data of one frame and a set of transmits.

```bash
solve source/simulated_phantom_ring.hdf5 \
    --config config/cardiac.toml \
    --transmits 0-2 \
    --first-frame 0 \
    --solution-path out/solution.hdf5
```

| Option | Meaning |
|---|---|
| `path` | Input RF file. Overrides `input_file` in the config |
| `--config` | Solver config (default `config/cardiac.toml`) |
| `--transmits` | Transmits to use, e.g. `0-2`, `"0 1 2"` or `all` |
| `--first-frame` | Frame to solve |
| `--solution-path` | Where to save the result (default `out/solution.hdf5`) |

The solution file holds the fitted scatterer positions and amplitudes, a DAS image and the ground-truth phantom (when available). The shell scripts use 3 consecutive transmits per solve.

### `evaluate_strain`

Computes strain-rate maps for the simulated phantoms from a sweep of solutions, for the solver, the DAS + block-matching baseline and the ground truth.

```bash
evaluate_strain out/sweep/ring_00/* --direction 0 --no-show
```

| Option | Meaning |
|---|---|
| `paths` | Solution files, one per frame |
| `--direction` | `0` = along the phantom's principal axis, `1` = orthogonal to it |
| `--out` | Output folder (default `out/`) |
| `--no-show` | Don't open napari |

Writes `strain_maps_principal.hdf5` or `strain_maps_orthogonal.hdf5` and a `viewer_state.hdf5` to the output folder.

### `evaluate_strain_invivo`

Same idea for in-vivo data, where there is no phantom. It reads a sweep folder with `frame-XXX/tx*.hdf5` files and projects strain onto a fixed direction.

```bash
evaluate_strain_invivo out/sweep/in_vivo_01 --specific-frame 18 --specific-transmit 5 \
    --max-velocity 0.1 --min-intensity 0.0
```

Useful options: `--direction DX DZ`, `--average-transmits`, `--min-intensity`, `--max-velocity`, `--kernel-size`, `--mask-distance`. Writes `out/strain_maps_invivo.hdf5`.

### Plotting

| Tool | Input | Output |
|---|---|---|
| `plot_ring_strain_curves` | `out/ring/strain_maps_*.hdf5` | `out/ring/ring_curves.{png,pdf}` |
| `plot_ischemic_maps` | `out/ischemic/strain_maps_*.hdf5` | `out/ischemic/ischemic_maps.{png,pdf}` |
| `plot_in_vivo` | `out/strain_maps_invivo.hdf5`, `source/beamformed_all.hdf5` | `out/strain_rate_maps_in_vivo.png` |

The ring and ischemic plots also add their numbers to `table_results.json` in the same folder. Turn those into a LaTeX table with:

```bash
python -m strain_off_grid.cli.make_table out/ring/table_results.json out/ischemic/table_results.json   # -> out/table_results.tex
```

### `beamform`

DAS-beamforms a zea RF file into an image file.

```bash
beamform source/20251222_s3_a4ch_line_dw_0000.hdf5 source/beamformed_all.hdf5
```

## Configuration

Solver settings live in TOML files in [config/](config/): [cardiac.toml](config/cardiac.toml) for the simulations and [invivo.toml](config/invivo.toml) for in-vivo data. All fields and their defaults are in [SolverConfig](src/strain_off_grid/solver/datatypes/config.py). The most important ones:

| Field | Meaning |
|---|---|
| `target_region` | `[x_min, x_max, z_min, z_max]` in meters; only this region is fitted |
| `transmits` | Default transmits (overridden by `--transmits`) |
| `n_iterations_per_frame` | Optimizer iterations per stage |
| `learning_rate`, `batch_size`, `gradient_accumulation_steps` | Optimizer settings |
| `n_fbins` | Number of frequency bins used in the fit |
| `peak_detection_threshold`, `max_n_peaks`, `min_distance_between_peaks_wl` | How initial scatterers are picked from the DAS image |
| `f_number`, `das_dynamic_range` | DAS image used for initialization |
| `expected_velocity_range_wl_per_frame` | Expected motion range, in wavelengths per frame |
| `motion_smoothness_weight`, `motion_smoothness_radius` | Prior that lets neighboring scatterers follow a locally linear motion (weight 0 = off), and the size of the neighborhood in meters |
| `harmonic` | Model harmonic imaging |

## Viewing results

Most evaluation tools open napari at the end (skip with `--no-show`) and save the viewer as `viewer_state.hdf5`. Reopen it later, also from a remote machine:

```bash
loadrunshow out/viewer_state.hdf5
loadrunshow myserver:/path/to/repo/out/viewer_state.hdf5   # copies it over with scp first
```

## Notes

- JAX compilation is cached in `/tmp/jax_cache`, so the second run of `solve` starts faster.
- [shell/sync-libs.sh](shell/sync-libs.sh) copies the workspace libraries from their own repos into [libs/](libs/). It only works on the original author's machine.
