# auto_cure_hpc

**`auto_cure_hpc`** (`auto_cure.py`) is a zero-dependency Python package for staging and submitting iterative reactive molecular dynamics (MD) curing and adaptive high-temperature annealing cycles in LAMMPS (`fix bond/react`) on HPC clusters (**Slurm** or **PBS**).

This repository accompanies the manuscript:

> S. Pahi, C. R. Wick, and A.-S. Smith, *"Reaction Pathway Controls the Topology of a Polymer Network"*, *Macromolecules* (2026).

---

## How It Works

```mermaid
flowchart LR
    A["auto-cure run<br/>(login node, dry-run or --submit)"] --> B["Detect checkpoint (--resume)<br/>& render LAMMPS curing deck"]
    B --> C["Curing Job i (Slurm / PBS)<br/>503 K until 200 rxns or 2 ns<br/>→ write data.i + walltime"]
    C --> D{"Target cure reached?<br/>(--target-cure)"}
    D -- "Yes" --> Z["Write TARGET_REACHED<br/>& skip remaining jobs"]
    D -- "No" --> E{"Curing walltime<br/>> 3 h (10,800 s)?"}
    E -- "No (fast diffusion)" --> F["Standard Anneal (Job i+1)<br/>500 ps @ 800 K + 200 ps NPT @ 503 K"]
    E -- "Yes (diffusion-limited)" --> G["Extended Anneal (Job i+1)<br/>2 ns @ 800 K + 200 ps NPT @ 503 K"]
    F --> H["Write data.i+1<br/>→ trigger next curing cycle"]
    G --> H
```

## Key Features

- **Adaptive high-temperature annealing:** Automatically switches from standard (`500 ps` at `800 K`) to extended (`2 ns` at `800 K`) annealing when curing wall time exceeds `--anneal-threshold` (default `10,800 s` = 3 h).
- **Auto-resume (`--resume`):** Scans `data/data.*` (configurable via `--data-prefix`, default `data.`) to detect the latest valid checkpoint (even index $\to$ next step is curing; odd index $\to$ next step is annealing) and chains the remaining cycles automatically.
- **Target-cure early stop (`--target-cure`):** Runs a fast built-in N–H bond census (`auto-cure check-cure`) after each curing cycle; once $\chi \ge \chi_{\mathrm{target}}$ (e.g., `0.90`), writes a `TARGET_REACHED` marker so remaining queued jobs exit cleanly.
- **Scheduler safety:** Never executes LAMMPS directly. Defaults to `--dry-run` (stages all decks and batch scripts without submitting); `--submit` chains jobs strictly through `sbatch` or `qsub` with verified compute-allocation guards (`SLURM_JOB_ID` / `PBS_JOBID`).

## Installation

Requires Python $\ge 3.10$ (standard library only, no third-party dependencies):

```bash
git clone https://github.com/PULS-Labs/auto_cure_hpc.git
cd auto_cure_hpc
pip install -e .
```

## Quickstart

```bash
# Dry-run 15 cure+anneal cycles for the 3.1/2.8 protocol, stopping at 90% cure
auto-cure run \
  --cycles 15 \
  --tag 3p1_2p8_P1 \
  --r-primary 3.1 \
  --r-secondary 2.8 \
  --target-cure 0.90 \
  --scheduler slurm \
  --work-dir ./run_3p1_2p8_P1

# Resume automatically from the latest data/data.* checkpoint and submit
auto-cure run \
  --cycles 10 \
  --tag 3p1_2p8_P1 \
  --r-primary 3.1 \
  --r-secondary 2.8 \
  --target-cure 0.90 \
  --resume \
  --submit \
  --work-dir ./run_3p1_2p8_P1
```

You can also invoke the top-level wrapper directly (`python3 auto_cure.py run ...`). Uncured DGEBA/4,4'-DDS initial configurations (`data.0`) and force-field parameters follow our previously published dataset (<https://doi.org/10.5281/zenodo.5795936>).

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
