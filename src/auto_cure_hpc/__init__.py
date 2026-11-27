"""auto_cure_hpc: Automated iterative LAMMPS curing and adaptive annealing for HPC."""

from auto_cure_hpc.workflow import (
    CureConfig,
    compute_cure_fraction,
    detect_latest_checkpoint,
    generate_anneal_input,
    generate_curing_input,
    stage_or_submit_workflow,
)

__all__ = [
    "CureConfig",
    "compute_cure_fraction",
    "detect_latest_checkpoint",
    "generate_anneal_input",
    "generate_curing_input",
    "stage_or_submit_workflow",
]

__version__ = "1.0.0"
