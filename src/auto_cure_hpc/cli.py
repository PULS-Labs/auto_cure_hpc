"""Command-line interface for auto_cure_hpc."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from auto_cure_hpc import __version__
from auto_cure_hpc.workflow import (
    CureConfig,
    compute_cure_fraction,
    generate_anneal_input,
    stage_or_submit_workflow,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="auto-cure",
        description="Automated iterative LAMMPS curing and adaptive annealing workflow (Slurm/PBS).",
    )
    parser.add_argument("--version", action="version", version=f"auto_cure_hpc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Stage (or --submit) dependency-chained curing and annealing jobs.")
    p_run.add_argument("--cycles", type=int, required=True, help="Number of cure+anneal cycles.")
    p_run.add_argument("--tag", type=str, required=True, help="Run identifier tag (e.g., 3p1_2p8_P1).")
    p_run.add_argument("--work-dir", type=Path, default=Path("."), help="Working directory (data/, scripts/, logs/).")
    p_run.add_argument("--template-dir", type=Path, default=None, help="Optional custom LAMMPS template directory.")
    p_run.add_argument("--map-dir", type=Path, default=None, help="Optional custom fix bond/react map directory.")
    p_run.add_argument("--r-primary", type=float, default=2.8, help="Primary-amine cutoff in Angstrom (default: 2.8).")
    p_run.add_argument("--r-secondary", type=float, default=2.8, help="Secondary-amine cutoff in Angstrom (default: 2.8).")
    p_run.add_argument("--target-reactions", type=int, default=200, help="Reactions per curing cycle (default: 200).")
    p_run.add_argument("--max-steps", type=int, default=2_000_000, help="Max MD steps per curing cycle (default: 2000000).")
    p_run.add_argument("--target-cure", type=float, default=None, help="Stop subsequent jobs once cure fraction reaches this value (e.g. 0.90).")
    p_run.add_argument("--amine-n-type", type=int, default=8, help="LAMMPS atom type for amine nitrogen (default: 8).")
    p_run.add_argument("--amine-h-type", type=int, default=9, help="LAMMPS atom type for amine hydrogen (default: 9).")
    p_run.add_argument("--initial-nh", type=int, default=4000, help="Initial N-H bond count at 0% cure (default: 4000).")
    p_run.add_argument("--anneal-threshold", type=int, default=10_800, help="Curing walltime (s) above which extended 2 ns anneal is used.")
    p_run.add_argument("--data-prefix", type=str, default="data.", help="Checkpoint filename prefix (default: 'data.', producing data.0, data.1, ...).")
    p_run.add_argument("--start-iteration", type=int, default=1, help="Starting odd iteration index (ignored when --resume is set).")
    p_run.add_argument("--resume", action="store_true", help="Auto-detect latest data/<data-prefix><k> checkpoint and resume.")
    p_run.add_argument("--scheduler", choices=("slurm", "pbs"), default="slurm", help="HPC scheduler (default: slurm).")
    p_run.add_argument("--partition", type=str, default="singlenode", help="Slurm partition.")
    p_run.add_argument("--nodes", type=int, default=1, help="Compute nodes per job.")
    p_run.add_argument("--ntasks-per-node", type=int, default=72, help="MPI ranks per node.")
    p_run.add_argument("--mem", type=str, default="64G", help="Memory per node (PBS).")
    p_run.add_argument("--omp-threads", type=int, default=1, help="OMP_NUM_THREADS.")
    p_run.add_argument("--walltime", type=str, default="23:00:00", help="Wall-time limit per job.")
    p_run.add_argument("--modules", type=str, default="", help="Space-separated HPC modules to load.")
    p_run.add_argument("--lammps-cmd", type=str, default="lmp", help="LAMMPS executable path or command.")
    p_run.add_argument("--mpi-launcher", type=str, default="", help="Optional custom MPI launcher override.")
    p_run.add_argument("--email", type=str, default=None, help="Optional email for scheduler notifications.")
    p_run.add_argument("--submit", action="store_true", help="Submit jobs via sbatch/qsub (default: dry-run).")

    p_ann = sub.add_parser("render-anneal", help="Render a single annealing input deck from a template.")
    p_ann.add_argument("--template", type=Path, required=True)
    p_ann.add_argument("--iteration", type=int, required=True)
    p_ann.add_argument("--script-dir", type=Path, required=True)
    p_ann.add_argument("--data-dir", type=Path, required=True)
    p_ann.add_argument("--data-prefix", type=str, default="data.")
    p_ann.add_argument("--tag", type=str, required=True)

    p_chk = sub.add_parser("check-cure", help="Compute cure fraction from a LAMMPS data checkpoint.")
    p_chk.add_argument("data_file", type=Path)
    p_chk.add_argument("--target-cure", type=float, default=None)
    p_chk.add_argument("--amine-n-type", type=int, default=8)
    p_chk.add_argument("--amine-h-type", type=int, default=9)
    p_chk.add_argument("--initial-nh", type=int, default=4000)
    p_chk.add_argument("--marker", type=Path, default=None, help="Write marker file if cure >= --target-cure.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "render-anneal":
        out = generate_anneal_input(
            args.iteration,
            template_path=args.template,
            script_dir=args.script_dir,
            data_dir=args.data_dir,
            tag=args.tag,
            data_prefix=args.data_prefix,
        )
        print(f"Rendered annealing input: {out}")
        return 0

    if args.command == "check-cure":
        cure, nh = compute_cure_fraction(
            args.data_file,
            amine_n_type=args.amine_n_type,
            amine_h_type=args.amine_h_type,
            initial_nh=args.initial_nh,
        )
        print(f"{args.data_file.name}: cure={cure:.6f} ({cure * 100:.2f}%), nh={nh}")
        if args.target_cure is not None and cure >= args.target_cure and args.marker is not None:
            args.marker.write_text(f"{args.data_file.name} cure={cure:.6f} nh={nh}\n", encoding="utf-8")
            print(f"Target cure {args.target_cure:.4f} reached; wrote {args.marker}")
        return 0

    cfg = CureConfig(
        num_cycles=args.cycles,
        tag=args.tag,
        r_primary=args.r_primary,
        r_secondary=args.r_secondary,
        target_reactions=args.target_reactions,
        max_steps=args.max_steps,
        target_cure=args.target_cure,
        amine_n_type=args.amine_n_type,
        amine_h_type=args.amine_h_type,
        initial_nh=args.initial_nh,
        anneal_walltime_threshold_s=args.anneal_threshold,
        data_prefix=args.data_prefix,
        start_iteration=args.start_iteration,
        resume=args.resume,
        scheduler=args.scheduler,
        nodes=args.nodes,
        ntasks_per_node=args.ntasks_per_node,
        mem=args.mem,
        omp_threads=args.omp_threads,
        walltime=args.walltime,
        partition=args.partition,
        modules=args.modules,
        lammps_cmd=args.lammps_cmd,
        mpi_launcher=args.mpi_launcher,
        email=args.email,
    )
    manifest = stage_or_submit_workflow(
        cfg,
        work_dir=args.work_dir.resolve(),
        template_dir=args.template_dir.resolve() if args.template_dir else None,
        map_dir=args.map_dir.resolve() if args.map_dir else None,
        dry_run=not args.submit,
    )
    mode = "Submitted" if args.submit else "Staged (dry-run)"
    print(f"{mode} {len(manifest)} batch jobs for tag '{cfg.tag}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
