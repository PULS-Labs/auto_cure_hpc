"""Core workflow logic for auto_cure_hpc: templates, checkpoints, cure census, and batch scripts."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
import re
import subprocess
from typing import Literal


def default_template_dir() -> Path:
    """Return the path to the bundled LAMMPS templates directory."""

    return Path(str(resources.files("auto_cure_hpc").joinpath("templates")))


@dataclass(frozen=True, slots=True)
class CureConfig:
    """Configuration for an iterative cure-and-anneal workflow."""

    num_cycles: int
    tag: str
    r_primary: float = 2.8
    r_secondary: float = 2.8
    target_reactions: int = 200
    max_steps: int = 2_000_000
    target_cure: float | None = None
    amine_n_type: int = 8
    amine_h_type: int = 9
    initial_nh: int = 4000
    anneal_walltime_threshold_s: int = 10_800
    data_prefix: str = "data."
    start_iteration: int = 1
    resume: bool = False
    scheduler: str = "slurm"
    nodes: int = 1
    ntasks_per_node: int = 72
    mem: str = "64G"
    omp_threads: int = 1
    walltime: str = "23:00:00"
    partition: str = "singlenode"
    modules: str = ""
    lammps_cmd: str = "lmp"
    mpi_launcher: str = ""
    email: str | None = None


def detect_latest_checkpoint(
    data_dir: Path,
    *,
    data_prefix: str = "data.",
) -> tuple[int, Literal["curing", "annealing"]]:
    """Scan ``data_dir`` for non-empty ``<data_prefix><k>`` checkpoints (default ``data.<k>``).

    Returns ``(latest_k, next_stage)`` where even ``k`` means the next step is
    curing (iteration ``k + 1``) and odd ``k`` means the next step is annealing
    (iteration ``k + 1``).
    """

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found for --resume: {data_dir}")
    pattern = re.compile(rf"^{re.escape(data_prefix)}(\d+)$")
    indices: list[int] = []
    for entry in data_dir.iterdir():
        if not entry.is_file() or entry.stat().st_size == 0:
            continue
        match = pattern.match(entry.name)
        if match:
            indices.append(int(match.group(1)))
    if not indices:
        raise FileNotFoundError(f"No non-empty {data_prefix}<k> checkpoints found in {data_dir}")
    latest = max(indices)
    next_stage: Literal["curing", "annealing"] = "curing" if (latest % 2 == 0) else "annealing"
    return latest, next_stage


def compute_cure_fraction(
    data_file: Path,
    *,
    amine_n_type: int = 8,
    amine_h_type: int = 9,
    initial_nh: int = 4000,
) -> tuple[float, int]:
    """Compute cure fraction ``(initial_nh - nh) / initial_nh`` from a LAMMPS data file.

    Returns ``(cure_fraction, nh_count)`` using only the Python standard library.
    """

    if not data_file.is_file():
        raise FileNotFoundError(f"LAMMPS data file not found: {data_file}")

    atom_types: dict[int, int] = {}
    nh_count = 0
    section: str | None = None
    sections = {
        "Atoms", "Bonds", "Angles", "Dihedrals", "Impropers",
        "Masses", "Velocities", "Pair Coeffs", "Bond Coeffs",
        "Angle Coeffs", "Dihedral Coeffs", "Improper Coeffs",
    }

    with data_file.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            two = " ".join(parts[:2]) if len(parts) >= 2 else ""
            if line in sections or two in sections:
                section = line if line in sections else two
                continue
            if section == "Atoms" and len(parts) >= 3:
                atom_types[int(parts[0])] = int(parts[2])
            elif section == "Bonds" and len(parts) >= 4:
                t1 = atom_types.get(int(parts[2]))
                t2 = atom_types.get(int(parts[3]))
                if (t1 == amine_n_type and t2 == amine_h_type) or (
                    t1 == amine_h_type and t2 == amine_n_type
                ):
                    nh_count += 1

    cure = (initial_nh - nh_count) / float(initial_nh)
    return cure, nh_count


def render_template(template_path: Path, substitutions: dict[str, str]) -> str:
    """Render a LAMMPS input template using explicit ``${key}`` placeholders."""

    if not template_path.is_file():
        raise FileNotFoundError(f"Template not found: {template_path}")
    text = template_path.read_text(encoding="utf-8")
    for key, value in substitutions.items():
        text = text.replace(f"${{{key}}}", str(value))
    return text


def generate_curing_input(
    iteration: int,
    *,
    template_dir: Path,
    script_dir: Path,
    data_dir: Path,
    map_dir: Path,
    cfg: CureConfig,
) -> Path:
    """Write a single LAMMPS curing input deck for ``iteration`` (reads ``i-1``, writes ``i``)."""

    rendered = render_template(
        template_dir / "in.curing.template",
        {
            "i": str(iteration - 1),
            "i+1": str(iteration),
            "data_dir": str(data_dir),
            "data_prefix": cfg.data_prefix,
            "map_dir": str(map_dir),
            "r_primary": f"{cfg.r_primary:g}",
            "r_secondary": f"{cfg.r_secondary:g}",
            "target_reactions": str(cfg.target_reactions),
            "max_steps": str(cfg.max_steps),
        },
    )
    out_path = script_dir / f"curing_{iteration}_{cfg.tag}.in"
    out_path.write_text(rendered, encoding="utf-8")
    return out_path


def generate_anneal_input(
    iteration: int,
    *,
    template_path: Path,
    script_dir: Path,
    data_dir: Path,
    tag: str,
    data_prefix: str = "data.",
) -> Path:
    """Write a single LAMMPS annealing input deck for ``iteration`` (reads ``i-1``, writes ``i``)."""

    rendered = render_template(
        template_path,
        {
            "i": str(iteration - 1),
            "i+1": str(iteration),
            "data_dir": str(data_dir),
            "data_prefix": data_prefix,
        },
    )
    out_path = script_dir / f"anneal_{iteration}_{tag}.in"
    out_path.write_text(rendered, encoding="utf-8")
    return out_path


def _scheduler_header(job_name: str, cfg: CureConfig) -> str:
    if cfg.scheduler == "slurm":
        lines = [
            "#!/bin/bash -l",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --partition={cfg.partition}",
            f"#SBATCH --nodes={cfg.nodes}",
            f"#SBATCH --ntasks-per-node={cfg.ntasks_per_node}",
            f"#SBATCH --time={cfg.walltime}",
            "#SBATCH --export=NONE",
        ]
        if cfg.email:
            lines.extend(["#SBATCH --mail-type=END,FAIL", f"#SBATCH --mail-user={cfg.email}"])
        lines.extend([
            "set -euo pipefail",
            ': "${SLURM_JOB_ID:?Must run inside a Slurm compute allocation}"',
            "unset SLURM_EXPORT_ENV",
        ])
        return "\n".join(lines)

    if cfg.scheduler == "pbs":
        lines = [
            "#!/bin/bash -l",
            f"#PBS -N {job_name}",
            f"#PBS -l select={cfg.nodes}:ncpus={cfg.ntasks_per_node}:mpiprocs={cfg.ntasks_per_node}:mem={cfg.mem}",
            f"#PBS -l walltime={cfg.walltime}",
            "#PBS -j oe",
        ]
        if cfg.email:
            lines.extend(["#PBS -m abe", f"#PBS -M {cfg.email}"])
        lines.extend([
            "set -euo pipefail",
            ': "${PBS_JOBID:?Must run inside a PBS compute allocation}"',
            'cd "$PBS_O_WORKDIR"',
        ])
        return "\n".join(lines)

    raise ValueError(f"Unsupported scheduler: {cfg.scheduler!r} (expected 'slurm' or 'pbs')")


def _module_block(cfg: CureConfig) -> str:
    if not cfg.modules.strip():
        return ""
    return f"set +u\nmodule load {cfg.modules.strip()}\nset -u"


def _mpi_cmd(cfg: CureConfig) -> str:
    total_ranks = cfg.nodes * cfg.ntasks_per_node
    if cfg.mpi_launcher:
        return f"{cfg.mpi_launcher} {cfg.lammps_cmd}"
    if cfg.scheduler == "slurm":
        return f"srun --nodes={cfg.nodes} --ntasks={total_ranks} {cfg.lammps_cmd}"
    return f"mpiexec -n {total_ranks} {cfg.lammps_cmd}"


def write_curing_batch_script(
    iteration: int,
    *,
    curing_input: Path,
    walltime_file: Path,
    target_marker: Path,
    script_dir: Path,
    data_dir: Path,
    log_dir: Path,
    cfg: CureConfig,
) -> Path:
    """Write a Slurm or PBS batch script for one curing cycle."""

    job_name = f"curing_{iteration}_{cfg.tag}"
    ext = "slurm" if cfg.scheduler == "slurm" else "pbs"
    log_file = log_dir / f"log.{job_name}"
    out_data = data_dir / f"{cfg.data_prefix}{iteration}"

    guard_block = ""
    check_block = ""
    if cfg.target_cure is not None:
        guard_block = (
            f'if [ -f "{target_marker}" ]; then\n'
            f'    echo "Target cure already reached ({target_marker}); skipping curing cycle {iteration}."\n'
            f"    exit 0\n"
            f"fi\n"
        )
        check_block = (
            f'python3 -m auto_cure_hpc.cli check-cure "{out_data}" '
            f"--target-cure {cfg.target_cure:g} "
            f"--amine-n-type {cfg.amine_n_type} "
            f"--amine-h-type {cfg.amine_h_type} "
            f"--initial-nh {cfg.initial_nh} "
            f'--marker "{target_marker}"\n'
        )

    body = f"""{_scheduler_header(job_name, cfg)}

{guard_block}{_module_block(cfg)}
export OMP_NUM_THREADS={cfg.omp_threads}

start_time=$(date +%s)
{_mpi_cmd(cfg)} -in "{curing_input}" > "{log_file}" 2>&1
end_time=$(date +%s)

elapsed=$((end_time - start_time))
echo "$elapsed" > "{walltime_file}"
echo "Curing cycle {iteration} completed in ${{elapsed}} s"
{check_block}"""
    out_path = script_dir / f"submit_{job_name}.{ext}"
    out_path.write_text(body, encoding="utf-8")
    return out_path


def write_anneal_batch_script(
    curing_iteration: int,
    *,
    walltime_file: Path,
    target_marker: Path,
    template_dir: Path,
    script_dir: Path,
    data_dir: Path,
    log_dir: Path,
    cfg: CureConfig,
) -> Path:
    """Write a Slurm or PBS batch script that adaptively selects short vs. long annealing."""

    anneal_iter = curing_iteration + 1
    job_name = f"anneal_{anneal_iter}_{cfg.tag}"
    ext = "slurm" if cfg.scheduler == "slurm" else "pbs"
    log_file = log_dir / f"log.{job_name}"
    short_tpl = template_dir / "in.anneal_short.template"
    long_tpl = template_dir / "in.anneal_long.template"
    anneal_in = script_dir / f"anneal_{anneal_iter}_{cfg.tag}.in"

    guard_block = ""
    if cfg.target_cure is not None:
        guard_block = (
            f'if [ -f "{target_marker}" ]; then\n'
            f'    echo "Target cure already reached ({target_marker}); skipping anneal cycle {anneal_iter}."\n'
            f"    exit 0\n"
            f"fi\n"
        )

    body = f"""{_scheduler_header(job_name, cfg)}

{guard_block}{_module_block(cfg)}
export OMP_NUM_THREADS={cfg.omp_threads}

if [ ! -f "{walltime_file}" ]; then
    echo "Warning: missing wall-time record {walltime_file}; defaulting to standard 500 ps anneal" >&2
    actual_walltime=0
else
    actual_walltime=$(cat "{walltime_file}")
fi

if [ "$actual_walltime" -gt {cfg.anneal_walltime_threshold_s} ]; then
    template="{long_tpl}"
    echo "Curing took ${{actual_walltime}} s (> {cfg.anneal_walltime_threshold_s} s): using extended 2 ns 800 K anneal"
else
    template="{short_tpl}"
    echo "Curing took ${{actual_walltime}} s: using standard 500 ps 800 K anneal"
fi

python3 -m auto_cure_hpc.cli render-anneal \\
    --template "$template" \\
    --iteration {anneal_iter} \\
    --script-dir "{script_dir}" \\
    --data-dir "{data_dir}" \\
    --data-prefix "{cfg.data_prefix}" \\
    --tag "{cfg.tag}"

{_mpi_cmd(cfg)} -in "{anneal_in}" > "{log_file}" 2>&1
echo "Anneal cycle {anneal_iter} completed"
"""
    out_path = script_dir / f"submit_{job_name}.{ext}"
    out_path.write_text(body, encoding="utf-8")
    return out_path


def _submit_batch_script(script_path: Path, scheduler: str, dependency_id: str | None) -> str:
    if scheduler == "slurm":
        cmd = ["sbatch", "--parsable"]
        if dependency_id:
            cmd.append(f"--dependency=afterok:{dependency_id}")
        cmd.append(str(script_path))
    else:
        cmd = ["qsub"]
        if dependency_id:
            cmd.extend(["-W", f"depend=afterok:{dependency_id}"])
        cmd.append(str(script_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Submission failed ({' '.join(cmd)}): {proc.stderr.strip()}")
    return proc.stdout.strip().split(";")[0].split(".")[0]


def stage_or_submit_workflow(
    cfg: CureConfig,
    *,
    work_dir: Path,
    template_dir: Path | None = None,
    map_dir: Path | None = None,
    dry_run: bool = True,
) -> list[dict[str, str]]:
    """Generate all curing/annealing inputs and batch scripts, optionally submitting them."""

    resolved_tpl_dir = template_dir if template_dir is not None else default_template_dir()
    script_dir = work_dir / "scripts"
    data_dir = work_dir / "data"
    log_dir = work_dir / "logs"
    for d in (script_dir, data_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    resolved_map_dir = map_dir if map_dir is not None else (resolved_tpl_dir / "bondreact_mapfiles")
    target_marker = script_dir / f"TARGET_REACHED_{cfg.tag}"
    manifest: list[dict[str, str]] = []
    prev_job_id: str | None = None

    start_iter = cfg.start_iteration
    if cfg.resume:
        latest_k, next_stage = detect_latest_checkpoint(data_dir, data_prefix=cfg.data_prefix)
        if next_stage == "annealing":
            # Finish the pending annealing step for odd checkpoint latest_k before starting full cycles
            walltime_file = script_dir / f"walltime_curing_{latest_k}_{cfg.tag}.txt"
            anneal_batch = write_anneal_batch_script(
                latest_k,
                walltime_file=walltime_file,
                target_marker=target_marker,
                template_dir=resolved_tpl_dir,
                script_dir=script_dir,
                data_dir=data_dir,
                log_dir=log_dir,
                cfg=cfg,
            )
            prev_job_id = (
                f"dryrun_anneal_{latest_k + 1}"
                if dry_run
                else _submit_batch_script(anneal_batch, cfg.scheduler, prev_job_id)
            )
            manifest.append({
                "stage": "annealing",
                "iteration": str(latest_k + 1),
                "batch_script": str(anneal_batch),
                "job_id": prev_job_id,
            })
            start_iter = latest_k + 2
        else:
            start_iter = latest_k + 1

    for i in range(start_iter, start_iter + cfg.num_cycles * 2, 2):
        curing_in = generate_curing_input(
            i,
            template_dir=resolved_tpl_dir,
            script_dir=script_dir,
            data_dir=data_dir,
            map_dir=resolved_map_dir,
            cfg=cfg,
        )
        walltime_file = script_dir / f"walltime_curing_{i}_{cfg.tag}.txt"
        curing_batch = write_curing_batch_script(
            i,
            curing_input=curing_in,
            walltime_file=walltime_file,
            target_marker=target_marker,
            script_dir=script_dir,
            data_dir=data_dir,
            log_dir=log_dir,
            cfg=cfg,
        )
        prev_job_id = (
            f"dryrun_curing_{i}"
            if dry_run
            else _submit_batch_script(curing_batch, cfg.scheduler, prev_job_id)
        )
        manifest.append({
            "stage": "curing",
            "iteration": str(i),
            "batch_script": str(curing_batch),
            "job_id": prev_job_id,
        })

        anneal_batch = write_anneal_batch_script(
            i,
            walltime_file=walltime_file,
            target_marker=target_marker,
            template_dir=resolved_tpl_dir,
            script_dir=script_dir,
            data_dir=data_dir,
            log_dir=log_dir,
            cfg=cfg,
        )
        prev_job_id = (
            f"dryrun_anneal_{i + 1}"
            if dry_run
            else _submit_batch_script(anneal_batch, cfg.scheduler, prev_job_id)
        )
        manifest.append({
            "stage": "annealing",
            "iteration": str(i + 1),
            "batch_script": str(anneal_batch),
            "job_id": prev_job_id,
        })

    return manifest
