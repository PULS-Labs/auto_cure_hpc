"""Unit tests for auto_cure_hpc (bundled templates, --resume, --target-cure, Slurm/PBS)."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from auto_cure_hpc import (
    CureConfig,
    compute_cure_fraction,
    detect_latest_checkpoint,
    stage_or_submit_workflow,
)
from auto_cure_hpc.cli import main as cli_main


def test_dry_run_slurm_and_pbs_with_target_cure(tmp_path: Path) -> None:
    for sched, ext in (("slurm", "slurm"), ("pbs", "pbs")):
        wdir = tmp_path / f"work_{sched}"
        cfg = CureConfig(
            num_cycles=2,
            tag="3p1_2p8_P1",
            r_primary=3.1,
            r_secondary=2.8,
            target_cure=0.90,
            scheduler=sched,
        )
        manifest = stage_or_submit_workflow(cfg, work_dir=wdir, dry_run=True)
        assert len(manifest) == 4
        c1 = (wdir / "scripts/curing_1_3p1_2p8_P1.in").read_text()
        assert "react reaction1 all 1 0 3.1 " in c1
        assert "react reaction2 all 1 0 2.8 " in c1
        b1 = (wdir / f"scripts/submit_curing_1_3p1_2p8_P1.{ext}").read_text()
        assert "TARGET_REACHED_3p1_2p8_P1" in b1
        assert "check-cure" in b1


def test_resume_from_even_and_odd_checkpoints(tmp_path: Path) -> None:
    wdir = tmp_path / "resume_even"
    ddir = wdir / "data"
    ddir.mkdir(parents=True)
    (ddir / "data.dih_0").write_text("init\n")
    (ddir / "data.dih_6").write_text("ckpt6\n")
    assert detect_latest_checkpoint(ddir) == (6, "curing")
    m_even = stage_or_submit_workflow(CureConfig(num_cycles=1, tag="t", resume=True), work_dir=wdir, dry_run=True)
    assert [(x["stage"], x["iteration"]) for x in m_even] == [("curing", "7"), ("annealing", "8")]

    (ddir / "data.dih_7").write_text("ckpt7\n")
    assert detect_latest_checkpoint(ddir) == (7, "annealing")
    m_odd = stage_or_submit_workflow(CureConfig(num_cycles=1, tag="t", resume=True), work_dir=wdir, dry_run=True)
    assert [(x["stage"], x["iteration"]) for x in m_odd] == [("annealing", "8"), ("curing", "9"), ("annealing", "10")]


def test_compute_cure_and_marker_cli(tmp_path: Path) -> None:
    data = tmp_path / "data.dih_1"
    data.write_text(
        "4 atoms\n2 bonds\n\nAtoms\n"
        "1 1 8 0.0 0.0 0.0 0.0\n"
        "2 1 9 0.0 1.0 0.0 0.0\n"
        "3 1 8 0.0 2.0 0.0 0.0\n"
        "4 1 1 0.0 3.0 0.0 0.0\n\n"
        "Bonds\n"
        "1 1 1 2\n"
        "2 2 3 4\n",
        encoding="utf-8",
    )
    cure, nh = compute_cure_fraction(data, amine_n_type=8, amine_h_type=9, initial_nh=10)
    assert nh == 1 and abs(cure - 0.90) < 1e-12

    marker = tmp_path / "TARGET_REACHED"
    rc = cli_main([
        "check-cure", str(data), "--target-cure", "0.90", "--initial-nh", "10", "--marker", str(marker)
    ])
    assert rc == 0 and marker.is_file()
