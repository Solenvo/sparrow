"""Exercise the actual Bash recipes without allocating a GPU or downloading COCO."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="Linux training recipes")
@pytest.mark.parametrize(
    "recipe,epochs,params,archive,count",
    [
        ("distilled", [140, 20], 2_717_004, "sparrow-next-s2-max-ceiling-apache", 24),
        ("l2_hyper", [76, 52, 12], 13_674_092, "sparrow-l2-hyper-apache", 31),
        ("scratch", [160, 12], 2_789_372, None, None),
    ],
)
def test_training_recipe(tmp_path, monkeypatch, recipe, epochs, params, archive, count):
    monkeypatch.syspath_prepend(str(ROOT))
    from reproduce import select_swa_coco, train_coco_full

    script = ROOT / "reproduce" / f"reproduce_sparrow_{recipe}.sh"
    # Let Bash expand arrays, paths and defaults. Capture each argv as a NUL-delimited line.
    result = subprocess.run(
        ["bash", "-c", r"""python3() { printf '%s\0' "$@"; printf '\n'; }; source "$0" """, str(script)],
        cwd=tmp_path,
        env={k: v for k, v in os.environ.items() if k != "SPARROW_WORKERS"},
        capture_output=True,
        check=True,
    )
    commands = [line.decode().rstrip("\0").split("\0") for line in result.stdout.splitlines() if b"\0" in line]
    assert [cmd[1] for cmd in commands] == ["reproduce/train_coco_full.py"] * len(epochs) + ["reproduce/select_swa_coco.py"]
    stages = [train_coco_full.build_parser().parse_args(cmd[2:]) for cmd in commands[:-1]]
    selector = select_swa_coco.build_parser().parse_args(commands[-1][2:])
    assert selector.expected_deployed_params == params
    assert selector.stage_dir == Path(stages[-1].output)
    assert selector.scorer == "v4"
    assert [s.epochs for s in stages] == epochs
    assert all(s.resume_stage for s in stages)
    assert not stages[0].weights
    for previous, stage in zip(stages, stages[1:]):
        assert Path(stage.weights) == Path(previous.output) / "best.pt"
    for stage in stages:
        assert Path(stage.data) == selector.val2017_yaml == Path("data/coco-full/dataset.yaml")
        assert stage.homologous_teacher == ("sparrow-l1-historical" if recipe == "distilled" else "")
        if archive:
            assert archive not in Path(stage.output).parts
            path = ROOT / "runs" / archive / Path(stage.output).name / "run.json"
            recorded = json.loads(path.read_text(encoding="utf-8"))
            assert recorded["metadata"]["deployed_parameters"] == params
            for key, value in recorded["args"].items():
                # The retired external teacher is disabled. Its unused scalar default changed.
                if key in {"data", "output", "resume", "homologous_teacher", "distill_weight"}:
                    continue
                actual = getattr(stage, key)
                if key in {"weights", "init_slow_ema", "init_criterion"}:
                    assert Path(actual).parts[-2:] == Path(value).parts[-2:]
                else:
                    assert actual == value, (path, key, actual, value)
    if archive:
        assert selector.candidate_plan.parent == Path("runs") / archive
        plan = json.loads((ROOT / selector.candidate_plan).read_text(encoding="utf-8"))
        assert plan["deployed_parameters"] == params
        assert len({row["candidate"] for row in plan["candidates"]}) == count


def test_resume_stage_checks_the_teacher_before_reusing_weights(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from reproduce.train_coco_full import _resume_stage, build_parser

    args = build_parser().parse_args([
        "--resume-stage", "--output", str(tmp_path), "--homologous-teacher", "sparrow-l1-historical",
    ])
    assert not _resume_stage(args) and not args.resume
    (tmp_path / "run.json").write_text(json.dumps({"args": vars(args)}), encoding="utf-8")
    (tmp_path / "last_state.pt").touch()
    assert not _resume_stage(args) and Path(args.resume) == tmp_path / "last_state.pt"
    (tmp_path / "final.pt").touch()
    assert _resume_stage(args)
    args.homologous_teacher = "sparrow-l"
    with pytest.raises(ValueError, match="homologous_teacher"):
        _resume_stage(args)
