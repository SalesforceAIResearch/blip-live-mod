"""Check the documented entry points without downloading data or starting GPU jobs."""
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks import run


@pytest.mark.parametrize("benchmark, modules", [
    ("mm-probench", ["mm_probench", "score"]),
    ("streamgaze", ["streamgaze.run", "score"]),
    ("ovo-timing", ["video", "video", "score"]),
    ("pvqa-ego", ["video", "video"]),
    ("pvqa-web", ["video", "video"]),
])
def test_evaluation_stages(monkeypatch, tmp_path, benchmark, modules):
    commands = []
    monkeypatch.setenv("CHECKPOINT", str(tmp_path / "my model"))
    monkeypatch.setattr(sys, "argv", ["run", benchmark, "--data", str(tmp_path)])
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: commands.append(cmd))
    run.main()
    assert [cmd[2] for cmd in commands] == ["benchmarks." + m for m in modules]
    assert commands[0][commands[0].index("--checkpoint") + 1] == tmp_path / "my model"
    if benchmark.startswith("pvqa"):
        assert [cmd[4] for cmd in commands] == ["generate", "merge"]


def test_judge_uses_existing_predictions(monkeypatch, tmp_path):
    commands = []
    monkeypatch.delenv("CHECKPOINT", raising=False)
    monkeypatch.setattr(sys, "argv", ["run", "pvqa-web", "--data", str(tmp_path),
                                     "--output", str(tmp_path), "--judge"])
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: commands.append(cmd))
    with pytest.raises(SystemExit):
        run.main()
    assert not commands
    (tmp_path / "predictions.tsv").touch()
    run.main()
    judge, score = commands
    assert judge[4] == "judge"
    assert score[4] == tmp_path / "predictions_scores.json"


@pytest.mark.parametrize("script, stages", [
    ("training/media/prepare.py", ["all"]),
    ("training/run.py", ["prepare", "promm", "labels", "selector"]),
])
def test_training_preview_creates_no_files(tmp_path, script, stages):
    root = tmp_path / "my dataset"
    for stage in stages:
        command = [sys.executable, str(Path(script).resolve()), stage, "--data-root", str(root), "--dry-run"]
        if stage != "prepare":
            command.extend(["--gpus", "8"])
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
        assert str(root) in result.stdout
        assert not root.exists()
