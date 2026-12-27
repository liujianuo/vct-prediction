"""Text-level and behavioural tests for ``.github/workflows/metrics.yml``.

Covers task 167 D4: the trigger, permissions, job gate, timeout,
concurrency, step order and injection guard are checked as text (PyYAML
is not a dependency, matching ``tests/test_refresh_workflow.py``), and
the ``stage`` and ``guard`` bash bodies are extracted verbatim and run
against temporary local git repositories.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "metrics.yml"


def _load() -> str:
    """Read the metrics workflow file and return its text.

    Returns:
        The workflow file's full text.

    Raises:
        FileNotFoundError: If the workflow file does not exist.
    """
    return WORKFLOW.read_text(encoding="utf-8")


def _run_blocks(text: str) -> list[str]:
    """Return the content of every ``run:`` block, in file order.

    Args:
        text: The workflow file text.

    Returns:
        A list of run-block body strings.

    Raises:
        Nothing.
    """
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("run:"):
            indent = len(line) - len(stripped)
            content = []
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() == "":
                    content.append(nxt)
                    i += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if nxt_indent <= indent:
                    break
                content.append(nxt)
                i += 1
            blocks.append("\n".join(content))
        else:
            i += 1
    return blocks


def _step_blocks(text: str) -> list[str]:
    """Return each step block, in file order.

    Args:
        text: The workflow file text.

    Returns:
        A list of step-block strings, one per ``- name:`` item.

    Raises:
        Nothing.
    """
    lines = text.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith("- name:")
    ]
    blocks = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        blocks.append("\n".join(lines[start:end]))
    return blocks


def _step_block_by_id(text: str, step_id: str) -> str:
    """Return the step block for a given step id.

    Args:
        text: The workflow file text.
        step_id: The ``id:`` value to locate.

    Returns:
        The step-block string for that id.

    Raises:
        StopIteration: If no step carries that id.
    """
    return next(b for b in _step_blocks(text) if f"id: {step_id}" in b)


def _extract_body(step_id: str) -> str:
    """Extract and dedent a step's ``run:`` body.

    Args:
        step_id: The ``id:`` of the step whose run block to extract.

    Returns:
        The dedented bash body.

    Raises:
        StopIteration: If the step id is absent.
        IndexError: If the step has no ``run:`` block.
    """
    block = _step_block_by_id(_load(), step_id)
    return textwrap.dedent(_run_blocks(block)[0])


def _run_bash(body: str, cwd: Path, env: dict) -> subprocess.CompletedProcess:
    """Run a workflow bash body verbatim with ``bash -e -o pipefail``.

    Args:
        body: The bash script text.
        cwd: Working directory for the script.
        env: Environment for the script process.

    Returns:
        The completed subprocess.

    Raises:
        OSError: If bash cannot be started.
    """
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", body],
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _parse_outputs(text: str) -> dict[str, str]:
    """Parse a ``GITHUB_OUTPUT`` file's ``key=value`` lines.

    Args:
        text: The output file text.

    Returns:
        A mapping of key to value.

    Raises:
        Nothing.
    """
    outputs = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            outputs[key] = value
    return outputs


def _make_git_repo(root: Path, files: dict[str, str]) -> None:
    """Create a git repo with the given relative-path files committed.

    Args:
        root: Directory to initialise as the repository.
        files: Mapping of relative path to file text.

    Returns:
        Nothing.

    Raises:
        subprocess.CalledProcessError: If a git command fails.
    """
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-q"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(
        ["git", "add", "."],
        cwd=str(root),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"],
        cwd=str(root),
        check=True,
        capture_output=True,
    )


def _stage_env(
    tmp_path: Path, repo: Path, artifact: Path
) -> tuple[dict, Path, Path]:
    """Build the environment and output paths for a stage run.

    Args:
        tmp_path: Pytest temporary directory.
        repo: The working repository root.
        artifact: The fake downloaded artifact directory.

    Returns:
        A ``(env, output_path, summary_path)`` tuple.

    Raises:
        OSError: If the artifact directory cannot be created/copied.
    """
    runner_temp = tmp_path / "runner_temp"
    target = runner_temp / "world-eval-inputs"
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(artifact, target)
    output_path = tmp_path / "gh_output.txt"
    summary_path = tmp_path / "gh_summary.md"
    output_path.write_text("", encoding="utf-8")
    summary_path.write_text("", encoding="utf-8")
    env = dict(os.environ)
    env.update(
        {
            "RUNNER_TEMP": str(runner_temp),
            "DATASET_VERSION": "world",
            "GITHUB_OUTPUT": str(output_path),
            "GITHUB_STEP_SUMMARY": str(summary_path),
            "PYTHON": sys.executable,
            "PATH": str(Path(sys.executable).parent)
            + os.pathsep
            + env.get("PATH", ""),
        }
    )
    return env, output_path, summary_path


def _write_artifact(target: Path, files: dict[str, str]) -> Path:
    """Write a fake artifact directory with the given files.

    Args:
        target: Artifact directory to create.
        files: Mapping of filename to file text.

    Returns:
        The artifact directory path.

    Raises:
        OSError: If a file cannot be written.
    """
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    return target


# the workflow triggers only on Refresh workflow_run completed.
def test_trigger_is_only_workflow_run_on_refresh():
    text = _load()
    assert "workflow_run:" in text
    assert 'workflows: ["Refresh"]' in text
    assert "- completed" in text
    assert "\n  push:" not in text
    assert "\n  schedule:" not in text
    assert "\n  pull_request:" not in text
    assert "workflow_dispatch" not in text


# permissions are exactly contents: write and actions: read.
def test_permissions_exact():
    lines = _load().splitlines()
    block = []
    in_block = False
    for line in lines:
        if line.rstrip() == "permissions:":
            in_block = True
            continue
        if in_block:
            if line.strip() == "":
                continue
            if not line.startswith(" "):
                break
            block.append(line.strip())
    assert block == ["contents: write", "actions: read"]


# the job gates, timeout, warning-only policy and concurrency are pinned.
def test_job_settings():
    text = _load()
    assert "github.event.workflow_run.conclusion" not in text
    assert "github.event.workflow_run.head_branch == 'master'" in text
    assert (
        "!startsWith(github.event.workflow_run.display_title, "
        "'Refresh: cadence')" in text
    )
    assert "continue-on-error: true" in text
    assert "timeout-minutes: 180" in text
    assert "group: metrics-summary" in text
    assert "cancel-in-progress: false" in text
    assert "group: refresh-predictions" not in text


# find has no concurrency group and gates summarize on artifact presence.
def test_job_split_find_and_summarize():
    text = _load()
    assert "\n  find:\n" in text
    assert "\n  summarize:\n" in text
    find_start = text.index("\n  find:\n")
    sum_start = text.index("\n  summarize:\n")
    assert find_start < sum_start
    find_job = text[find_start:sum_start]
    summarize_job = text[sum_start:]
    assert "concurrency:" not in find_job
    assert "continue-on-error: true" in find_job
    assert "outputs:" in find_job
    assert "present: ${{ steps.find.outputs.present }}" in find_job
    assert "id: report-find-failure" in find_job
    assert "if: failure()" in find_job
    assert "::warning::world-eval-inputs artifact check failed" in find_job
    assert "GITHUB_STEP_SUMMARY" in find_job
    assert "needs: find" in summarize_job
    assert "if: needs.find.outputs.present == 'true'" in summarize_job
    assert "concurrency:" in summarize_job
    assert "group: metrics-summary" in summarize_job
    assert "continue-on-error: true" in summarize_job
    assert "timeout-minutes: 180" in summarize_job


# step ids appear in the intended order, and later steps are gated.
def test_step_id_order_and_gating():
    text = _load()
    ids = [
        "find",
        "report-find-failure",
        "checkout",
        "setup-python",
        "deps",
        "download",
        "stage",
        "trainset",
        "metrics",
        "guard",
        "commit",
        "report-failure",
    ]
    lines = text.splitlines()
    positions = {}
    for i, line in enumerate(lines):
        stripped = line.strip()
        for step_id in ids:
            if stripped == f"id: {step_id}":
                positions[step_id] = i
    assert set(positions) == set(ids)
    ordered = [positions[step_id] for step_id in ids]
    assert ordered == sorted(ordered)
    for step_id in (
        "checkout",
        "setup-python",
        "deps",
        "download",
        "stage",
    ):
        block = _step_block_by_id(text, step_id)
        assert "if: needs.find.outputs.present == 'true'" in block
    for step_id in ("trainset", "metrics", "guard", "commit"):
        block = _step_block_by_id(text, step_id)
        assert "needs.find.outputs.present == 'true'" in block
        assert "steps.stage.outputs.proceed == 'true'" in block
    for step_id in ("report-find-failure", "report-failure"):
        assert "if: failure()" in _step_block_by_id(text, step_id)


# find queries the artifact API and download takes the artifact by run id.
def test_artifact_api_and_download_step():
    text = _load()
    find = _step_block_by_id(text, "find")
    assert "GH_TOKEN:" in find
    assert "SOURCE_RUN_ID:" in find
    assert "actions/runs/$SOURCE_RUN_ID/artifacts" in find
    assert "world-eval-inputs" in find
    download = _step_block_by_id(text, "download")
    assert "uses: actions/download-artifact@v4" in download
    assert "name: world-eval-inputs" in download
    assert "path: ${{ runner.temp }}/world-eval-inputs" in download
    assert "run-id: ${{ github.event.workflow_run.id }}" in download
    assert "github-token: ${{ github.token }}" in download


# the pipeline invocation, python 3.10, commit staging and push loop.
def test_metrics_pipeline_and_commit_shape():
    text = _load()
    metrics = _step_block_by_id(text, "metrics")
    assert "timeout-minutes: 150" in metrics
    assert "PYTHON: python" in metrics
    assert "scripts/pipeline.sh metrics --all-region" in metrics
    assert "--version \"$DATASET_VERSION\"" in metrics
    assert 'python-version: "3.10"' in text
    commit = _step_block_by_id(text, "commit")
    assert 'git add "data/${DATASET_VERSION}/metrics_summary.json"' in commit
    assert commit.count("git add ") == 1
    assert "git pull --rebase origin master" in commit
    assert "git push origin HEAD:master" in commit
    assert "for attempt in 1 2 3; do" in commit
    assert "git rebase --abort" in commit
    assert "cmp -s" in commit
    assert commit.index("cmp -s") < commit.index("git push origin HEAD:master")
    assert "metrics: summary for ${model_version:0:12}" in commit
    assert "committed=false" in commit
    assert "committed=true" in commit
    fail = _step_block_by_id(text, "report-failure")
    assert "::warning::metrics summary regeneration failed" in fail


# no Actions interpolation or token reaches any run block.
def test_no_actions_interpolation_into_run_blocks():
    text = _load()
    for block in _run_blocks(text):
        assert "${{ github.event" not in block
        assert "${{ steps." not in block
        assert "${{ secrets." not in block
        assert "${{ github.token" not in block


# stage copies untracked inputs and proceeds when tracked files agree.
def test_stage_identical_tracked_and_untracked(tmp_path):
    repo = tmp_path / "repo"
    provenance = json.dumps({"git_sha": "new" * 10}) + "\n"
    summary = json.dumps({"model_version": "old" * 10}) + "\n"
    model = '{"model": 1}\n'
    _make_git_repo(
        repo,
        {
            "data/world/model_provenance.json": provenance,
            "data/world/metrics_summary.json": summary,
            "data/world/ordinal_logit_model.json": model,
        },
    )
    artifact = _write_artifact(
        tmp_path / "artifact",
        {
            "model_provenance.json": provenance,
            "metrics_summary.json": summary,
            "ordinal_logit_model.json": model,
            "extra_table.parquet": "untracked\n",
        },
    )
    env, output_path, _summary = _stage_env(tmp_path, repo, artifact)
    proc = _run_bash(_extract_body("stage"), repo, env)
    assert proc.returncode == 0, proc.stderr
    outputs = _parse_outputs(output_path.read_text(encoding="utf-8"))
    assert outputs == {
        "superseded": "false",
        "up_to_date": "false",
        "proceed": "true",
    }
    assert (repo / "data/world/extra_table.parquet").read_text(
        encoding="utf-8"
    ) == "untracked\n"


# a differing tracked model file marks the run superseded and stops copies.
def test_stage_superseded_when_tracked_model_differs(tmp_path):
    repo = tmp_path / "repo"
    provenance = json.dumps({"git_sha": "new" * 10}) + "\n"
    summary = json.dumps({"model_version": "old" * 10}) + "\n"
    model = '{"model": 1}\n'
    _make_git_repo(
        repo,
        {
            "data/world/model_provenance.json": provenance,
            "data/world/metrics_summary.json": summary,
            "data/world/ordinal_logit_model.json": model,
        },
    )
    artifact = _write_artifact(
        tmp_path / "artifact",
        {
            "model_provenance.json": provenance,
            "metrics_summary.json": summary,
            "ordinal_logit_model.json": '{"model": 2}\n',
            "z_after.parquet": "should not copy\n",
        },
    )
    env, output_path, _summary = _stage_env(tmp_path, repo, artifact)
    proc = _run_bash(_extract_body("stage"), repo, env)
    assert proc.returncode == 0, proc.stderr
    outputs = _parse_outputs(output_path.read_text(encoding="utf-8"))
    assert outputs["superseded"] == "true"
    assert outputs["proceed"] == "false"
    assert not (repo / "data/world/z_after.parquet").exists()


# a summary already matching provenance marks the re-run up to date.
def test_stage_up_to_date_when_summary_matches_provenance(tmp_path):
    repo = tmp_path / "repo"
    sha = "same" * 10
    provenance = json.dumps({"git_sha": sha}) + "\n"
    summary = json.dumps({"model_version": sha}) + "\n"
    model = '{"model": 1}\n'
    _make_git_repo(
        repo,
        {
            "data/world/model_provenance.json": provenance,
            "data/world/metrics_summary.json": summary,
            "data/world/ordinal_logit_model.json": model,
        },
    )
    artifact = _write_artifact(
        tmp_path / "artifact",
        {
            "model_provenance.json": provenance,
            "metrics_summary.json": json.dumps(
                {"model_version": "old" * 10}
            )
            + "\n",
            "ordinal_logit_model.json": model,
        },
    )
    env, output_path, _summary = _stage_env(tmp_path, repo, artifact)
    proc = _run_bash(_extract_body("stage"), repo, env)
    assert proc.returncode == 0, proc.stderr
    outputs = _parse_outputs(output_path.read_text(encoding="utf-8"))
    assert outputs["up_to_date"] == "true"
    assert outputs["proceed"] == "false"


def _guard_env(tmp_path: Path) -> dict:
    """Build the environment for a guard run.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        A copy of ``os.environ`` with ``DATASET_VERSION=world``.

    Raises:
        Nothing.
    """
    env = dict(os.environ)
    env["DATASET_VERSION"] = "world"
    return env


# guard passes when only metrics_summary.json is modified.
def test_guard_allows_only_metrics_summary(tmp_path):
    repo = tmp_path / "repo"
    _make_git_repo(
        repo,
        {
            "data/world/metrics_summary.json": "{}\n",
            "data/world/other.json": "{}\n",
        },
    )
    (repo / "data/world/metrics_summary.json").write_text(
        '{"new": 1}\n', encoding="utf-8"
    )
    proc = _run_bash(
        _extract_body("guard"), repo, _guard_env(tmp_path)
    )
    assert proc.returncode == 0, proc.stderr


# guard fails when any other tracked file is modified.
def test_guard_rejects_other_tracked_changes(tmp_path):
    repo = tmp_path / "repo"
    _make_git_repo(
        repo,
        {
            "data/world/metrics_summary.json": "{}\n",
            "data/world/other.json": "{}\n",
        },
    )
    (repo / "data/world/other.json").write_text(
        '{"changed": 1}\n', encoding="utf-8"
    )
    proc = _run_bash(
        _extract_body("guard"), repo, _guard_env(tmp_path)
    )
    assert proc.returncode != 0
