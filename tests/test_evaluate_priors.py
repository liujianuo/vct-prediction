"""Tests for prior-aware scoring in the evaluation drivers (task 167).

Covers the D2 wiring: the temperature factory's keyword-only
``initial_ratings`` forwarding, :func:`drivers.evaluate.harness_map_model_fn`
forwarding only a non-empty mapping on the model-form path, and
:func:`drivers.evaluate.main` computing the M55c2 in-corpus cold-start
priors only for the model-form ``ordinal_logit_temperature`` run and
recording the ``cold_start_priors`` provenance block.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from drivers import cold_start_priors, evaluate, train_model_form


def _write_sidecar(version_dir: Path, name: str = "m48_sep_wide") -> None:
    """Write a valid ``model_form.json`` sidecar into a version directory.

    Args:
        version_dir: The version directory to create/populate.
        name: The ``model_form.name`` value to record.

    Returns:
        Nothing.

    Raises:
        OSError: If the directory or file cannot be written.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / "model_form.json").write_text(
        json.dumps(
            train_model_form.model_form_artifact(name),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_stub_artifacts(version_dir: Path) -> None:
    """Write placeholder ordinal and temperature JSON files.

    Args:
        version_dir: The version directory to write into.

    Returns:
        Nothing.

    Raises:
        OSError: If a file cannot be written.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
    ):
        (version_dir / name).write_text("{}\n", encoding="utf-8")


def _patch_factory_loaders(monkeypatch) -> None:
    """Stub the factory's artifact loaders and ``_model_form_model_fn``.

    Args:
        monkeypatch: pytest's monkeypatch fixture.

    Returns:
        Nothing.

    Raises:
        Nothing.
    """
    stub = SimpleNamespace(thresholds=np.array([0.0, 1.0]))
    monkeypatch.setattr(
        evaluate.ordinal_logit, "from_dict", lambda raw: stub
    )
    monkeypatch.setattr(
        evaluate.temperature_scaling, "from_dict", lambda raw: stub
    )
    monkeypatch.setattr(
        evaluate,
        "load_player_map_stats_table",
        lambda output_dir, version: "PMS",
    )


# the model-form branch forwards initial_ratings (and no kwarg is None).
def test_factory_forwards_initial_ratings_on_model_form_branch(
    tmp_path, monkeypatch
):
    version_dir = tmp_path / "vtest"
    _write_sidecar(version_dir)
    _write_stub_artifacts(version_dir)
    _patch_factory_loaders(monkeypatch)
    captured = []
    sentinel_fn = object()

    def fake_model_form_fn(*args, **kwargs):
        """Record the factory call and return a sentinel.

        Args:
            *args: Positional model-form arguments.
            **kwargs: Keyword arguments (``initial_ratings`` expected).

        Returns:
            A sentinel object standing in for the closure.

        Raises:
            Nothing.
        """
        captured.append(kwargs)
        return sentinel_fn

    monkeypatch.setattr(
        evaluate, "_model_form_model_fn", fake_model_form_fn
    )
    mapping = {"A": 1600.0}
    got = evaluate._ordinal_logit_temperature_factory(
        tmp_path, "vtest", initial_ratings=mapping
    )
    assert got is sentinel_fn
    assert captured[-1] == {"initial_ratings": mapping}
    evaluate._ordinal_logit_temperature_factory(tmp_path, "vtest")
    assert captured[-1] == {"initial_ratings": None}


# the raw 13-feature branch ignores initial_ratings (even malformed).
def test_factory_ignores_initial_ratings_on_raw_branch(
    tmp_path, monkeypatch
):
    version_dir = tmp_path / "vtest"
    _write_stub_artifacts(version_dir)
    _patch_factory_loaders(monkeypatch)

    def fail_model_form_fn(*args, **kwargs):
        """Fail if the model-form closure is built on the raw path.

        Args:
            *args: Unused positional arguments.
            **kwargs: Unused keyword arguments.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("model-form branch must not be used")

    monkeypatch.setattr(
        evaluate, "_model_form_model_fn", fail_model_form_fn
    )
    mapping = evaluate.MODEL_REGISTRY["ordinal_logit_temperature"](
        tmp_path, "vtest", initial_ratings={"A": object()}
    )
    assert callable(mapping)


# harness_map_model_fn forwards only a non-empty mapping.
def test_harness_map_model_fn_forwards_only_non_empty_mapping(
    tmp_path, monkeypatch
):
    _write_sidecar(tmp_path / "world")
    recorded = []
    sentinel_fn = object()

    def fake_loader(model_dir, pms, **kwargs):
        """Record the form-loader call and return a sentinel.

        Args:
            model_dir: The model directory passed by the resolver.
            pms: The player-map-stats table passed by the resolver.
            **kwargs: Optional keyword arguments.

        Returns:
            The sentinel function object.

        Raises:
            Nothing.
        """
        recorded.append((model_dir, pms, kwargs))
        return sentinel_fn

    monkeypatch.setattr(
        evaluate, "model_form_model_fn_from_dir", fake_loader
    )
    pms = object()
    fn, name = evaluate.harness_map_model_fn(
        tmp_path, "world", object(), pms
    )
    assert (fn, name) == (sentinel_fn, "m48_sep_wide")
    assert recorded[-1] == (tmp_path / "world", pms, {})
    evaluate.harness_map_model_fn(
        tmp_path, "world", object(), pms, initial_ratings={}
    )
    assert recorded[-1] == (tmp_path / "world", pms, {})
    mapping = {"A": 1600.0}
    evaluate.harness_map_model_fn(
        tmp_path, "world", object(), pms, initial_ratings=mapping
    )
    assert recorded[-1] == (
        tmp_path / "world",
        pms,
        {"initial_ratings": mapping},
    )


# the raw path of harness_map_model_fn ignores initial_ratings.
def test_harness_map_model_fn_raw_path_ignores_initial_ratings(
    tmp_path, monkeypatch
):
    (tmp_path / "v1").mkdir()
    recorded = []
    sentinel_fn = object()

    def fake_factory(model, pms):
        """Record the raw factory call and return a sentinel.

        Args:
            model: The ordinal model passed by the resolver.
            pms: The player-map-stats table passed by the resolver.

        Returns:
            The sentinel function object.

        Raises:
            Nothing.
        """
        recorded.append((model, pms))
        return sentinel_fn

    monkeypatch.setattr(
        evaluate.ordinal_logit, "make_model_fn", fake_factory
    )
    pms = object()
    fn, name = evaluate.harness_map_model_fn(
        tmp_path,
        "v1",
        "MODEL",
        pms,
        initial_ratings={"A": 1600.0},
    )
    assert (fn, name) == (sentinel_fn, None)
    assert recorded == [("MODEL", pms)]


def _stub_evaluate_main(
    monkeypatch, tmp_path, *, sidecar: bool, helper_result
):
    """Stub ``evaluate.main``'s loaders, registry, harness and priors.

    Args:
        monkeypatch: pytest's monkeypatch fixture.
        tmp_path: Temporary output root.
        sidecar: Whether to write a ``model_form.json`` sidecar under
            ``tmp_path/mtest``.
        helper_result: The value returned by the stubbed
            ``in_corpus_initial_ratings_soft``.

    Returns:
        A dict with keys ``priors_calls`` (list of call records),
        ``factory_calls`` (list of ``(model, kwargs)``) and ``sentinel``
        (the shared table sentinel).

    Raises:
        Nothing.
    """
    version_dir = tmp_path / "mtest"
    version_dir.mkdir(parents=True, exist_ok=True)
    if sidecar:
        _write_sidecar(version_dir)
    sentinel = object()
    priors_calls = []
    factory_calls = {}

    def loader(output_dir, version):
        """Return the shared sentinel table.

        Args:
            output_dir: Unused output directory.
            version: Unused version name.

        Returns:
            The shared sentinel object.

        Raises:
            Nothing.
        """
        del output_dir, version
        return sentinel

    def priors(*args, **kwargs):
        """Record the priors call and return ``helper_result``.

        Args:
            *args: Positional priors arguments.
            **kwargs: Keyword priors arguments.

        Returns:
            ``helper_result``.

        Raises:
            Nothing.
        """
        priors_calls.append((args, kwargs))
        return helper_result

    def make_factory(model_name):
        """Build a recording registry factory for ``model_name``.

        Args:
            model_name: The registry key this factory stands for.

        Returns:
            A callable recording its keyword arguments.

        Raises:
            Nothing.
        """

        def factory(output_dir, version, **kwargs):
            """Record the factory call.

            Args:
                output_dir: Unused output directory.
                version: Unused version name.
                **kwargs: Keyword arguments recorded verbatim.

            Returns:
                Nothing (records the call and returns ``None``).

            Raises:
                Nothing.
            """
            del output_dir, version
            factory_calls[model_name] = kwargs

        return factory

    monkeypatch.setattr(evaluate, "load_feature_matches_table", loader)
    monkeypatch.setattr(evaluate, "load_maps_table", loader)
    monkeypatch.setattr(evaluate, "load_labels_table", loader)
    monkeypatch.setattr(evaluate, "load_splits_table", loader)
    monkeypatch.setattr(
        evaluate, "load_player_map_stats_table", loader
    )
    for model_name in (
        "ordinal_logit_temperature",
        "four_way_baseline",
    ):
        monkeypatch.setitem(
            evaluate.MODEL_REGISTRY,
            model_name,
            make_factory(model_name),
        )
    monkeypatch.setattr(
        evaluate.harness, "build_held_out_maps", lambda *a, **k: None
    )
    monkeypatch.setattr(
        evaluate.harness, "score_held_out_maps", lambda *a, **k: None
    )
    monkeypatch.setattr(
        evaluate.harness,
        "build_evaluation_report",
        lambda scored: {
            "n_eval": 1,
            "mean_rps": 0.5,
            "mean_log_loss": 1.0,
            "marginal_binary_accuracy": 0.5,
            "most_miscalibrated_category": "A",
        },
    )
    monkeypatch.setattr(
        evaluate, "write_predictions_table", lambda *a, **k: None
    )
    monkeypatch.setattr(
        cold_start_priors, "in_corpus_initial_ratings_soft", priors
    )
    return {
        "priors_calls": priors_calls,
        "factory_calls": factory_calls,
        "sentinel": sentinel,
    }


def _read_report(tmp_path: Path) -> dict:
    """Read the per-map model report written by ``evaluate.main``.

    Args:
        tmp_path: Output root holding ``mtest/``.

    Returns:
        The parsed JSON report dict.

    Raises:
        OSError: If the report cannot be read.
    """
    path = (
        tmp_path
        / "mtest"
        / "eval_report_ordinal_logit_temperature.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


# main computes priors with the default tier2 dir and records the block.
def test_main_computes_priors_with_default_tier2_dir(
    tmp_path, monkeypatch, caplog
):
    state = _stub_evaluate_main(
        monkeypatch,
        tmp_path,
        sidecar=True,
        helper_result={"A": 1600.0, "B": 1500.0},
    )
    caplog.set_level(logging.INFO)
    rc = evaluate.main(
        [
            "--model",
            "ordinal_logit_temperature",
            "--version",
            "mtest",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert len(state["priors_calls"]) == 1
    args, kwargs = state["priors_calls"][0]
    assert args == (
        state["sentinel"],
        state["sentinel"],
        state["sentinel"],
        tmp_path / "tier2",
    )
    assert kwargs == {"context": "evaluate"}
    assert state["factory_calls"]["ordinal_logit_temperature"] == {
        "initial_ratings": {"A": 1600.0, "B": 1500.0}
    }
    report = _read_report(tmp_path)
    assert report["map_model_form"] == "m48_sep_wide"
    assert report["cold_start_priors"] == {
        "applied": True,
        "n_keys": 2,
    }
    assert "cold_start_priors applied=True n_keys=2" in caplog.text


# main passes a custom --tier2-dir through to the priors helper.
def test_main_uses_custom_tier2_dir(tmp_path, monkeypatch):
    custom = tmp_path / "custom-tier2"
    state = _stub_evaluate_main(
        monkeypatch,
        tmp_path,
        sidecar=True,
        helper_result={"A": 1600.0},
    )
    rc = evaluate.main(
        [
            "--model",
            "ordinal_logit_temperature",
            "--version",
            "mtest",
            "--output-dir",
            str(tmp_path),
            "--tier2-dir",
            str(custom),
        ]
    )
    assert rc == 0
    assert state["priors_calls"][0][0][3] == custom


# main never computes priors for four_way_baseline even with a sidecar.
def test_main_four_way_baseline_skips_priors(tmp_path, monkeypatch):
    state = _stub_evaluate_main(
        monkeypatch,
        tmp_path,
        sidecar=True,
        helper_result={"A": 1600.0},
    )
    rc = evaluate.main(
        [
            "--model",
            "four_way_baseline",
            "--version",
            "mtest",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert state["priors_calls"] == []
    assert state["factory_calls"]["four_way_baseline"] == {}
    path = (
        tmp_path
        / "mtest"
        / "eval_report_four_way_baseline.json"
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert "cold_start_priors" not in report


# main skips priors without a sidecar and omits the block.
def test_main_without_sidecar_skips_priors_and_block(
    tmp_path, monkeypatch
):
    state = _stub_evaluate_main(
        monkeypatch,
        tmp_path,
        sidecar=False,
        helper_result={"A": 1600.0},
    )
    rc = evaluate.main(
        [
            "--model",
            "ordinal_logit_temperature",
            "--version",
            "mtest",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert state["priors_calls"] == []
    assert state["factory_calls"]["ordinal_logit_temperature"] == {}
    report = _read_report(tmp_path)
    assert "map_model_form" not in report
    assert "cold_start_priors" not in report


# --no-cold-start-prior disables the helper and records applied False.
def test_main_no_cold_start_prior_flag_scores_flat(
    tmp_path, monkeypatch
):
    state = _stub_evaluate_main(
        monkeypatch,
        tmp_path,
        sidecar=True,
        helper_result={"A": 1600.0},
    )
    rc = evaluate.main(
        [
            "--model",
            "ordinal_logit_temperature",
            "--version",
            "mtest",
            "--output-dir",
            str(tmp_path),
            "--no-cold-start-prior",
        ]
    )
    assert rc == 0
    assert state["priors_calls"] == []
    assert state["factory_calls"]["ordinal_logit_temperature"] == {
        "initial_ratings": None
    }
    report = _read_report(tmp_path)
    assert report["cold_start_priors"] == {
        "applied": False,
        "n_keys": 0,
    }


# a None helper result scores flat and records applied False.
def test_main_none_priors_result_scores_flat(tmp_path, monkeypatch):
    state = _stub_evaluate_main(
        monkeypatch,
        tmp_path,
        sidecar=True,
        helper_result=None,
    )
    rc = evaluate.main(
        [
            "--model",
            "ordinal_logit_temperature",
            "--version",
            "mtest",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert len(state["priors_calls"]) == 1
    assert state["factory_calls"]["ordinal_logit_temperature"] == {
        "initial_ratings": None
    }
    report = _read_report(tmp_path)
    assert report["cold_start_priors"] == {
        "applied": False,
        "n_keys": 0,
    }
