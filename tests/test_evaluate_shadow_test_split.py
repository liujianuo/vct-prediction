"""Tests for the opt-in shadow test-split scoring driver (task 172).

Covers the driver constants/CLI defaults, artifact-identity validation
(including every A3 mismatch), the era map-scope policy threading, the
paired-bootstrap delta helper on toy arrays, a tiny synthetic end-to-end
``main`` run with ``--skip-series``, the pipeline/workflow exclusion
guard, a real-world slow parity test, and the atomic report writer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import check_training_set, evaluate, shadow_era, train_model_form
from drivers import evaluate_shadow_test_split as ess
from features.map_win_rate import MapScopePolicy
from models import _shared, ordinal_logit, temperature_scaling

_REPO_ROOT = Path(__file__).resolve().parents[1]

_MEANS_14 = np.linspace(-1.0, 1.0, 14)
_STDS_14 = np.linspace(1.0, 2.0, 14)
_COEFS_14 = np.linspace(-0.3, 0.4, 14)
_THRESHOLDS = np.asarray([-0.5, 0.0, 0.6])
_X14 = np.linspace(-2.0, 3.0, 14)


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's raw bytes.

    Args:
        path: The file path to hash.

    Returns:
        The lowercase hex SHA-256 digest string.

    Raises:
        FileNotFoundError: If the file does not exist (propagated).
        OSError: On another read failure (propagated).
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj: dict) -> None:
    """Write a JSON object with sorted keys, indent 2 and a newline.

    Args:
        path: The destination path; parent directories are created.
        obj: The JSON-serializable object to write.

    Returns:
        Nothing.

    Raises:
        OSError: If the directory or file cannot be written.
        TypeError: If ``obj`` is not JSON-serializable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_arm_tree(
    tmp_path: Path,
    match_ids: tuple[str, ...] = ("m1", "m2"),
) -> dict:
    """Build a minimal synthetic live + two-shadow artifact tree.

    Args:
        tmp_path: The temporary root directory.
        match_ids: The match ids written into ``training_set.json``.

    Returns:
        A dict with ``output_dir``, ``version``, ``dirs`` (arm -> Path)
        and ``paths`` (logical file labels -> Path) for mutation tests.

    Raises:
        Nothing (all inputs are well formed).
    """
    output_dir = tmp_path / "data"
    version = "world"
    live_dir = output_dir / version
    era_dir = output_dir / ess.DEFAULT_DIR_NAMES["era_d00"]
    l0p1_dir = output_dir / ess.DEFAULT_DIR_NAMES["l0p1_last2"]
    for model_dir in (live_dir, era_dir, l0p1_dir):
        model_dir.mkdir(parents=True, exist_ok=True)

    live_ordinal = live_dir / shadow_era.ORDINAL_FILENAME
    live_temp = live_dir / shadow_era.TEMPERATURE_FILENAME
    live_form = live_dir / shadow_era.MODEL_FORM_FILENAME
    _write_json(live_ordinal, {"n_train": 1071, "converged": True})
    _write_json(
        live_temp,
        {"temperature": 0.66, "n_calibration": 897},
    )
    _write_json(
        live_form,
        train_model_form.model_form_artifact("m48_sep_wide"),
    )
    _write_json(
        live_dir / "model_provenance.json",
        {"git_sha": "abc123", "trained_at": "2026-12-25T11:27:02"},
    )
    sidecar = check_training_set.build_sidecar(
        list(match_ids), "2026-12-20T20:08:15"
    )
    _write_json(live_dir / "training_set.json", sidecar)
    era_sha = shadow_era._era_config_sha256()
    live_hashes = {
        "live_ordinal_sha256": _sha256(live_ordinal),
        "live_temperature_sha256": _sha256(live_temp),
        "live_model_form_sha256": _sha256(live_form),
    }

    era_form = model_form_artifact_with_scope(
        "m48_sep_wide", shadow_era.SHADOW_POLICY
    )
    _write_json(
        era_dir / shadow_era.ORDINAL_FILENAME,
        {"n_train": 1071, "converged": True},
    )
    _write_json(
        era_dir / shadow_era.TEMPERATURE_FILENAME,
        {"temperature": 0.66, "n_calibration": 897},
    )
    _write_json(era_dir / shadow_era.MODEL_FORM_FILENAME, era_form)
    era_prov = {
        "arm": "era_d00",
        "live_model_version": "abc123",
        "live_training_set_sha256": sidecar["sha256"],
        "era_config_sha256": era_sha,
        "model_form": "m48_sep_wide",
        "n_train": 1071,
        "trained_at": "2026-12-25T11:28:53",
        "shadow_ordinal_sha256": _sha256(
            era_dir / shadow_era.ORDINAL_FILENAME
        ),
        "shadow_temperature_sha256": _sha256(
            era_dir / shadow_era.TEMPERATURE_FILENAME
        ),
        "shadow_model_form_sha256": _sha256(
            era_dir / shadow_era.MODEL_FORM_FILENAME
        ),
        **live_hashes,
    }
    _write_json(era_dir / shadow_era.PROVENANCE_FILENAME, era_prov)

    l0p1_t = 1.1177376358858375
    _write_json(
        l0p1_dir / shadow_era.ORDINAL_FILENAME,
        {"n_train": 1071, "converged": True},
    )
    _write_json(
        l0p1_dir / shadow_era.TEMPERATURE_FILENAME,
        {"temperature": l0p1_t, "n_calibration": 351},
    )
    _write_json(
        l0p1_dir / shadow_era.MODEL_FORM_FILENAME,
        train_model_form.model_form_artifact("m56_l2_0p1"),
    )
    l0p1_prov = {
        "arm": "l0p1_last2",
        "live_model_version": "abc123",
        "live_training_set_sha256": sidecar["sha256"],
        "era_config_sha256": era_sha,
        "model_form": "m56_l2_0p1",
        "l2_lambda": 0.1,
        "n_train": 1071,
        "temperature": l0p1_t,
        "temperature_procedure": "oof_last2",
        "trained_at": "2026-12-27T01:55:57",
        "shadow_ordinal_sha256": _sha256(
            l0p1_dir / shadow_era.ORDINAL_FILENAME
        ),
        "shadow_temperature_sha256": _sha256(
            l0p1_dir / shadow_era.TEMPERATURE_FILENAME
        ),
        "shadow_model_form_sha256": _sha256(
            l0p1_dir / shadow_era.MODEL_FORM_FILENAME
        ),
        **live_hashes,
    }
    _write_json(
        l0p1_dir / shadow_era.PROVENANCE_FILENAME,
        l0p1_prov,
    )

    return {
        "output_dir": output_dir,
        "version": version,
        "dirs": {
            "live": live_dir,
            "era_d00": era_dir,
            "l0p1_last2": l0p1_dir,
        },
        "match_ids": list(match_ids),
    }


def model_form_artifact_with_scope(
    name: str, policy: MapScopePolicy | None
) -> dict:
    """Build a model-form artifact with an optional map-scope policy.

    Args:
        name: The model-form preset name.
        policy: The ``MapScopePolicy`` to record, or ``None`` to omit
            the optional ``map_scope_policy`` key.

    Returns:
        The plain JSON-serializable sidecar dict.

    Raises:
        ValueError: If ``name`` is unknown (propagated).
    """
    artifact = train_model_form.model_form_artifact(name)
    if policy is not None:
        artifact["map_scope_policy"] = {
            "scope": policy.scope,
            "discount": float(policy.discount),
        }
    return artifact


def _refresh_shadow_hashes(model_dir: Path) -> None:
    """Recompute and write the shadow file hashes in its provenance JSON.

    Args:
        model_dir: The shadow flat model directory.

    Returns:
        Nothing.

    Raises:
        OSError: If a file cannot be read or written.
        ValueError: If the provenance JSON is malformed.
    """
    prov_path = model_dir / shadow_era.PROVENANCE_FILENAME
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["shadow_ordinal_sha256"] = _sha256(
        model_dir / shadow_era.ORDINAL_FILENAME
    )
    prov["shadow_temperature_sha256"] = _sha256(
        model_dir / shadow_era.TEMPERATURE_FILENAME
    )
    prov["shadow_model_form_sha256"] = _sha256(
        model_dir / shadow_era.MODEL_FORM_FILENAME
    )
    _write_json(prov_path, prov)


def _write_serving_dir(
    model_dir: Path, policy: MapScopePolicy | None
) -> None:
    """Write a tiny valid 14-feature serving directory for model-fn tests.

    Args:
        model_dir: The flat model directory to create.
        policy: Optional map-scope policy stored in ``model_form.json``.

    Returns:
        Nothing.

    Raises:
        OSError: If any file cannot be written.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    names = _shared.region_feature_names(
        _shared.M48_FEATURE_SPECS["m48_sep_wide"]
    )
    model = ordinal_logit.OrdinalLogitModel(
        coefficients=_COEFS_14,
        thresholds=_THRESHOLDS,
        standardizer_means=_MEANS_14,
        standardizer_stds=_STDS_14,
        feature_names=names,
        converged=True,
        n_iter=1,
        final_loss=1.0,
        n_train=10,
        l2_lambda=1.0,
    )
    _write_json(
        model_dir / shadow_era.ORDINAL_FILENAME,
        ordinal_logit.to_dict(model),
    )
    temp = temperature_scaling.TemperatureScaledModel(
        temperature=0.5,
        thresholds=_THRESHOLDS,
        n_calibration=2,
        oof_coverage={},
        t_grid_min=0.05,
        t_grid_max=20.0,
        calibration_nll_at_t1=1.0,
        calibration_nll_at_t_star=0.9,
    )
    _write_json(
        model_dir / shadow_era.TEMPERATURE_FILENAME,
        temperature_scaling.to_dict(temp),
    )
    _write_json(
        model_dir / shadow_era.MODEL_FORM_FILENAME,
        model_form_artifact_with_scope("m48_sep_wide", policy),
    )


def _synthetic_tables() -> tuple[pd.DataFrame, ...]:
    """Build tiny synthetic evaluation tables for an end-to-end main run.

    Args:
        Nothing.

    Returns:
        A ``(matches, maps, labels, splits, pms)`` 5-tuple. There are
        four test matches with three decisive maps each (12 test maps),
        enough for the calibration slope and bootstrap diagnostics.

    Raises:
        Nothing.
    """
    match_rows = []
    map_rows = []
    label_rows = []
    split_rows = []
    for m_idx in range(4):
        match_id = f"m{m_idx + 1}"
        date = f"2026-08-2{m_idx + 2}T12:00:00"
        match_rows.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_id": "A",
                "team2_id": "B",
                "best_of": "Bo3",
            }
        )
        split_rows.append({"match_id": match_id, "split": "test"})
        for map_index, map_name in enumerate(
            ("Ascent", "Bind", "Haven")
        ):
            map_rows.append(
                {
                    "match_id": match_id,
                    "map_index": map_index,
                    "map_name": map_name,
                    "team1_score": 13,
                    "team2_score": 8 if map_index < 2 else 11,
                    "winner": "A" if map_index < 2 else "B",
                }
            )
            outcome = 0 if map_index < 2 else 3
            label_rows.append(
                {
                    "match_id": match_id,
                    "map_index": map_index,
                    "outcome_ordinal": outcome,
                }
            )
    matches = pd.DataFrame(match_rows)
    maps = pd.DataFrame(map_rows)
    labels = pd.DataFrame(label_rows)
    splits = pd.DataFrame(split_rows)
    pms = pd.DataFrame(columns=["player_id", "map_name"])
    return matches, maps, labels, splits, pms


def _world_available() -> bool:
    """Report whether the real world inputs and both shadow dirs exist.

    Args:
        Nothing.

    Returns:
        ``True`` iff the five required world parquet tables,
        ``metrics_summary.json`` and both shadow directories exist.

    Raises:
        Nothing.
    """
    world = _REPO_ROOT / "data" / "world"
    table_names = (
        "matches.parquet",
        "maps.parquet",
        "labels.parquet",
        "splits.parquet",
        "player_map_stats.parquet",
    )
    if not all((world / name).exists() for name in table_names):
        return False
    if not (world / "metrics_summary.json").exists():
        return False
    for dirname in (
        ess.DEFAULT_DIR_NAMES["era_d00"],
        ess.DEFAULT_DIR_NAMES["l0p1_last2"],
    ):
        if not (_REPO_ROOT / "data" / dirname).is_dir():
            return False
    return True


# constants and CLI defaults match the shadow lane registry.
def test_constants_and_defaults():
    assert ess.ARMS == ("live", "era_d00", "l0p1_last2")
    assert (
        ess.DEFAULT_DIR_NAMES["era_d00"]
        == shadow_era.LANES["era_d00"].dir_name
    )
    assert (
        ess.DEFAULT_DIR_NAMES["l0p1_last2"]
        == shadow_era.LANES["l0p1_last2"].dir_name
    )
    assert ess.DEFAULT_DIR_NAMES["live"] == "world"
    assert ess.BOOTSTRAP_SEED == 2029
    assert ess.BOOTSTRAP_DRAWS == 10000
    args = ess.parse_args([])
    assert args.seed == 2029
    assert args.draws == 10000
    assert args.series_seed == 2026
    assert args.series_n_samples == 10
    assert args.live_dir == str(Path("data") / "world")
    assert args.era_dir == str(
        Path("data") / ess.DEFAULT_DIR_NAMES["era_d00"]
    )
    assert args.l0p1_dir == str(
        Path("data") / ess.DEFAULT_DIR_NAMES["l0p1_last2"]
    )


# validate_arms accepts a valid synthetic tree and reports per-arm fields.
def test_validate_arms_passes_on_synthetic_tree(tmp_path):
    tree = _make_arm_tree(tmp_path)
    block = ess.validate_arms(
        tree["dirs"], tree["output_dir"], tree["version"]
    )
    assert set(block) == set(ess.ARMS)
    assert block["live"]["model_form"] == "m48_sep_wide"
    assert block["live"]["l2_lambda"] == 1.0
    assert block["era_d00"]["map_scope_policy"] == {
        "scope": "era",
        "discount": 0.0,
    }
    assert block["l0p1_last2"]["l2_lambda"] == 0.1
    assert block["l0p1_last2"]["temperature"] == 1.1177376358858375
    assert (
        block["l0p1_last2"]["file_sha256"][
            shadow_era.ORDINAL_FILENAME
        ]
        == _sha256(
            tree["dirs"]["l0p1_last2"]
            / shadow_era.ORDINAL_FILENAME
        )
    )


# validate_arms raises ValueError naming arm/field on each A3 mismatch.
def test_validate_arms_rejects_each_identity_mismatch(tmp_path):
    base = tmp_path / "base"
    tree = _make_arm_tree(base)
    dirs = tree["dirs"]
    output_dir = tree["output_dir"]
    version = tree["version"]

    # shadow file sha mismatch
    (dirs["era_d00"] / shadow_era.ORDINAL_FILENAME).write_text(
        "{}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="era_d00.*shadow_ordinal"):
        ess.validate_arms(dirs, output_dir, version)

    # live_model_version mismatch
    tree = _make_arm_tree(tmp_path / "v1")
    dirs, output_dir, version = (
        tree["dirs"],
        tree["output_dir"],
        tree["version"],
    )
    prov_path = dirs["era_d00"] / shadow_era.PROVENANCE_FILENAME
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["live_model_version"] = "deadbeef"
    _write_json(prov_path, prov)
    with pytest.raises(ValueError, match="era_d00.*live_model_version"):
        ess.validate_arms(dirs, output_dir, version)

    # training-set sha mismatch
    tree = _make_arm_tree(tmp_path / "v2")
    dirs, output_dir, version = (
        tree["dirs"],
        tree["output_dir"],
        tree["version"],
    )
    prov_path = dirs["l0p1_last2"] / shadow_era.PROVENANCE_FILENAME
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["live_training_set_sha256"] = "deadbeef"
    _write_json(prov_path, prov)
    with pytest.raises(ValueError, match="l0p1_last2.*live_training_set"):
        ess.validate_arms(dirs, output_dir, version)

    # wrong era policy (era/0.5)
    tree = _make_arm_tree(tmp_path / "v3")
    dirs, output_dir, version = (
        tree["dirs"],
        tree["output_dir"],
        tree["version"],
    )
    form_path = dirs["era_d00"] / shadow_era.MODEL_FORM_FILENAME
    form = json.loads(form_path.read_text(encoding="utf-8"))
    form["map_scope_policy"] = {"scope": "era", "discount": 0.5}
    _write_json(form_path, form)
    _refresh_shadow_hashes(dirs["era_d00"])
    with pytest.raises(ValueError, match="era_d00.*map_scope_policy"):
        ess.validate_arms(dirs, output_dir, version)

    # wrong era policy (None)
    tree = _make_arm_tree(tmp_path / "v4")
    dirs, output_dir, version = (
        tree["dirs"],
        tree["output_dir"],
        tree["version"],
    )
    form_path = dirs["era_d00"] / shadow_era.MODEL_FORM_FILENAME
    form = json.loads(form_path.read_text(encoding="utf-8"))
    form.pop("map_scope_policy", None)
    _write_json(form_path, form)
    _refresh_shadow_hashes(dirs["era_d00"])
    with pytest.raises(ValueError, match="era_d00.*map_scope_policy"):
        ess.validate_arms(dirs, output_dir, version)

    # l0p1 lambda mismatch
    tree = _make_arm_tree(tmp_path / "v5")
    dirs, output_dir, version = (
        tree["dirs"],
        tree["output_dir"],
        tree["version"],
    )
    form_path = dirs["l0p1_last2"] / shadow_era.MODEL_FORM_FILENAME
    form = json.loads(form_path.read_text(encoding="utf-8"))
    form["model_form"]["l2_lambda"] = 0.2
    _write_json(form_path, form)
    _refresh_shadow_hashes(dirs["l0p1_last2"])
    with pytest.raises(ValueError, match="l0p1_last2.*l2_lambda"):
        ess.validate_arms(dirs, output_dir, version)

    # l0p1 temperature mismatch vs provenance
    tree = _make_arm_tree(tmp_path / "v6")
    dirs, output_dir, version = (
        tree["dirs"],
        tree["output_dir"],
        tree["version"],
    )
    temp_path = dirs["l0p1_last2"] / shadow_era.TEMPERATURE_FILENAME
    temp = json.loads(temp_path.read_text(encoding="utf-8"))
    temp["temperature"] = 2.0
    _write_json(temp_path, temp)
    _refresh_shadow_hashes(dirs["l0p1_last2"])
    with pytest.raises(ValueError, match="l0p1_last2.*temperature"):
        ess.validate_arms(dirs, output_dir, version)


# the era arm threads its map_scope_policy into the feature builder.
def test_era_arm_threads_map_scope_policy(tmp_path, monkeypatch):
    captured: list[dict] = []

    def fake_vector(*args, **kwargs):
        """Capture the builder kwargs and return a fixed 14-vector.

        Args:
            *args: Positional builder arguments (unused).
            **kwargs: Keyword arguments; one is ``map_scope_policy``.

        Returns:
            A copy of the known 14-feature vector.

        Raises:
            Nothing.
        """
        captured.append(dict(kwargs))
        return _X14.copy()

    monkeypatch.setattr(
        _shared, "build_region_feature_vector", fake_vector
    )
    scoped = tmp_path / "scoped"
    _write_serving_dir(scoped, MapScopePolicy("era", 0.0))
    model_fn = evaluate.model_form_model_fn_from_dir(
        scoped, pd.DataFrame()
    )
    model_fn("a", "b", "Ascent", "2026-08-22T00:00:00", None, None)
    assert captured[-1]["map_scope_policy"] == MapScopePolicy(
        "era", 0.0
    )

    unscoped = tmp_path / "unscoped"
    _write_serving_dir(unscoped, None)
    model_fn = evaluate.model_form_model_fn_from_dir(
        unscoped, pd.DataFrame()
    )
    model_fn("a", "b", "Ascent", "2026-08-22T00:00:00", None, None)
    assert "map_scope_policy" not in captured[-1]


# the paired delta block matches the toy identities, is deterministic,
# reports SE as (hi - lo) / (2 * 1.959964), and respects clusters.
def test_paired_delta_block_on_toy_arrays():
    ids = ["m1", "m1", "m2", "m2"]
    draw = ess.make_bootstrap_draws(ids, 500, 2029)
    losses = np.array([0.1, 0.2, 0.3, 0.4])

    identical = ess.paired_delta_block(losses, losses, draw)
    assert identical["point"] == 0.0
    assert identical["ci95_low"] == 0.0
    assert identical["ci95_high"] == 0.0
    assert identical["se"] == 0.0

    shifted = ess.paired_delta_block(losses + 0.25, losses, draw)
    assert shifted["point"] == pytest.approx(0.25)
    assert shifted["ci95_low"] == pytest.approx(0.25)
    assert shifted["ci95_high"] == pytest.approx(0.25)
    assert shifted["se"] == pytest.approx(0.0, abs=1e-12)

    varying_a = losses * np.array([1.0, 2.0, 0.5, 1.5])
    varying_b = losses
    first = ess.paired_delta_block(varying_a, varying_b, draw)
    draw_again = ess.make_bootstrap_draws(ids, 500, 2029)
    second = ess.paired_delta_block(
        varying_a, varying_b, draw_again
    )
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True
    )
    expected_se = (first["ci95_high"] - first["ci95_low"]) / (
        2.0 * 1.959964
    )
    assert first["se"] == pytest.approx(expected_se, abs=1e-15)

    short = ess.make_bootstrap_draws(["m1", "m1", "m2"], 50, 2029)
    dupe = ess.make_bootstrap_draws(
        ["m1", "m1", "m1", "m2"], 50, 2029
    )
    assert short[1].shape[0] == 2
    assert dupe[1].shape[0] == 2
    assert short[0].shape[0] == 3
    assert dupe[0].shape[0] == 4


# main() runs end to end on a tiny synthetic corpus with --skip-series,
# writes the descriptive report atomically and the predictions parquet.
def test_main_end_to_end_synthetic(tmp_path, monkeypatch):
    matches, maps, labels, splits, pms = _synthetic_tables()
    tree = _make_arm_tree(
        tmp_path, tuple(sorted(set(matches["match_id"].tolist())))
    )
    calls: list[dict] = []

    monkeypatch.setattr(ess, "_git_head", lambda: "headsha")
    monkeypatch.setattr(
        evaluate,
        "load_feature_matches_table",
        lambda output_dir, version: matches,
    )
    monkeypatch.setattr(
        evaluate, "load_maps_table", lambda output_dir, version: maps
    )
    monkeypatch.setattr(
        evaluate, "load_labels_table", lambda output_dir, version: labels
    )
    monkeypatch.setattr(
        evaluate, "load_splits_table", lambda output_dir, version: splits
    )
    monkeypatch.setattr(
        evaluate,
        "load_player_map_stats_table",
        lambda output_dir, version: pms,
    )
    monkeypatch.setattr(
        ess.cold_start_priors,
        "in_corpus_initial_ratings_soft",
        lambda *args, **kwargs: {"k": 1.0},
    )

    def fake_form_loader(
        model_dir, player_map_stats_df, *, initial_ratings=None
    ):
        """Return a deterministic arm-specific stub model function.

        Args:
            model_dir: The arm's flat model directory.
            player_map_stats_df: Unused player-map-stats table.
            initial_ratings: Priors mapping recorded for each arm.

        Returns:
            A 6-argument model function returning a valid 4-vector.

        Raises:
            Nothing.
        """
        calls.append(
            {
                "model_dir": Path(model_dir),
                "initial_ratings": initial_ratings,
            }
        )

        def model_fn(
            team1_id,
            team2_id,
            map_name,
            date,
            matches_df,
            maps_df,
        ):
            """Return a slight arm-dependent probability vector.

            Args:
                team1_id: Unused team1 id.
                team2_id: Unused team2 id.
                map_name: Unused map name.
                date: Unused as-of date.
                matches_df: Unused matches table.
                maps_df: Unused maps table.

            Returns:
                A valid 4-tuple of probabilities.

            Raises:
                Nothing.
            """
            bump = 0.02 if "era" in str(model_dir) else 0.0
            return (
                0.45 - bump,
                0.05,
                0.05,
                0.45 + bump,
            )

        return model_fn

    monkeypatch.setattr(
        evaluate, "model_form_model_fn_from_dir", fake_form_loader
    )

    report_path = tmp_path / "out" / "report.json"
    preds_path = tmp_path / "out" / "preds.parquet"
    rc = ess.main(
        [
            "--output-dir",
            str(tree["output_dir"]),
            "--skip-series",
            "--draws",
            "20",
            "--report-path",
            str(report_path),
            "--predictions-path",
            str(preds_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "descriptive"
    assert report["decision_use"] == "none"
    assert report["head_before"] == "headsha"
    assert report["n_maps"] == 12
    assert report["n_matches"] == 4
    assert report["n_series"] is None
    assert report["cold_start_priors"] == {
        "applied": True,
        "n_keys": 1,
    }
    assert set(report["arms"]) == set(ess.ARMS)
    assert set(report["paired"]) == {"era_d00", "l0p1_last2"}
    # the same priors mapping object is passed to every arm
    assert len(calls) == 3
    assert all(
        call["initial_ratings"] == {"k": 1.0} for call in calls
    )
    preds = pd.read_parquet(preds_path)
    assert len(preds) == 3 * 12
    assert set(preds["arm"]) == set(ess.ARMS)
    assert list(report_path.parent.glob("*.tmp")) == []


# the atomic writer sorts keys, indents by 2 and leaves no temp file.
def test_write_report_atomic_format(tmp_path):
    path = tmp_path / "nested" / "report.json"
    ess.write_report_atomic({"b": 1, "a": {"d": 2, "c": 3}}, path)
    assert path.read_text(encoding="utf-8") == (
        json.dumps(
            {"b": 1, "a": {"d": 2, "c": 3}},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    assert list(path.parent.glob("*.tmp")) == []


# neither the pipeline script nor any workflow mentions the new driver.
def test_pipeline_and_workflows_do_not_reference_driver():
    paths = [_REPO_ROOT / "scripts" / "pipeline.sh"]
    workflows = _REPO_ROOT / ".github" / "workflows"
    paths.extend(sorted(workflows.glob("*")))
    assert len(paths) >= 2
    for path in paths:
        assert "evaluate_shadow_test_split" not in path.read_text(
            encoding="utf-8"
        )


# slow real-world parity: live --skip-series reproduces metrics_summary
# within 1e-12 and era_d00 shifts P(A) relative to live.
@pytest.mark.slow
def test_world_skip_series_parity(tmp_path):
    if not _world_available():
        pytest.skip("real world inputs or shadow dirs are unavailable")
    world = _REPO_ROOT / "data" / "world"
    summary = json.loads(
        (world / "metrics_summary.json").read_text(encoding="utf-8")
    )
    provenance = json.loads(
        (world / "model_provenance.json").read_text(encoding="utf-8")
    )
    if summary.get("model_version") != provenance.get("git_sha"):
        pytest.skip("metrics_summary and model_provenance moved on")
    report_path = tmp_path / "report.json"
    preds_path = tmp_path / "preds.parquet"
    rc = ess.main(
        [
            "--skip-series",
            "--report-path",
            str(report_path),
            "--predictions-path",
            str(preds_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model = summary["per_map"]["model"]
    live = report["arms"]["live"]["map"]
    assert abs(live["ll4"] - model["mean_log_loss"]) <= 1e-12
    assert abs(live["rps"] - model["mean_rps"]) <= 1e-12
    assert (
        abs(live["accuracy"] - model["marginal_binary_accuracy"])
        <= 1e-12
    )
    assert report["n_maps"] == 197
    assert report["n_matches"] == 75
    assert report["test_start_date"] == "2026-08-22"
    era = report["arms"]["era_d00"]["map"]
    assert era["max_abs_delta_p_a_vs_live"] > 0.0
