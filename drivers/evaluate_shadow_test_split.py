"""Score the two shadow models on the ``world`` test split.

This opt-in research driver scores three model directories on the same
197-map held-out ``world`` test split with one scorer, one shared
cold-start-prior mapping, one series aggregation and one set of
metrics: the live model (``data/world``), ``era_d00`` and
``l0p1_last2``. The comparison is **descriptive** only
(``status = "descriptive"``, ``decision_use = "none"``). It is not a
selection gate, a promotion gate or an adoption test, and nothing in
the pipeline, CI or the shadow lanes changes.

**Split-reuse caveat.** The 197-map split was already used during
development, so it is not fresh evidence for any of the three models.
The live model was selected on 2026 data and the promotion gate scores
this split at every retrain. The ``era_d00`` 2026 season holdout
contains the test period. For ``l0p1_last2`` this exact split is the
M56b ``t26_live`` target, so re-scoring the deployed artifact is a
reproduction of an existing Table 7 cell, not new evidence. None of the
three models trained on these maps (all were fit on the same 1,071
train-split maps), so there is no train/test leakage; what is reused is
development and selection.

**Not part of the pipeline.** This driver is not called by
``scripts/pipeline.sh`` or any workflow under ``.github/``. It writes
two gitignored research outputs under ``<output-dir>/<version>/``:
``shadow_test_split_report.json`` and
``shadow_test_split_predictions.parquet``. It never modifies any
committed data, model artifact or input table.

**Inputs and checks.** The driver validates the live and shadow
artifact identities against the live ``model_provenance.json``, the
``training_set.json`` sidecar and both ``shadow_provenance.json`` files
before scoring anything, raising ``ValueError`` on any mismatch. It
applies the in-corpus cold-start priors once and passes the identical
mapping to every arm (``--no-cold-start-prior`` opts into flat scoring
for diagnostics only). The map and series scores use the same public
harness functions that produced ``metrics_summary.json``; paired
deltas, calibration slopes and sharpness reuse the M56b primitives from
``evaluation.region_splits`` and ``drivers.evaluate_model_scale`` with
the pre-registered seed 2029 (= 2026 + the M56b ``t26_live`` offset 3)
and 10,000 draws.

Exit codes: ``0`` on success; every hard failure is a raised exception
(``ValueError`` for validation/alignment failures, plus the usual
``FileNotFoundError``/``OSError``/``ValueError`` from the loaders and
writers).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import (
    check_training_set,
    cold_start_priors,
    evaluate,
    evaluate_model_scale,
    evaluate_series,
    shadow_era,
)
from drivers import tune_temporal_policy as tune
from evaluation import (
    harness,
    region_splits,
    series_evaluation,
    veto_marginalized_series,
)
from models import conditional_logit_ban, conditional_logit_pick
from utils import asof
from utils.table_io import DEFAULT_OUTPUT_DIR, write_parquet

logger = logging.getLogger(__name__)

# The three scored arms in report order.
ARMS = ("live", "era_d00", "l0p1_last2")

# Default model-directory names under --output-dir. The live directory
# is <output-dir>/<version> in parse_args; this constant records the
# default version name and the shadow lane directory names from the
# lane registry.
DEFAULT_DIR_NAMES = {
    "live": "world",
    "era_d00": shadow_era.LANES["era_d00"].dir_name,
    "l0p1_last2": shadow_era.LANES["l0p1_last2"].dir_name,
}

# Pre-registered bootstrap constants. BOOTSTRAP_SEED is 2029 = 2026 + 3,
# the M56b t26_live offset (3) added to the base seed 2026, so the
# existing Table 7 l0p1_last2 row reproduces exactly.
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 2029
SERIES_N_SAMPLES = 10
SERIES_SEED = 2026
Z_975 = 1.959964

REPORT_FILENAME = "shadow_test_split_report.json"
PREDICTIONS_FILENAME = "shadow_test_split_predictions.parquet"

# The expected n_train value shared by all three artifacts (the same
# 1,071 train-split maps / 427 matches for every arm).
EXPECTED_N_TRAIN = 1071

# The descriptive status text recorded in the report.
SPLIT_REUSE_TEXT = (
    "Descriptive only; not a selection, promotion or adoption gate. "
    "The 197-map split was reused during development: live m48_sep_wide "
    "was selected on 2026 data and the promotion gate scores this split "
    "at every retrain; era_d00's 2026 season holdout contains the test "
    "period; l0p1_last2's exact split is the M56b t26_live target, so "
    "re-scoring the deployed artifact is a reproduction of an existing "
    "Table 7 cell. No arm trained on these maps (all three were fit on "
    "the same 1,071 train-split maps); what is reused is development "
    "and selection."
)

# Source files recorded in the report's inputs_sha256 map.
_INPUT_TABLE_FILES = (
    "matches.parquet",
    "maps.parquet",
    "labels.parquet",
    "splits.parquet",
    "player_map_stats.parquet",
    "team_identities.parquet",
)
_LIVE_MODEL_FILES = (
    "ordinal_logit_model.json",
    "temperature_scaling_model.json",
    "model_form.json",
    "conditional_logit_ban_model.json",
    "conditional_logit_pick_model.json",
)
_SHADOW_MODEL_FILES = (
    "ordinal_logit_model.json",
    "temperature_scaling_model.json",
    "model_form.json",
    "shadow_provenance.json",
)


def _file_sha256(path: Path | str) -> str:
    """Return the lowercase hex SHA-256 of a file's raw bytes.

    Identical to ``drivers.shadow_era._file_sha256`` so the hashes match
    the values stored in ``shadow_provenance.json``.

    Args:
        path: The file path to hash.

    Returns:
        The SHA-256 hex digest string.

    Raises:
        FileNotFoundError: If the file does not exist (propagated).
        OSError: On another read failure (propagated).
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json_object(path: Path | str, *, context: str) -> dict:
    """Read a JSON file that must contain an object.

    Args:
        path: The JSON file path.
        context: A diagnostic label naming the arm/field for errors.

    Returns:
        The parsed JSON object as a dict.

    Raises:
        FileNotFoundError: If the file does not exist (propagated).
        OSError: On another read failure (propagated).
        ValueError: If the file is not valid JSON or not a JSON object.
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{context}: invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            f"{context}: {path} must contain a JSON object, got "
            f"{type(raw).__name__}"
        )
    return raw


def _require_field(
    mapping: Mapping, key: str, *, arm: str, field_context: str
) -> object:
    """Return a required key from a mapping or raise ``ValueError``.

    Args:
        mapping: The mapping to read.
        key: The required key name.
        arm: The arm name for the error message.
        field_context: A short label identifying the source object.

    Returns:
        The value stored under ``key``.

    Raises:
        ValueError: If ``mapping`` is not a mapping or lacks ``key``.
    """
    if not isinstance(mapping, Mapping):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            f"{arm}: {field_context} must be a JSON object, got "
            f"{type(mapping).__name__}"
        )
    if key not in mapping:
        raise ValueError(
            f"{arm}: {field_context} is missing required field {key!r}"
        )
    return mapping[key]


def _require_equal(
    actual: object, expected: object, *, arm: str, field: str
) -> None:
    """Require two values to be equal, naming the arm and field.

    Args:
        actual: The observed value.
        expected: The expected value.
        arm: The arm name for the error message.
        field: The field name for the error message.

    Returns:
        None.

    Raises:
        ValueError: If ``actual != expected``.
    """
    if actual != expected:
        raise ValueError(
            f"{arm}: {field} mismatch: {actual!r} != {expected!r}"
        )


def _policy_to_dict(policy) -> dict | None:
    """Convert an optional MapScopePolicy to a JSON-serializable dict.

    Args:
        policy: A :class:`features.map_win_rate.MapScopePolicy` or
            ``None``.

    Returns:
        ``{"scope": str, "discount": float}``, or ``None`` when the
        policy is ``None``.

    Raises:
        Nothing.
    """
    if policy is None:
        return None
    return {"scope": policy.scope, "discount": float(policy.discount)}


def _load_model_form(model_dir: Path, *, arm: str) -> dict:
    """Load and validate a flat model directory's ``model_form.json``.

    Args:
        model_dir: The flat model directory holding ``model_form.json``.
        arm: The arm name for error messages.

    Returns:
        The validated ``model_form.json`` dict.

    Raises:
        ValueError: If the sidecar is missing or fails validation.
        OSError: On another file-read failure (propagated).
    """
    artifact = evaluate.load_model_form_artifact(
        model_dir.parent, model_dir.name
    )
    if artifact is None:
        raise ValueError(
            f"{arm}: model_form.json is missing in {model_dir}"
        )
    return artifact


def _load_temperature(model_dir: Path, *, arm: str) -> dict:
    """Load a flat model directory's temperature JSON object.

    Args:
        model_dir: The flat model directory.
        arm: The arm name for error messages.

    Returns:
        The parsed temperature artifact dict.

    Raises:
        ValueError: If the file is malformed or not a JSON object.
        FileNotFoundError / OSError: Propagated from the read.
    """
    return _read_json_object(
        model_dir / shadow_era.TEMPERATURE_FILENAME,
        context=f"{arm}: temperature_scaling_model.json",
    )


def validate_arms(
    dirs: Mapping[str, Path | str],
    output_dir: Path | str,
    version: str,
) -> dict:
    """Validate all three model directories against their provenance.

    Implements every artifact-identity check in the task plan (A3):
    each shadow file sha256 against its ``shadow_provenance.json``; the
    live file sha256 values against the provenance live fields; the
    provenance ``live_model_version`` against the live
    ``model_provenance.json`` ``git_sha``; the provenance
    ``live_training_set_sha256`` against the ``training_set.json``
    sidecar; ``n_train == 1071`` in both provenance files and the live
    ordinal artifact; the era-config hash against
    ``shadow_era._era_config_sha256()``; and the lane invariants
    (``era_d00`` policy ``era/0.0`` and form ``m48_sep_wide``;
    ``l0p1_last2`` policy ``None``, lambda ``0.1``, temperature equal
    to provenance within 1e-12 and procedure ``oof_last2``).

    Args:
        dirs: Mapping from arm name (a key of :data:`ARMS`) to its flat
            model directory path.
        output_dir: The parent directory holding the live version
            subdirectory (with ``model_provenance.json`` and
            ``training_set.json``).
        version: The live dataset version subdirectory name.

    Returns:
        A dict keyed by arm name. Each arm block holds its model-form
        name, lambda, map policy, temperature, ``n_calibration``,
        ``trained_at``, file sha256 values and provenance summary (the
        live block also records ``model_version`` and the training-set
        sha; shadow blocks include their full provenance dict).

    Raises:
        ValueError: If any artifact, provenance field, hash, training
            set binding or lane invariant fails its check; the message
            names the arm and the field.
        FileNotFoundError: If a required model/provenance file is
            missing (propagated with an arm/field message where it is
            raised inside validation).
        OSError: On another file-read failure (propagated).
    """
    output_dir = Path(output_dir)
    live_dir = Path(dirs["live"])
    live_version_dir = output_dir / version

    live_prov = _read_json_object(
        live_version_dir / "model_provenance.json",
        context="live: model_provenance.json",
    )
    live_git_sha = _require_field(
        live_prov,
        "git_sha",
        arm="live",
        field_context="model_provenance.json",
    )
    live_trained_at = _require_field(
        live_prov,
        "trained_at",
        arm="live",
        field_context="model_provenance.json",
    )
    sidecar = check_training_set.read_sidecar(
        live_version_dir / check_training_set.TRAINING_SET_FILENAME
    )
    if sidecar is None:
        raise ValueError(
            "live: training_set.json is missing under "
            f"{live_version_dir}"
        )
    training_sha = sidecar["sha256"]
    era_sha = shadow_era._era_config_sha256()

    live_files = {
        name: live_dir / name
        for name in (
            shadow_era.ORDINAL_FILENAME,
            shadow_era.TEMPERATURE_FILENAME,
            shadow_era.MODEL_FORM_FILENAME,
        )
    }
    live_hashes = {
        key: _file_sha256(path) for key, path in live_files.items()
    }
    live_form = _load_model_form(live_dir, arm="live")
    live_temp = _load_temperature(live_dir, arm="live")
    live_ordinal = _read_json_object(
        live_files[shadow_era.ORDINAL_FILENAME],
        context="live: ordinal_logit_model.json",
    )
    _require_equal(
        live_ordinal.get("n_train"),
        EXPECTED_N_TRAIN,
        arm="live",
        field="ordinal_logit_model.n_train",
    )
    _require_equal(
        live_ordinal.get("converged"),
        True,
        arm="live",
        field="ordinal_logit_model.converged",
    )

    result: dict = {
        "live": {
            "dir": str(live_dir),
            "model_form": live_form["model_form"]["name"],
            "l2_lambda": float(
                live_form["model_form"].get("l2_lambda")
            )
            if live_form["model_form"].get("l2_lambda") is not None
            else None,
            "map_scope_policy": _policy_to_dict(
                evaluate.model_form_map_scope_policy(live_form)
            ),
            "temperature": float(
                _require_field(
                    live_temp,
                    "temperature",
                    arm="live",
                    field_context="temperature_scaling_model.json",
                )
            ),
            "n_calibration": int(
                _require_field(
                    live_temp,
                    "n_calibration",
                    arm="live",
                    field_context="temperature_scaling_model.json",
                )
            ),
            "trained_at": live_trained_at,
            "model_version": live_git_sha,
            "training_set_sha256": training_sha,
            "file_sha256": {
                shadow_era.ORDINAL_FILENAME: live_hashes[
                    shadow_era.ORDINAL_FILENAME
                ],
                shadow_era.TEMPERATURE_FILENAME: live_hashes[
                    shadow_era.TEMPERATURE_FILENAME
                ],
                shadow_era.MODEL_FORM_FILENAME: live_hashes[
                    shadow_era.MODEL_FORM_FILENAME
                ],
            },
            "model_provenance": live_prov,
        }
    }

    for arm in ("era_d00", "l0p1_last2"):
        model_dir = Path(dirs[arm])
        prov = _read_json_object(
            model_dir / shadow_era.PROVENANCE_FILENAME,
            context=f"{arm}: shadow_provenance.json",
        )
        form = _load_model_form(model_dir, arm=arm)
        temp = _load_temperature(model_dir, arm=arm)
        ordinal = _read_json_object(
            model_dir / shadow_era.ORDINAL_FILENAME,
            context=f"{arm}: ordinal_logit_model.json",
        )
        form_hashes = {
            shadow_era.ORDINAL_FILENAME: _file_sha256(
                model_dir / shadow_era.ORDINAL_FILENAME
            ),
            shadow_era.TEMPERATURE_FILENAME: _file_sha256(
                model_dir / shadow_era.TEMPERATURE_FILENAME
            ),
            shadow_era.MODEL_FORM_FILENAME: _file_sha256(
                model_dir / shadow_era.MODEL_FORM_FILENAME
            ),
        }
        _require_equal(
            form_hashes[shadow_era.ORDINAL_FILENAME],
            _require_field(
                prov,
                "shadow_ordinal_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            arm=arm,
            field="shadow_ordinal_sha256",
        )
        _require_equal(
            form_hashes[shadow_era.TEMPERATURE_FILENAME],
            _require_field(
                prov,
                "shadow_temperature_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            arm=arm,
            field="shadow_temperature_sha256",
        )
        _require_equal(
            form_hashes[shadow_era.MODEL_FORM_FILENAME],
            _require_field(
                prov,
                "shadow_model_form_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            arm=arm,
            field="shadow_model_form_sha256",
        )
        _require_equal(
            live_hashes[shadow_era.ORDINAL_FILENAME],
            _require_field(
                prov,
                "live_ordinal_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            arm=arm,
            field="live_ordinal_sha256",
        )
        _require_equal(
            live_hashes[shadow_era.TEMPERATURE_FILENAME],
            _require_field(
                prov,
                "live_temperature_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            arm=arm,
            field="live_temperature_sha256",
        )
        _require_equal(
            live_hashes[shadow_era.MODEL_FORM_FILENAME],
            _require_field(
                prov,
                "live_model_form_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            arm=arm,
            field="live_model_form_sha256",
        )
        _require_equal(
            _require_field(
                prov,
                "live_model_version",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            live_git_sha,
            arm=arm,
            field="live_model_version",
        )
        _require_equal(
            _require_field(
                prov,
                "live_training_set_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            training_sha,
            arm=arm,
            field="live_training_set_sha256",
        )
        _require_equal(
            _require_field(
                prov,
                "n_train",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            EXPECTED_N_TRAIN,
            arm=arm,
            field="n_train",
        )
        _require_equal(
            _require_field(
                prov,
                "era_config_sha256",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            era_sha,
            arm=arm,
            field="era_config_sha256",
        )
        lane = shadow_era.LANES[arm]
        policy = evaluate.model_form_map_scope_policy(form)
        form_name = form["model_form"]["name"]
        if arm == "era_d00":
            expected_policy = shadow_era.SHADOW_POLICY
            if policy != expected_policy:
                raise ValueError(
                    f"{arm}: map_scope_policy is "
                    f"{_policy_to_dict(policy)!r}, expected "
                    f"{_policy_to_dict(expected_policy)!r}"
                )
            _require_equal(
                form_name,
                "m48_sep_wide",
                arm=arm,
                field="model_form.name",
            )
        else:
            if policy is not None:
                raise ValueError(
                    f"{arm}: map_scope_policy must be None, got "
                    f"{_policy_to_dict(policy)!r}"
                )
            raw_lambda = form["model_form"].get("l2_lambda")
            _require_equal(
                raw_lambda,
                lane.l2_lambda,
                arm=arm,
                field="model_form.l2_lambda",
            )
            _require_equal(
                form_name,
                lane.model_form,
                arm=arm,
                field="model_form.name",
            )
            prov_t = _require_field(
                prov,
                "temperature",
                arm=arm,
                field_context="shadow_provenance.json",
            )
            if (
                isinstance(prov_t, bool)
                or not isinstance(prov_t, (int, float))
            ):
                raise ValueError(
                    f"{arm}: shadow_provenance.temperature is not "
                    f"numeric: {prov_t!r}"
                )
            temp_t = _require_field(
                temp,
                "temperature",
                arm=arm,
                field_context="temperature_scaling_model.json",
            )
            _require_field(
                temp,
                "n_calibration",
                arm=arm,
                field_context="temperature_scaling_model.json",
            )
            if abs(float(temp_t) - float(prov_t)) > 1e-12:
                raise ValueError(
                    f"{arm}: temperature mismatch: "
                    "temperature_scaling_model.json="
                    f"{float(temp_t)!r} vs provenance="
                    f"{float(prov_t)!r}"
                )
            _require_equal(
                _require_field(
                    prov,
                    "temperature_procedure",
                    arm=arm,
                    field_context="shadow_provenance.json",
                ),
                "oof_last2",
                arm=arm,
                field="temperature_procedure",
            )
        _require_equal(
            ordinal.get("n_train"),
            1071,
            arm=arm,
            field="ordinal_logit_model.n_train",
        )
        result[arm] = {
            "dir": str(model_dir),
            "model_form": form_name,
            "l2_lambda": float(form["model_form"]["l2_lambda"])
            if form["model_form"].get("l2_lambda") is not None
            else None,
            "map_scope_policy": _policy_to_dict(policy),
            "temperature": float(
                _require_field(
                    temp,
                    "temperature",
                    arm=arm,
                    field_context="temperature_scaling_model.json",
                )
            ),
            "n_calibration": int(
                _require_field(
                    temp,
                    "n_calibration",
                    arm=arm,
                    field_context="temperature_scaling_model.json",
                )
            ),
            "trained_at": _require_field(
                prov,
                "trained_at",
                arm=arm,
                field_context="shadow_provenance.json",
            ),
            "file_sha256": form_hashes,
            "shadow_provenance": prov,
        }
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the evaluate_shadow_test_split.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with: ``version`` (default
        ``"world"``); ``output_dir`` (default :data:`DEFAULT_OUTPUT_DIR`);
        ``live_dir`` / ``era_dir`` / ``l0p1_dir`` (model directories,
        defaulting to ``<output-dir>/<version>``,
        ``<output-dir>/shadow_era_d00`` and
        ``<output-dir>/shadow_l0p1_last2``); ``tier2_dir`` (default
        ``<output-dir>/tier2`` when ``None``); ``draws`` (default
        :data:`BOOTSTRAP_DRAWS`); ``seed`` (default
        :data:`BOOTSTRAP_SEED`); ``series_n_samples`` (default
        :data:`SERIES_N_SAMPLES`); ``series_seed`` (default
        :data:`SERIES_SEED`); ``skip_series`` and
        ``no_cold_start_prior`` flags; and ``report_path`` /
        ``predictions_path`` (defaulting to
        ``<output-dir>/<version>/shadow_test_split_report.json`` and
        ``.../shadow_test_split_predictions.parquet``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard behavior).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Descriptively score the live model and the two shadow "
            "models on the same 197-map world test split."
        )
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_DIR_NAMES["live"],
        help="dataset version subdirectory name (default: world)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=(
            "parent directory the version and shadow subdirectories "
            "live under (default: data)"
        ),
    )
    parser.add_argument(
        "--live-dir",
        default=None,
        help=(
            "live flat model directory (default: "
            "<output-dir>/<version>)"
        ),
    )
    parser.add_argument(
        "--era-dir",
        default=None,
        help=(
            "era_d00 flat model directory (default: "
            f"<output-dir>/{DEFAULT_DIR_NAMES['era_d00']})"
        ),
    )
    parser.add_argument(
        "--l0p1-dir",
        default=None,
        help=(
            "l0p1_last2 flat model directory (default: "
            f"<output-dir>/{DEFAULT_DIR_NAMES['l0p1_last2']})"
        ),
    )
    parser.add_argument(
        "--tier2-dir",
        default=None,
        help=(
            "directory holding the compact tier-2 artifact "
            "(default: <output-dir>/tier2)"
        ),
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=BOOTSTRAP_DRAWS,
        help=(
            "bootstrap draws for paired deltas and diagnostics "
            f"(default: {BOOTSTRAP_DRAWS})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help=(
            "bootstrap seed for paired deltas and diagnostics "
            f"(default: {BOOTSTRAP_SEED})"
        ),
    )
    parser.add_argument(
        "--series-n-samples",
        type=int,
        default=SERIES_N_SAMPLES,
        help=(
            "veto-walk samples per series "
            f"(default: {SERIES_N_SAMPLES})"
        ),
    )
    parser.add_argument(
        "--series-seed",
        type=int,
        default=SERIES_SEED,
        help=(
            "veto-walk RNG seed, fresh per arm "
            f"(default: {SERIES_SEED})"
        ),
    )
    parser.add_argument(
        "--skip-series",
        action="store_true",
        help="skip series scoring and report map metrics only",
    )
    parser.add_argument(
        "--no-cold-start-prior",
        action="store_true",
        help=(
            "diagnostic only: score all arms flat (no in-corpus "
            "cold-start priors)"
        ),
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help=(
            "report JSON output path (default: "
            "<output-dir>/<version>/shadow_test_split_report.json)"
        ),
    )
    parser.add_argument(
        "--predictions-path",
        default=None,
        help=(
            "predictions parquet output path (default: "
            "<output-dir>/<version>/shadow_test_split_predictions.parquet)"
        ),
    )
    args = parser.parse_args(argv)
    if args.live_dir is None:
        args.live_dir = str(
            Path(args.output_dir) / args.version
        )
    if args.era_dir is None:
        args.era_dir = str(
            Path(args.output_dir) / DEFAULT_DIR_NAMES["era_d00"]
        )
    if args.l0p1_dir is None:
        args.l0p1_dir = str(
            Path(args.output_dir) / DEFAULT_DIR_NAMES["l0p1_last2"]
        )
    if args.tier2_dir is None:
        args.tier2_dir = str(Path(args.output_dir) / "tier2")
    if args.report_path is None:
        args.report_path = str(
            Path(args.output_dir)
            / args.version
            / REPORT_FILENAME
        )
    if args.predictions_path is None:
        args.predictions_path = str(
            Path(args.output_dir)
            / args.version
            / PREDICTIONS_FILENAME
        )
    return args


def write_report_atomic(report: dict, path: Path | str) -> None:
    """Write a JSON report atomically with sorted keys and indent 2.

    Serializes with ``json.dumps(report, indent=2, sort_keys=True)``
    plus a trailing newline, writes to a temporary file in the target
    directory, fsyncs it and ``os.replace``s it onto the destination,
    cleaning up the temporary file on failure.

    Args:
        report: The JSON-serializable report dict.
        path: The destination path; its parent directory is created if
            missing.

    Returns:
        None.

    Raises:
        TypeError: If ``report`` is not JSON-serializable (propagated
            from ``json.dumps``).
        OSError: If the directory/temp file cannot be created or the
            replace fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, sort_keys=True) + "\n"
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if fd is not None:
            os.close(fd)
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except FileNotFoundError:
                pass


def make_bootstrap_draws(
    match_ids: Sequence[object], draws: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the shared match-cluster bootstrap draw tuple.

    Thin wrapper around
    :func:`evaluation.region_splits.make_cluster_draws` so every
    paired delta and binary diagnostic in this driver uses the same
    primitive.

    Args:
        match_ids: The per-row match id cluster labels.
        draws: Number of bootstrap draws (>= 1).
        seed: RNG seed for the draw matrix.

    Returns:
        The ``(inverse, counts, idx)`` tuple from
        :func:`make_cluster_draws`.

    Raises:
        ValueError: If ``draws < 1`` or ``match_ids`` is empty
            (propagated).
    """
    return region_splits.make_cluster_draws(match_ids, draws, seed)


def paired_delta_block(
    loss_arm: Sequence[float],
    loss_live: Sequence[float],
    draw: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    """Compute one paired cluster-bootstrap delta with its SE.

    Args:
        loss_arm: Per-row losses of the candidate arm.
        loss_live: Per-row losses of the live reference arm, aligned.
        draw: The ``(inverse, counts, idx)`` tuple from
            :func:`make_bootstrap_draws`.

    Returns:
        The :func:`paired_bootstrap_delta` dict (keys ``point``,
        ``mean``, ``ci95_low``, ``ci95_high``, ``p_delta_lt_0``) plus
        ``se`` computed by
        :func:`drivers.tune_temporal_policy._standard_error`.

    Raises:
        ValueError: If the loss arrays are empty, differ in length, or
            fail validation (propagated).
    """
    inverse, counts, idx = draw
    result = region_splits.paired_bootstrap_delta(
        loss_arm, loss_live, inverse, counts, idx
    )
    result["se"] = tune._standard_error(result)
    return result


def _favourite_sides(p_a: np.ndarray) -> np.ndarray:
    """Classify each map's favourite side from ``p_A``.

    Args:
        p_a: Per-map predicted P(side A wins).

    Returns:
        An integer array: ``1`` when ``p_a > 0.5`` (side A favourite),
        ``-1`` when ``p_a < 0.5`` (side B favourite), ``0`` on an exact
        0.5 tie (no favourite).

    Raises:
        Nothing.
    """
    return np.where(p_a > 0.5, 1, np.where(p_a < 0.5, -1, 0))


def _shift_stats(
    p_a_arm: np.ndarray, p_a_live: np.ndarray
) -> dict:
    """Compute descriptive P(A) shift statistics vs the live arm.

    Args:
        p_a_arm: Per-map predicted P(A) of the candidate arm.
        p_a_live: Per-map predicted P(A) of the live arm, aligned.

    Returns:
        A dict with ``mean_abs_delta_p_a_vs_live``,
        ``max_abs_delta_p_a_vs_live`` and
        ``n_favourite_differs_vs_live`` (maps where both arms have a
        favourite and the favourite side differs).

    Raises:
        ValueError: If the arrays differ in shape.
    """
    if p_a_arm.shape != p_a_live.shape:
        raise ValueError(
            "p_a_arm and p_a_live must have the same shape, got "
            f"{p_a_arm.shape} and {p_a_live.shape}"
        )
    diff = np.abs(p_a_arm - p_a_live)
    side_arm = _favourite_sides(p_a_arm)
    side_live = _favourite_sides(p_a_live)
    differs = (
        (side_arm != 0) & (side_live != 0) & (side_arm != side_live)
    )
    return {
        "mean_abs_delta_p_a_vs_live": float(np.mean(diff)),
        "max_abs_delta_p_a_vs_live": float(np.max(diff)),
        "n_favourite_differs_vs_live": int(np.sum(differs)),
    }


def _load_veto_predictors(
    live_dir: Path,
) -> dict:
    """Load the shared Stage-1 ban/pick veto-step predictors.

    Reads ``conditional_logit_ban_model.json`` and
    ``conditional_logit_pick_model.json`` from the live flat model
    directory and builds their ``make_veto_step_predictor_fn``
    closures.

    Args:
        live_dir: The live flat model directory holding the two
            conditional-logit model JSONs.

    Returns:
        A dict ``{"ban": fn, "pick": fn}`` of veto-step predictors.

    Raises:
        FileNotFoundError: If either model JSON is missing
            (propagated).
        ValueError / KeyError: If a model artifact is malformed
            (propagated from ``from_dict``).
        OSError: On another read failure (propagated).
    """
    ban = conditional_logit_ban.from_dict(
        _read_json_object(
            live_dir / "conditional_logit_ban_model.json",
            context="live: conditional_logit_ban_model.json",
        )
    )
    pick = conditional_logit_pick.from_dict(
        _read_json_object(
            live_dir / "conditional_logit_pick_model.json",
            context="live: conditional_logit_pick_model.json",
        )
    )
    return {
        "ban": conditional_logit_ban.make_veto_step_predictor_fn(ban),
        "pick": conditional_logit_pick.make_veto_step_predictor_fn(pick),
    }


def _collect_input_sha256(
    dirs: Mapping[str, Path | str],
    output_dir: Path,
    version: str,
) -> dict:
    """Collect SHA-256 hashes of every input file the run reads.

    Args:
        dirs: Mapping from arm name to its flat model directory.
        output_dir: The parent data directory.
        version: The dataset version subdirectory name.

    Returns:
        A dict mapping stable logical keys (e.g.
        ``"live/ordinal_logit_model.json"``,
        ``"tables/matches.parquet"``) to lowercase hex SHA-256 values.
        Missing optional files are omitted rather than raising.

    Raises:
        OSError: On an unexpected read failure other than a missing
            file.
    """
    hashes: dict[str, str] = {}
    live_dir = Path(dirs["live"])
    for name in _LIVE_MODEL_FILES:
        path = live_dir / name
        if path.exists():
            hashes[f"live/{name}"] = _file_sha256(path)
    for name in ("model_provenance.json", "training_set.json"):
        path = output_dir / version / name
        if path.exists():
            hashes[f"live/{name}"] = _file_sha256(path)
    for arm in ("era_d00", "l0p1_last2"):
        model_dir = Path(dirs[arm])
        for name in _SHADOW_MODEL_FILES:
            path = model_dir / name
            if path.exists():
                hashes[f"{arm}/{name}"] = _file_sha256(path)
    for name in _INPUT_TABLE_FILES:
        path = output_dir / version / name
        if path.exists():
            hashes[f"tables/{name}"] = _file_sha256(path)
    return hashes


def _git_head() -> str:
    """Return the current repository HEAD commit hash, or ``"unknown"``.

    Used to stamp the report's ``head_before`` with the commit the
    scoring run started from. Failures (no git binary, not a git
    repository) return ``"unknown"`` rather than failing a scoring run.

    Args:
        Nothing.

    Returns:
        The 40-character HEAD hash, or ``"unknown"``.

    Raises:
        Nothing.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    value = proc.stdout.strip()
    return value if value else "unknown"


def _check_tables_match_training_set(
    matches_df: pd.DataFrame,
    output_dir: Path,
    version: str,
) -> None:
    """Check the loaded matches table matches ``training_set.json``.

    Args:
        matches_df: The loaded (identity-rekeyed) matches table.
        output_dir: The parent data directory.
        version: The dataset version subdirectory name.

    Returns:
        None.

    Raises:
        ValueError: If the sidecar is missing or its match-id sha does
            not equal the hash of the current table's match ids.
        OSError / KeyError: Propagated from the sidecar read or the
            match-id extraction.
    """
    sidecar = check_training_set.read_sidecar(
        output_dir
        / version
        / check_training_set.TRAINING_SET_FILENAME
    )
    if sidecar is None:
        raise ValueError(
            "training_set.json is missing under "
            f"{output_dir / version}"
        )
    current_sha = check_training_set.match_ids_sha256(
        check_training_set.current_match_ids(matches_df)
    )
    if current_sha != sidecar["sha256"]:
        raise ValueError(
            "matches table does not match training_set.json: current "
            f"match-id sha256 {current_sha!r} != sidecar "
            f"{sidecar['sha256']!r}"
        )


def _map_loss_arrays(
    scored: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extract probability, outcome and per-row loss arrays.

    Args:
        scored: A scored map table from
            :func:`evaluation.harness.score_held_out_maps`.

    Returns:
        A ``(probs, y, losses)`` tuple where ``probs`` is an
        ``(n, 4)`` float array in :data:`harness.OUTCOME_LABELS` order,
        ``y`` is an ``(n,)`` int outcome-ordinal array and ``losses``
        is the :func:`evaluation.region_splits.map_row_losses` mapping.

    Raises:
        ValueError / KeyError: Propagated from the array extraction or
            :func:`map_row_losses`.
    """
    probs = scored[list(harness.PREDICTION_COLUMNS)].to_numpy(
        dtype=float
    )
    y = scored["outcome_ordinal"].to_numpy(dtype=int)
    losses = region_splits.map_row_losses(probs, y)
    return probs, y, losses


def _build_predictions_frame(
    scored_by_arm: Mapping[str, pd.DataFrame],
    probs_by_arm: Mapping[str, np.ndarray],
    losses_by_arm: Mapping[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Assemble the long per-(arm, map) predictions table.

    Args:
        scored_by_arm: Mapping from arm name to its scored map table.
        probs_by_arm: Mapping from arm name to its ``(n, 4)``
            probability array.
        losses_by_arm: Mapping from arm name to its
            :func:`map_row_losses` dict.

    Returns:
        A ``pandas.DataFrame`` with one row per (arm, map) carrying the
        arm name, keys (``match_id``, ``map_index``, ``date``,
        ``team1_id``, ``team2_id``, ``map_name``), outcome
        ``outcome_ordinal``, the four probability columns, ``p_a``,
        ``log_loss``, ``rps``, ``binary_log_loss`` and
        ``accuracy_loss`` (``1 - marginal_correct``).

    Raises:
        KeyError: If a scored table lacks a required column.
        ValueError: If an arm's array lengths disagree.
    """
    frames: list[pd.DataFrame] = []
    for arm in ARMS:
        scored = scored_by_arm[arm]
        probs = probs_by_arm[arm]
        losses = losses_by_arm[arm]
        if len(scored) != probs.shape[0] or len(scored) != len(
            losses["map_log_loss"]
        ):
            raise ValueError(
                f"{arm}: scored frame and loss arrays have different "
                "lengths"
            )
        accuracy_loss = (
            1.0 - scored["marginal_correct"].to_numpy(dtype=float)
        )
        frame = pd.DataFrame(
            {
                "arm": [arm] * len(scored),
                "match_id": scored["match_id"].to_numpy(),
                "map_index": scored["map_index"].to_numpy(),
                "date": scored["date"].to_numpy(),
                "team1_id": scored["team1_id"].to_numpy(),
                "team2_id": scored["team2_id"].to_numpy(),
                "map_name": scored["map_name"].to_numpy(),
                "outcome_ordinal": scored[
                    "outcome_ordinal"
                ].to_numpy(dtype=int),
                "p_a_regulation": probs[:, 0],
                "p_a_ot": probs[:, 1],
                "p_b_ot": probs[:, 2],
                "p_b_regulation": probs[:, 3],
                "p_a": probs[:, 0] + probs[:, 1],
                "log_loss": losses["map_log_loss"],
                "rps": losses["map_rps"],
                "binary_log_loss": losses["map_binary_log_loss"],
                "accuracy_loss": accuracy_loss,
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the shadow test-split scoring end to end.

    Logging is configured first. The arm directories are validated
    (:func:`validate_arms`), the input sha256 map and starting commit
    are captured, the five tables are loaded through the same helpers
    as ``drivers.evaluate`` (and checked against ``training_set.json``),
    the cold-start priors are computed once (raising if the soft helper
    returns ``None`` unless flat scoring was explicitly requested), and
    every arm is scored on the held-out map split with
    :func:`evaluation.harness.score_held_out_maps` and
    :func:`evaluation.harness.build_evaluation_report`. Unless
    ``--skip-series`` is set, every arm is then scored on the held-out
    series with the shared Stage-1 ban/pick predictors, a fresh memoised
    map-fn wrapper per arm and a fresh RNG seeded with
    ``--series-seed``. Paired deltas, calibration slopes and sharpness
    diagnostics are computed with the pre-registered seed and draws,
    then the report JSON (atomic) and predictions Parquet are written
    and one summary line is logged per arm.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` always; hard failures raise instead.

    Raises:
        ValueError: On any artifact/provenance validation failure,
            priors unavailability without ``--no-cold-start-prior``,
            model-loading ``None``, arm key/outcome misalignment, or
            any metric/bootstrap validation failure.
        FileNotFoundError / OSError: If a required input table, model
            file or output path is missing/unwritable.
        TypeError / KeyError: Propagated from model loading and the
            evaluation helpers on malformed inputs.
    """
    started = time.perf_counter()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    version = args.version
    dirs = {
        "live": Path(args.live_dir),
        "era_d00": Path(args.era_dir),
        "l0p1_last2": Path(args.l0p1_dir),
    }
    head_before = _git_head()
    provenance = validate_arms(dirs, output_dir, version)
    inputs_sha256 = _collect_input_sha256(dirs, output_dir, version)
    logger.info(
        "validated three arms (live %s, era_d00 %s, l0p1_last2 %s)",
        provenance["live"]["model_version"],
        provenance["era_d00"]["file_sha256"][
            shadow_era.ORDINAL_FILENAME
        ][:8],
        provenance["l0p1_last2"]["file_sha256"][
            shadow_era.ORDINAL_FILENAME
        ][:8],
    )

    matches_df = evaluate.load_feature_matches_table(output_dir, version)
    maps_df = evaluate.load_maps_table(output_dir, version)
    labels_df = evaluate.load_labels_table(output_dir, version)
    splits_df = evaluate.load_splits_table(output_dir, version)
    pms_df = evaluate.load_player_map_stats_table(output_dir, version)
    _check_tables_match_training_set(matches_df, output_dir, version)

    priors = None
    if not args.no_cold_start_prior:
        priors = cold_start_priors.in_corpus_initial_ratings_soft(
            matches_df,
            maps_df,
            pms_df,
            Path(args.tier2_dir),
            context="evaluate_shadow_test_split",
        )
        if priors is None:
            raise ValueError(
                "cold-start priors came back None; refusing to fall "
                "back to flat scoring (use --no-cold-start-prior only "
                "for diagnostics)"
            )
    cold_block = {
        "applied": bool(priors),
        "n_keys": len(priors or {}),
    }
    logger.info(
        "cold_start_priors applied=%s n_keys=%d",
        cold_block["applied"],
        cold_block["n_keys"],
    )

    held_out = harness.build_held_out_maps(
        matches_df, maps_df, labels_df, splits_df, split="test"
    )
    dates = asof.parse_date_column(held_out["date"])
    test_start_date = str(dates.min().date())
    n_maps = len(held_out)
    n_matches = int(held_out["match_id"].nunique())

    map_model_fns: dict = {}
    scored_by_arm: dict[str, pd.DataFrame] = {}
    probs_by_arm: dict[str, np.ndarray] = {}
    losses_by_arm: dict[str, dict[str, np.ndarray]] = {}
    map_reports: dict[str, dict] = {}
    map_runtime: dict[str, float] = {}
    reference_keys = None
    reference_y = None
    for arm in ARMS:
        arm_started = time.perf_counter()
        model_fn = evaluate.model_form_model_fn_from_dir(
            dirs[arm], pms_df, initial_ratings=priors
        )
        if model_fn is None:
            raise ValueError(
                f"{arm}: model_form_model_fn_from_dir returned None "
                f"for {dirs[arm]}"
            )
        map_model_fns[arm] = model_fn
        scored = harness.score_held_out_maps(
            model_fn, held_out, matches_df, maps_df
        )
        report = harness.build_evaluation_report(scored)
        keys = list(
            zip(
                scored["match_id"].tolist(),
                scored["map_index"].to_numpy(dtype=int).tolist(),
            )
        )
        y = scored["outcome_ordinal"].to_numpy(dtype=int)
        if reference_keys is None:
            reference_keys = keys
            reference_y = y
        else:
            if keys != reference_keys:
                raise ValueError(
                    f"{arm}: held-out map (match_id, map_index) key "
                    "order differs from live"
                )
            if not np.array_equal(y, reference_y):
                raise ValueError(
                    f"{arm}: outcome_ordinal differs from live"
                )
        probs, _y_arr, losses = _map_loss_arrays(scored)
        scored_by_arm[arm] = scored
        probs_by_arm[arm] = probs
        losses_by_arm[arm] = losses
        map_reports[arm] = report
        map_runtime[arm] = time.perf_counter() - arm_started
        logger.info(
            "map arm %s: %d maps, ll4=%.6f rps=%.6f binll=%.6f "
            "acc=%.6f (%.1fs)",
            arm,
            report["n_eval"],
            report["mean_log_loss"],
            report["mean_rps"],
            float(losses["map_binary_log_loss"].mean()),
            report["marginal_binary_accuracy"],
            map_runtime[arm],
        )

    match_ids = scored_by_arm["live"]["match_id"].tolist()
    map_draw = make_bootstrap_draws(
        match_ids, args.draws, args.seed
    )
    live_probs = probs_by_arm["live"]
    live_p_a = live_probs[:, 0] + live_probs[:, 1]
    live_y = scored_by_arm["live"]["outcome_ordinal"].to_numpy(
        dtype=int
    )
    live_acc_loss = (
        1.0
        - scored_by_arm["live"]["marginal_correct"].to_numpy(
            dtype=float
        )
    )
    map_diagnostics: dict[str, dict] = {}
    for arm in ARMS:
        arm_probs = probs_by_arm[arm]
        p_a = arm_probs[:, 0] + arm_probs[:, 1]
        boot = (
            evaluate_model_scale_bootstrap(
                p_a,
                live_y < 2,
                match_ids,
                draws=args.draws,
                seed=args.seed,
                reference_p_a=live_p_a,
            )
        )
        map_diagnostics[arm] = boot

    scored_series_by_arm: dict[str, pd.DataFrame] = {}
    series_groups_report: dict[str, dict] = {}
    series_runtime: dict[str, float] = {}
    memo_stats: dict[str, dict] = {}
    n_series = None
    n_series_total = None
    if not args.skip_series:
        predictors = _load_veto_predictors(dirs["live"])
        held_out_series = series_evaluation.build_held_out_series(
            matches_df, maps_df, splits_df, split="test"
        )
        series_keys = held_out_series["match_id"].tolist()
        reference_series_keys = None
        for arm in ARMS:
            series_started = time.perf_counter()
            memo_fn = evaluate_series._memoize_map_model_fn(
                map_model_fns[arm]
            )
            rng = np.random.default_rng(args.series_seed)
            series_fn = (
                veto_marginalized_series.make_series_model_fn(
                    memo_fn,
                    predictors,
                    n_samples=args.series_n_samples,
                    rng=rng,
                )
            )
            scored_series = series_evaluation.score_held_out_series(
                series_fn,
                held_out_series,
                matches_df,
                maps_df,
            )
            arm_series_keys = scored_series["match_id"].tolist()
            if reference_series_keys is None:
                reference_series_keys = arm_series_keys
            elif arm_series_keys != reference_series_keys:
                raise ValueError(
                    f"{arm}: held-out series match_id order differs "
                    "from live"
                )
            if arm_series_keys != series_keys:
                raise ValueError(
                    f"{arm}: scored series order differs from the "
                    "held-out series table"
                )
            scored_series_by_arm[arm] = scored_series
            memo_stats[arm] = dict(memo_fn.cache_stats)
            series_runtime[arm] = (
                time.perf_counter() - series_started
            )
            logger.info(
                "series arm %s: %d series, memo hits=%d misses=%d "
                "(%.1fs)",
                arm,
                len(scored_series),
                memo_stats[arm]["hits"],
                memo_stats[arm]["misses"],
                series_runtime[arm],
            )
        multi = series_evaluation.build_series_multi_arm_report(
            scored_series_by_arm, baseline_arm="live"
        )
        for arm in ARMS:
            series_groups_report[arm] = multi[arm]
        bo3_live = series_groups_report["live"].get("Bo3")
        if bo3_live is None:
            raise ValueError(
                "live: series report has no Bo3 group; the "
                "metrics_summary aggregate requires Bo3"
            )
        n_series = int(bo3_live["n_eval"])
        n_series_total = int(
            series_groups_report["live"]["n_eval_total"]
        )
    else:
        logger.info("series scoring skipped (--skip-series)")

    paired: dict[str, dict] = {}
    descriptors: dict[str, dict] = {}
    for arm in ("era_d00", "l0p1_last2"):
        arm_descriptors = _shift_stats(
            probs_by_arm[arm][:, 0] + probs_by_arm[arm][:, 1],
            live_p_a,
        )
        descriptors[arm] = arm_descriptors
        arm_losses = losses_by_arm[arm]
        live_losses = losses_by_arm["live"]
        arm_acc_loss = (
            1.0
            - scored_by_arm[arm]["marginal_correct"].to_numpy(
                dtype=float
            )
        )
        map_deltas = {
            "ll4": paired_delta_block(
                arm_losses["map_log_loss"],
                live_losses["map_log_loss"],
                map_draw,
            ),
            "rps": paired_delta_block(
                arm_losses["map_rps"],
                live_losses["map_rps"],
                map_draw,
            ),
            "binll": paired_delta_block(
                arm_losses["map_binary_log_loss"],
                live_losses["map_binary_log_loss"],
                map_draw,
            ),
            "accuracy": paired_delta_block(
                arm_acc_loss, live_acc_loss, map_draw
            ),
        }
        series_deltas = None
        if not args.skip_series:
            bo3_mask_live = (
                scored_series_by_arm["live"]["best_of"] == "Bo3"
            )
            bo3_mask_arm = (
                scored_series_by_arm[arm]["best_of"] == "Bo3"
            )
            live_bo3 = scored_series_by_arm["live"][
                bo3_mask_live
            ]
            arm_bo3 = scored_series_by_arm[arm][bo3_mask_arm]
            if list(arm_bo3["match_id"]) != list(live_bo3["match_id"]):
                raise ValueError(
                    f"{arm}: Bo3 series match_id order differs from live"
                )
            series_draw = make_bootstrap_draws(
                live_bo3["match_id"].tolist(),
                args.draws,
                args.seed,
            )
            series_deltas = {
                "ll": paired_delta_block(
                    arm_bo3["log_loss"].to_numpy(dtype=float),
                    live_bo3["log_loss"].to_numpy(dtype=float),
                    series_draw,
                ),
                "rps": paired_delta_block(
                    arm_bo3["rps"].to_numpy(dtype=float),
                    live_bo3["rps"].to_numpy(dtype=float),
                    series_draw,
                ),
                "accuracy": paired_delta_block(
                    1.0
                    - arm_bo3["marginal_correct"].to_numpy(
                        dtype=float
                    ),
                    1.0
                    - live_bo3["marginal_correct"].to_numpy(
                        dtype=float
                    ),
                    series_draw,
                ),
            }
        paired[arm] = {
            "map": map_deltas,
            "series": series_deltas,
        }

    arms_report: dict[str, dict] = {}
    for arm in ARMS:
        report = map_reports[arm]
        boot = map_diagnostics[arm]
        arm_map = {
            "n_eval": int(report["n_eval"]),
            "mean_log_loss": float(report["mean_log_loss"]),
            "mean_rps": float(report["mean_rps"]),
            "marginal_binary_accuracy": float(
                report["marginal_binary_accuracy"]
            ),
            "ll4": float(report["mean_log_loss"]),
            "rps": float(report["mean_rps"]),
            "binll": float(
                losses_by_arm[arm]["map_binary_log_loss"].mean()
            ),
            "accuracy": float(
                report["marginal_binary_accuracy"]
            ),
            "calibration": report["calibration"],
            "most_miscalibrated_category": report[
                "most_miscalibrated_category"
            ],
            "predicted_vs_observed_ot_rate": report[
                "predicted_vs_observed_ot_rate"
            ],
            "slope": boot["slope"],
            "sharpness": boot["sharpness"],
            "ece": boot["ece"],
            "ece_point": float(boot["ece"]["point"]),
            "delta_slope": boot["delta_slope"],
            "delta_sharpness": boot["delta_sharpness"],
            "diagnostics": boot,
            "runtime_seconds": float(map_runtime[arm]),
        }
        if arm == "live":
            arm_descriptors = {
                "mean_abs_delta_p_a_vs_live": 0.0,
                "max_abs_delta_p_a_vs_live": 0.0,
                "n_favourite_differs_vs_live": 0,
            }
        else:
            arm_descriptors = descriptors[arm]
        arm_map.update(arm_descriptors)
        arm_block = {
            "provenance": provenance[arm],
            "map": arm_map,
        }
        if not args.skip_series:
            groups = series_groups_report[arm]
            bo3 = groups["Bo3"]
            arm_block["series"] = {
                "n_eval": int(bo3["n_eval"]),
                "mean_log_loss": float(bo3["mean_log_loss"]),
                "mean_rps": float(bo3["mean_rps"]),
                "marginal_binary_accuracy": float(
                    bo3["marginal_binary_accuracy"]
                ),
                "ll": float(bo3["mean_log_loss"]),
                "rps": float(bo3["mean_rps"]),
                "accuracy": float(
                    bo3["marginal_binary_accuracy"]
                ),
                "n_eval_total": int(groups["n_eval_total"]),
                "groups": {
                    key: value
                    for key, value in groups.items()
                    if key != "n_eval_total"
                },
                "memo_hits": int(memo_stats[arm]["hits"]),
                "memo_misses": int(memo_stats[arm]["misses"]),
                "runtime_seconds": float(series_runtime[arm]),
            }
        else:
            arm_block["series"] = None
        arms_report[arm] = arm_block

    runtime_seconds = time.perf_counter() - started
    report = {
        "status": "descriptive",
        "decision_use": "none",
        "split_reuse": SPLIT_REUSE_TEXT,
        "seeds": {
            "bootstrap": int(args.seed),
            "series": int(args.series_seed),
        },
        "draws": int(args.draws),
        "head_before": head_before,
        "input_sha256": inputs_sha256,
        "era_config_sha256": shadow_era._era_config_sha256(),
        "arm_dirs": {arm: str(dirs[arm]) for arm in ARMS},
        "arms": arms_report,
        "paired": paired,
        "cold_start_priors": cold_block,
        "n_maps": n_maps,
        "n_matches": n_matches,
        "test_start_date": test_start_date,
        "n_series": n_series,
        "n_series_total": n_series_total,
        "series_n_samples": (
            None if args.skip_series else int(args.series_n_samples)
        ),
        "series_skipped": bool(args.skip_series),
        "runtime_seconds": float(runtime_seconds),
    }

    predictions = _build_predictions_frame(
        scored_by_arm, probs_by_arm, losses_by_arm
    )
    write_report_atomic(report, args.report_path)
    write_parquet(predictions, Path(args.predictions_path))

    for arm in ARMS:
        arm_map = arms_report[arm]["map"]
        line = (
            f"arm {arm}: map ll4={arm_map['ll4']:.6f} "
            f"rps={arm_map['rps']:.6f} "
            f"binll={arm_map['binll']:.6f} "
            f"acc={arm_map['accuracy']:.6f}"
        )
        if not args.skip_series:
            series_block = arms_report[arm]["series"]
            line += (
                f" | series ll={series_block['ll']:.6f} "
                f"rps={series_block['rps']:.6f} "
                f"acc={series_block['accuracy']:.6f}"
            )
        logger.info(line)
    logger.info(
        "wrote %s and %s in %.1fs",
        args.report_path,
        args.predictions_path,
        runtime_seconds,
    )
    return 0


def evaluate_model_scale_bootstrap(
    p_a: Sequence[float],
    a_won: Sequence[bool],
    match_ids: Sequence[object],
    *,
    draws: int,
    seed: int,
    reference_p_a: Sequence[float] | None = None,
) -> dict:
    """Run the M56b binary calibration/sharpness bootstrap.

    Thin wrapper around
    :func:`drivers.evaluate_model_scale.bootstrap_binary_diagnostics`
    so the driver reuses the exact M56b primitive without duplicating
    any statistics.

    Args:
        p_a: Per-row predicted P(side A wins).
        a_won: Per-row indicator that side A won.
        match_ids: Per-row match ids used as bootstrap clusters.
        draws: Number of bootstrap draws (>= 1).
        seed: RNG seed passed to ``make_cluster_draws``.
        reference_p_a: Optional live reference P(A) for paired delta
            slope/sharpness diagnostics.

    Returns:
        The diagnostics dict from
        :func:`bootstrap_binary_diagnostics`.

    Raises:
        ValueError: If inputs are misaligned/empty or ``draws < 1``
            (propagated).
    """
    return evaluate_model_scale.bootstrap_binary_diagnostics(
        p_a,
        a_won,
        match_ids,
        draws=draws,
        seed=seed,
        reference_p_a=reference_p_a,
    )


if __name__ == "__main__":
    sys.exit(main())
