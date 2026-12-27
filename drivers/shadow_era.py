"""M45/M56c shadow driver: train and forecast the 2027 shadow arms.

Two opt-in shadow lanes share this driver, selected by ``--lane``:

- ``era_d00`` (the default, M45/task 153): trained exactly like the
  live model (``train_model_form --model-form adopted`` on ``world``,
  same cold-start priors and same train split) except for
  ``MapScopePolicy("era", 0.0)``.
- ``l0p1_last2`` (M56c/task 165): the M56b best cell retrained on the
  live corpus with the live feature set and the live map-scope policy
  (no ``--map-scope``), form ``m56_l2_0p1`` (``l2_lambda`` 0.1) and the
  opt-in ``--temperature-procedure oof_last2`` temperature fit (the
  last two walk-forward folds).

Neither lane is ever shown on the site. The driver has two subcommands:

- ``train``: pairing by construction. The live
  ``<version>/training_set.json`` sidecar and the current raw match-id
  hash must agree; then a ``shadow_provenance.json`` up-to-date check
  skips work when every live/shadow file hash, the live training-set
  hash and the era-config hash still match (and, for a non-default
  lane, when the provenance ``arm``, ``model_form`` and
  ``temperature_procedure`` match the lane). Otherwise it generates
  ``splits.parquet`` in-process when absent, runs
  ``train_model_form.main`` into a temporary directory with the lane's
  argv (``era_d00``: ``--model-form adopted --map-scope era:0``;
  ``l0p1_last2``: ``--model-form m56_l2_0p1 --temperature-procedure
  oof_last2``), validates the artifacts (``era_d00``: policy exactly
  ``era/0.0``; ``l0p1_last2``: form ``m56_l2_0p1`` with
  ``l2_lambda`` 0.1, policy equal to the live ``model_form.json``
  policy, and a ``temperature_procedure.json`` sidecar whose
  procedure is ``oof_last2``, whose ``temperature`` is finite, > 0
  and equals the temperature JSON's ``temperature`` exactly, and
  whose ``n_calibration == n_rows_used``; both: converged and
  ``n_train``/``feature_names`` equal to live), replaces the three
  shadow JSONs into the shadow directory, and writes
  ``shadow_provenance.json`` atomically last. The procedure sidecar
  stays in the temporary directory and is removed with it. A
  temperature at a grid bound is served and flagged
  (``temperature_at_bound``) with a WARNING, never rejected.
- ``forecast``: reads and contract-validates the site
  ``predictions.json``; checks the provenance pairing (any mismatch or
  absent provenance is a WARNING no-op); builds the additive
  ``predict.make_map_scorer`` over the live directory and the shadow
  directory with the shared ``export_predictions.predictor_inputs``
  (with the flat-prior fallback), then scores both arms on every map
  of each fixture's scheduled-era pool. The live arm is checked against
  the artifact's logged greedy per-map probabilities. Entries are
  appended to the append-only ``shadow_log.jsonl`` only when the
  ``match_id`` is new or its latest ``content_hash`` differs. A3
  ``ConfigError`` fixtures are skipped with a WARNING; the shadow never
  blocks or alters the live refresh. ``--max-seconds`` bounds the
  fixture scheduling loop.

Files under the lane's shadow directory (default
``<output-dir>/shadow_era_d00`` for ``era_d00`` and
``<output-dir>/shadow_l0p1_last2`` for ``l0p1_last2``):
``ordinal_logit_model.json``, ``temperature_scaling_model.json``,
``model_form.json``, ``shadow_provenance.json`` and
``shadow_log.jsonl``.

Record format (new lane, ``log_schema`` 1, ``kind``
``shadow_l0p1_last2``): every era_d00 entry field with ``arms =
{"live": {...}, "l0p1_last2": {...}}``, plus one ``shadow_model``
block copied from the provenance (``model_form``, ``l2_lambda``,
``temperature_procedure``, ``temperature``,
``temperature_oof_all``, ``folds_used``, ``n_folds_used``,
``n_rows_used``, ``n_calibration``, ``temperature_at_bound``,
``n_train``, ``trained_at``, ``ordinal_sha256``,
``temperature_sha256``, ``model_form_sha256``,
``live_training_set_sha256``). ``content_hash`` covers
``shadow_model``, so a retrain appends a fresh entry per fixture even
when the probabilities are unchanged (T is logged at every retrain)
and every forecast summary line prints T.

Descriptive read rule (see :data:`PREREGISTERED_READ_L0P1_LAST2`):
for each match, each log contributes its last entry with ``as_of <
scheduled_at`` (an absent append means unchanged content, so the
latest earlier entry is equivalent). ``l0p1_last2`` vs ``live`` is
paired within one entry (both arms are scored on identical inputs and
live parity proves the live arm equals the served forecast);
``l0p1_last2`` vs ``era_d00`` joins the two logs on ``match_id`` using
each log's chosen entry (both lanes run in the same pipeline
invocation on the same ``predictions.json``, so ``as_of`` values
coincide). Map 4-way probabilities are looked up by the played map's
name in ``pool``. Series probability is not logged (the scorer is
per-map only; a series read can replay any retrain from the committed
shadow models in git history). Bootstrap replicates are not applicable
to either shadow lane: the shadow scorer is point-only and this driver
never reads or writes ``model_form_bootstrap_replicates.json``.

Exit codes: ``0`` on success, a no-op or a handled skip (always with an
INFO/WARNING log line naming the reason); ``2`` on a usage error; any
other failure propagates (``train`` validation failures return ``1``
after removing the temporary directory and leaving the old shadow
files untouched). If ``GITHUB_STEP_SUMMARY`` is set, each subcommand
appends one summary line; this driver never writes ``GITHUB_OUTPUT``.

The pre-registered 2027 comparison constants live in
:data:`PREREGISTERED_READ` (era_d00) and
:data:`PREREGISTERED_READ_L0P1_LAST2` (the descriptive l0p1_last2
read); the reads themselves happen in later tasks, and the frozen
task-164 record stays the primary M56b endpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from drivers import (
    check_training_set,
    cold_start_priors,
    evaluate,
    export_predictions,
    model_provenance,
    predict,
    train_model_form,
)
from drivers import splits as splits_driver
from features.map_win_rate import MapScopePolicy
from models import ordinal_logit
from presentation import contract
from utils import config as config_mod
from utils.table_io import DEFAULT_OUTPUT_DIR

logger = logging.getLogger(__name__)

# The shadow arm name and its fixed map-scope policy (identical to the
# "era_d00" entry of drivers.tune_temporal_policy.MAP_SCOPE_GRID).
ARM = "era_d00"
SHADOW_POLICY = MapScopePolicy("era", 0.0)

# Default shadow directory name under --output-dir.
SHADOW_DIR_NAME = "shadow_era_d00"

# Prefix of the temporary training directory created under the shadow
# directory's parent by ``tempfile.mkdtemp``.
TRAIN_TMP_PREFIX = "shadow_era_d00_train."

# The shadow directory's file names.
ORDINAL_FILENAME = "ordinal_logit_model.json"
TEMPERATURE_FILENAME = "temperature_scaling_model.json"
MODEL_FORM_FILENAME = "model_form.json"
PROVENANCE_FILENAME = "shadow_provenance.json"
LOG_FILENAME = "shadow_log.jsonl"
# The opt-in temperature-procedure sidecar written by train_model_form
# into the temporary training directory (never moved into the shadow
# directory; the temporary directory is removed).
TEMPERATURE_PROCEDURE_FILENAME = "temperature_procedure.json"
ARTIFACT_FILES = (
    ORDINAL_FILENAME,
    TEMPERATURE_FILENAME,
    MODEL_FORM_FILENAME,
)

SCHEMA_VERSION = 1
LOG_SCHEMA = 1
DEFAULT_MAX_SECONDS = 600

# The tracked config.json path whose "eras" list defines the era hash
# and the forecast-time era guard.
CONFIG_PATH = config_mod.DEFAULT_CONFIG_PATH

# The pre-registered 2027 comparison protocol (written 2026-12-24,
# before any 2027 data exists). The read itself is NOT part of task
# 153; later tasks implement the two looks. The shadow driver never
# computes losses (no-peeking guard).
PREREGISTERED_READ = {
    "written": "2026-12-24",
    "arms": ("live", "era_d00"),
    "delta": "mean(era_d00) - mean(live)",
    "primary_metric": "map_log_loss",
    "secondary_metric": "map_rps",
    "bootstrap": {
        "paired": True,
        "unit": "match",
        "draws": 10000,
        "seed": 2027,
        "interval": "percentile",
        "confidence_level": 95.0,
    },
    "looks": {
        "look1": {
            "cutoff": "2027-04-01T00:00:00",
            "read_on_or_after": "2027-04-08",
            "min_units": 150,
            "percentile": 99.8,
            "early_pass": {
                "delta_ll_lt": 0.0,
                "delta_ll_percentile_lt": 0.0,
                "delta_rps_le": 0.0,
            },
        },
        "look2": {
            "cutoff": "2027-09-01T00:00:00",
            "read_on_or_after": "2027-09-08",
            "pass": {
                "H1": {
                    "delta_ll_lt": 0.0,
                    "delta_ll_ci95_high_lt": 0.0,
                },
                "H2": {"delta_rps_le": 0.0},
            },
        },
    },
    "validity_gates": {
        "era_rule_exclusion_max_fraction": 0.10,
        "parity_mismatch_max_fraction": 0.01,
    },
    "overall_one_sided_alpha": 0.026,
}


@dataclass(frozen=True)
class ShadowLane:
    """One opt-in shadow lane's fixed specification.

    Args:
        name: The lane name; also its ``--lane`` choice, the arm key
            in forecast entries and the provenance ``arm`` value.
        dir_name: The shadow directory name under ``--output-dir``.
        tmp_prefix: Prefix of the temporary training directory created
            under the shadow directory's parent.
        log_kind: The ``kind`` value written in the lane's shadow log
            entries.
        model_form: The ``--model-form`` value passed to
            ``drivers.train_model_form``.
        map_scope_arg: The ``--map-scope`` argument value, or ``None``
            to pass no ``--map-scope`` (the live policy).
        temperature_procedure: The ``--temperature-procedure`` value,
            or ``None`` for the default all-rows temperature.
        policy: The fixed
            :class:`features.map_win_rate.MapScopePolicy` the trained
            artifact must carry, or ``None`` when the artifact must
            instead carry the live ``model_form.json`` policy.
        l2_lambda: The required ``model_form.l2_lambda`` of the trained
            artifact, or ``None`` when no fixed value is checked.

    Returns:
        Nothing (a frozen dataclass instance).

    Raises:
        Nothing (a frozen dataclass with no validation).
    """

    name: str
    dir_name: str
    tmp_prefix: str
    log_kind: str
    model_form: str
    map_scope_arg: str | None
    temperature_procedure: str | None
    policy: MapScopePolicy | None
    l2_lambda: float | None


# The lane registry. "era_d00" reproduces the M45 lane exactly (the
# module constants above keep describing it); "l0p1_last2" is the M56c
# second lane.
LANES = {
    ARM: ShadowLane(
        name=ARM,
        dir_name=SHADOW_DIR_NAME,
        tmp_prefix=TRAIN_TMP_PREFIX,
        log_kind="shadow_era_d00",
        model_form="adopted",
        map_scope_arg="era:0",
        temperature_procedure=None,
        policy=SHADOW_POLICY,
        l2_lambda=None,
    ),
    "l0p1_last2": ShadowLane(
        name="l0p1_last2",
        dir_name="shadow_l0p1_last2",
        tmp_prefix="shadow_l0p1_last2_train.",
        log_kind="shadow_l0p1_last2",
        model_form="m56_l2_0p1",
        map_scope_arg=None,
        temperature_procedure="oof_last2",
        policy=None,
        l2_lambda=0.1,
    ),
}

# The default --lane name (the M45 era_d00 lane).
DEFAULT_LANE = ARM

# The pre-registered descriptive read for the M56c l0p1_last2 shadow
# lane (written 2026-12-26, before any 2027 data exists). It is
# descriptive only (no confirmation claim) and feeds at most M56b
# PC-2's secondary "c* vs live as served" line; the driver never
# computes losses.
PREREGISTERED_READ_L0P1_LAST2 = {
    "written": "2026-12-26",
    "status": "descriptive",
    "confirmation_claim": False,
    "arms": ("live", "l0p1_last2", "era_d00"),
    "window": {"event_contains": "Kickoff", "scheduled_year": 2027},
    "forecast_rule": "last entry per log with as_of < scheduled_at",
    "primary": {"delta": "mean(l0p1_last2) - mean(live)",
                "metric": "map_log_loss"},
    "secondary": ("mean(l0p1_last2) - mean(era_d00)", "map_rps",
                  "calibration_slope", "sharpness",
                  "temperature_trajectory"),
    "bootstrap": {"paired": True, "unit": "match", "draws": 10000,
                  "seed": 2048, "interval": "percentile",
                  "confidence_level": 95.0},
    "feeds": "M56b PC-2 secondary line (c* vs live as served) only; "
             "the frozen task-164 record stays the primary endpoint",
    "read_after": "every Kickoff 2027 match is played",
}


def _file_sha256(path) -> str:
    """Return the lowercase hex SHA-256 of a file's raw bytes.

    Args:
        path: The file path to hash.

    Returns:
        The SHA-256 hex digest string.

    Raises:
        FileNotFoundError: If the file does not exist (propagated from
            the read).
        OSError: On another read failure (propagated).
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file_sha256_or_none(path):
    """Return a file's raw-bytes SHA-256, or ``None`` when unreadable.

    Args:
        path: The file path to hash.

    Returns:
        The SHA-256 hex digest string, or ``None`` when the file is
        missing or cannot be read.

    Raises:
        Nothing; read errors are swallowed for pairing comparisons.
    """
    try:
        return _file_sha256(path)
    except OSError:
        return None


def _era_config_sha256(config_path=None) -> str:
    """Hash the tracked config.json ``eras`` list canonically.

    Computes ``sha256(json.dumps(config["eras"], sort_keys=True,
    separators=(",", ":")))`` from the raw config file.

    Args:
        config_path: Optional config path override; ``None`` uses
            :data:`CONFIG_PATH`.

    Returns:
        The lowercase hex SHA-256 digest string.

    Raises:
        FileNotFoundError: If the config file is missing (propagated).
        KeyError: If the config lacks the ``eras`` key.
        ValueError: If the file is not valid JSON (propagated).
    """
    path = CONFIG_PATH if config_path is None else Path(config_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    canonical = json.dumps(
        raw["eras"], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_era_config():
    """Load the tracked era configuration.

    Args:
        Nothing.

    Returns:
        The validated :class:`utils.config.Config`.

    Raises:
        ConfigError: If the config fails validation (propagated).
        OSError / ValueError: On file-read or JSON errors (propagated).
    """
    return config_mod.load_config(CONFIG_PATH)


def _trained_at_now() -> str:
    """Return the current naive UTC timestamp in ISO seconds.

    Args:
        Nothing.

    Returns:
        The naive UTC ISO-8601 timestamp string with second precision.

    Raises:
        Nothing.
    """
    # timezone.utc (not 3.11+'s UTC) keeps Python 3.10 parity.
    now = datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    )
    return now.isoformat(timespec="seconds")


def _write_json_atomic(path, obj) -> None:
    """Write one JSON object atomically with a fsynced temp file.

    Args:
        path: The destination path.
        obj: The JSON-serializable object to write.

    Returns:
        Nothing.

    Raises:
        OSError: If the directory cannot be created, the temp file
            cannot be written, or ``os.replace`` fails.
        TypeError: If ``obj`` is not JSON-serializable (propagated).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            handle.write(text)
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


def _append_summary(line: str) -> None:
    """Append one summary line to GITHUB_STEP_SUMMARY when set.

    Args:
        line: The single summary line to append (a newline is added).

    Returns:
        Nothing.

    Raises:
        Nothing; the summary write is best-effort and never fails the
            driver.
    """
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError as exc:
        logger.warning(
            "shadow era_d00: could not write step summary (%s)", exc
        )


def _load_provenance(path):
    """Read shadow_provenance.json softly.

    Args:
        path: The provenance file path.

    Returns:
        The parsed dict, or ``None`` when the file is missing,
        unreadable, malformed JSON, or not a JSON object.

    Raises:
        Nothing; expected read/parse failures return ``None``.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _live_training_set_sha256(output_dir, version: str):
    """Read the live training-set sidecar's match-id SHA-256.

    Args:
        output_dir: The parent directory holding the version directory.
        version: The dataset version subdirectory name.

    Returns:
        The sidecar's ``sha256`` match-id digest, or ``None`` when the
        sidecar is missing or malformed.

    Raises:
        Nothing; read/parse failures return ``None`` for pairing.
    """
    path = Path(output_dir) / version / "training_set.json"
    try:
        sidecar = check_training_set.read_sidecar(path)
    except (OSError, ValueError, KeyError):
        return None
    if sidecar is None:
        return None
    return sidecar.get("sha256")


def _provenance_current(
    provenance: dict,
    output_dir,
    version: str,
    shadow_dir,
    live_training_sha,
    era_sha: str,
) -> bool:
    """Check every provenance pairing hash against the current files.

    Args:
        provenance: The parsed shadow provenance dict.
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        shadow_dir: The flat shadow model directory.
        live_training_sha: The current live training-set SHA-256 (or
            ``None`` when unavailable).
        era_sha: The current era-config SHA-256.

    Returns:
        ``True`` only when all live/shadow file hashes, the live
        training-set hash and the era-config hash match exactly.

    Raises:
        Nothing; missing files compare as ``None`` and fail the check.
    """
    output_dir = Path(output_dir)
    live_dir = output_dir / version
    shadow_dir = Path(shadow_dir)
    expected = {
        "live_ordinal_sha256": _file_sha256_or_none(
            live_dir / ORDINAL_FILENAME
        ),
        "live_temperature_sha256": _file_sha256_or_none(
            live_dir / TEMPERATURE_FILENAME
        ),
        "live_model_form_sha256": _file_sha256_or_none(
            live_dir / MODEL_FORM_FILENAME
        ),
        "live_training_set_sha256": live_training_sha,
        "era_config_sha256": era_sha,
        "shadow_ordinal_sha256": _file_sha256_or_none(
            shadow_dir / ORDINAL_FILENAME
        ),
        "shadow_temperature_sha256": _file_sha256_or_none(
            shadow_dir / TEMPERATURE_FILENAME
        ),
        "shadow_model_form_sha256": _file_sha256_or_none(
            shadow_dir / MODEL_FORM_FILENAME
        ),
    }
    for key, current in expected.items():
        if current is None or provenance.get(key) != current:
            return False
    return True


def _lane_from_args(args) -> ShadowLane:
    """Resolve the shadow lane from CLI arguments.

    Args:
        args: The parsed argparse namespace. ``lane`` may be absent or
            ``None`` (meaning the default ``era_d00`` lane).

    Returns:
        The :class:`ShadowLane` registered under the requested name.

    Raises:
        ValueError: If the lane name is not a key of :data:`LANES`.
    """
    name = getattr(args, "lane", None) or DEFAULT_LANE
    if name not in LANES:
        raise ValueError(f"unknown shadow lane {name!r}")
    return LANES[name]


def _provenance_matches_lane(
    provenance: dict, lane: ShadowLane
) -> bool:
    """Check the lane identity fields recorded in a provenance dict.

    For the default ``era_d00`` lane this is always ``True`` (the M45
    provenance keys are unchanged). For any other lane it requires the
    provenance ``arm``, ``model_form`` and ``temperature_procedure`` to
    equal the lane's, so a provenance left by another lane or an older
    specification forces a retrain.

    Args:
        provenance: The parsed shadow provenance dict.
        lane: The resolved :class:`ShadowLane`.

    Returns:
        ``True`` when the provenance belongs to ``lane``.

    Raises:
        Nothing.
    """
    if lane.name == ARM:
        return True
    return (
        provenance.get("arm") == lane.name
        and provenance.get("model_form") == lane.model_form
        and provenance.get("temperature_procedure")
        == lane.temperature_procedure
    )


def _temperature_suffix(lane: ShadowLane, provenance) -> str:
    """Return the `` T=<value>`` summary suffix for a non-era lane.

    Args:
        lane: The resolved :class:`ShadowLane`.
        provenance: The loaded shadow provenance dict, or ``None``.

    Returns:
        ``""`` for the ``era_d00`` lane (whose summary lines stay
        byte-identical) or when ``provenance`` is not a dict or carries
        no finite numeric ``temperature``; otherwise a space-prefixed
        ``T=%.6f`` string.

    Raises:
        Nothing.
    """
    if lane.name == ARM or not isinstance(provenance, dict):
        return ""
    value = provenance.get("temperature")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    value = float(value)
    if not math.isfinite(value):
        return ""
    return f" T={value:.6f}"


def _shadow_model_block(provenance: dict) -> dict:
    """Build one entry's ``shadow_model`` block from the provenance.

    Args:
        provenance: The paired shadow provenance dict of a non-era
            lane.

    Returns:
        A new JSON-serializable dict with the D6 ``shadow_model`` keys
        copied from ``provenance``.

    Raises:
        KeyError: If ``provenance`` lacks a required key.
    """
    return {
        "model_form": provenance["model_form"],
        "l2_lambda": provenance["l2_lambda"],
        "temperature_procedure": provenance["temperature_procedure"],
        "temperature": provenance["temperature"],
        "temperature_oof_all": provenance["temperature_oof_all"],
        "folds_used": list(provenance["folds_used"]),
        "n_folds_used": provenance["n_folds_used"],
        "n_rows_used": provenance["n_rows_used"],
        "n_calibration": provenance["n_calibration"],
        "temperature_at_bound": provenance["temperature_at_bound"],
        "n_train": provenance["n_train"],
        "trained_at": provenance["trained_at"],
        "ordinal_sha256": provenance["shadow_ordinal_sha256"],
        "temperature_sha256": provenance[
            "shadow_temperature_sha256"
        ],
        "model_form_sha256": provenance[
            "shadow_model_form_sha256"
        ],
        "live_training_set_sha256": provenance[
            "live_training_set_sha256"
        ],
    }


def _validate_artifact_dir(artifact_dir, output_dir, version: str) -> None:
    """Refuse an artifact directory that resolves to the live model dir.

    Args:
        artifact_dir: The candidate artifact directory.
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.

    Returns:
        Nothing.

    Raises:
        ValueError: If ``artifact_dir`` resolves to
            ``<output_dir>/<version>`` (which would overwrite the live
            model artifacts).
    """
    live_dir = (Path(output_dir) / version).resolve()
    target = Path(artifact_dir).resolve()
    if target == live_dir:
        raise ValueError(
            f"--artifact-dir {artifact_dir} resolves to the live model "
            f"directory {live_dir}; refusing to overwrite live models"
        )


def _validate_procedure_sidecar(
    tmp_dir, lane: ShadowLane, shadow_artifact: dict
) -> dict:
    """Validate a new lane's temperature_procedure.json sidecar.

    Checks that the sidecar exists, is a JSON object whose ``procedure``
    equals the lane's ``temperature_procedure``, whose ``temperature``
    is finite, > 0 and exactly equal to the temperature JSON's
    ``temperature``, and whose ``n_calibration == n_rows_used``. A
    temperature at or beyond the recorded grid bounds is NOT a failure:
    it sets ``temperature_at_bound`` to ``True`` so the caller records
    it and logs a WARNING.

    Args:
        tmp_dir: The temporary flat directory holding the new
            artifacts (including the sidecar).
        lane: The resolved non-default :class:`ShadowLane`.
        shadow_artifact: The validated ``model_form.json`` dict.

    Returns:
        A metadata dict with keys ``model_form``, ``l2_lambda``,
        ``temperature_procedure``, ``temperature``,
        ``temperature_oof_all``, ``folds_used``, ``n_folds_used``,
        ``n_rows_used``, ``n_calibration``, ``calibration_nll_at_t1``,
        ``calibration_nll_at_t_star`` and ``temperature_at_bound``.

    Raises:
        ValueError: If the sidecar is missing, malformed, has a wrong
            procedure, a non-finite or non-positive temperature, a
            temperature different from the temperature JSON's,
            ``n_calibration != n_rows_used``, or a missing/invalid
            grid bound.
        OSError: If the sidecar or temperature JSON cannot be read.
        KeyError: If a required sidecar key is missing.
    """
    tmp_dir = Path(tmp_dir)
    sidecar_path = tmp_dir / TEMPERATURE_PROCEDURE_FILENAME
    if not sidecar_path.exists():
        raise ValueError(
            f"shadow artifacts lack {TEMPERATURE_PROCEDURE_FILENAME}"
        )
    raw = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            f"{TEMPERATURE_PROCEDURE_FILENAME} must be a JSON object"
        )
    procedure = raw.get("procedure")
    if procedure != lane.temperature_procedure:
        raise ValueError(
            f"temperature_procedure.json procedure is {procedure!r}, "
            f"expected {lane.temperature_procedure!r}"
        )
    temperature_value = raw.get("temperature")
    if isinstance(temperature_value, bool) or not isinstance(
        temperature_value, (int, float)
    ):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            "temperature_procedure.json temperature is not numeric"
        )
    temperature = float(temperature_value)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(
            f"temperature_procedure.json temperature {temperature!r} "
            "is not finite and > 0"
        )
    temperature_path = tmp_dir / TEMPERATURE_FILENAME
    temp_obj = json.loads(
        temperature_path.read_text(encoding="utf-8")
    )
    json_t = temp_obj.get("temperature")
    if isinstance(json_t, bool) or not isinstance(json_t, (int, float)):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            "temperature_scaling_model.json temperature is not numeric"
        )
    if float(json_t) != temperature:
        raise ValueError(
            f"sidecar temperature {temperature!r} differs from the "
            f"temperature JSON's {float(json_t)!r}"
        )
    n_calibration = raw.get("n_calibration")
    n_rows_used = raw.get("n_rows_used")
    if (
        isinstance(n_calibration, bool)
        or isinstance(n_rows_used, bool)
        or n_calibration != n_rows_used
    ):
        raise ValueError(
            "temperature_procedure.json n_calibration "
            f"({n_calibration!r}) differs from n_rows_used "
            f"({n_rows_used!r})"
        )
    grid_min = raw.get("t_grid_min")
    grid_max = raw.get("t_grid_max")
    if isinstance(grid_min, bool) or isinstance(grid_max, bool) or not (
        isinstance(grid_min, (int, float))
        and isinstance(grid_max, (int, float))
    ):
        raise ValueError(  # noqa: TRY004 - ValueError contract
            "temperature_procedure.json t_grid bounds are not numeric"
        )
    at_bound = bool(
        temperature <= float(grid_min)
        or temperature >= float(grid_max)
    )
    folds_used = [int(value) for value in raw["folds_used"]]
    form = shadow_artifact["model_form"]
    return {
        "model_form": lane.model_form,
        "l2_lambda": float(form["l2_lambda"]),
        "temperature_procedure": str(procedure),
        "temperature": temperature,
        "temperature_oof_all": float(raw["temperature_oof_all"]),
        "folds_used": folds_used,
        "n_folds_used": len(folds_used),
        "n_rows_used": int(n_rows_used),
        "n_calibration": int(n_calibration),
        "calibration_nll_at_t1": float(
            raw["calibration_nll_at_t1"]
        ),
        "calibration_nll_at_t_star": float(
            raw["calibration_nll_at_t_star"]
        ),
        "temperature_at_bound": at_bound,
    }


def _validate_shadow_artifacts(
    tmp_dir, output_dir, version: str, pms_df, lane=None
):
    """Validate freshly trained shadow artifacts against the live ones.

    For the default ``era_d00`` lane the policy must be exactly
    ``era/0.0`` and no sidecar is read. For any other lane the
    ``model_form.json`` policy must equal the live ``model_form.json``
    policy, ``model_form.name`` must equal the lane's ``model_form``,
    ``model_form.l2_lambda`` must equal the lane's ``l2_lambda``, and
    the sidecar is validated by :func:`_validate_procedure_sidecar`.
    Both lanes require convergence and ``n_train``/``feature_names``
    equal to the live ordinal artifact.

    Args:
        tmp_dir: The temporary flat directory holding the new
            artifacts.
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        pms_df: The loaded ``player_map_stats`` table.
        lane: Optional :class:`ShadowLane`; ``None`` means the default
            ``era_d00`` lane.

    Returns:
        A ``(shadow_model, shadow_artifact, procedure_meta)`` tuple
        where ``shadow_model`` is the decoded
        :class:`models.ordinal_logit.OrdinalLogitModel`,
        ``shadow_artifact`` is the validated ``model_form.json`` dict
        and ``procedure_meta`` is the sidecar metadata dict for a
        non-default lane (``None`` for ``era_d00``).

    Raises:
        ValueError: If ``model_form.json`` is absent, the policy (or,
            for a non-default lane, the form name, ``l2_lambda`` or
            sidecar) is wrong, the model did not converge, or
            ``n_train``/``feature_names`` differ from the live ordinal
            artifact, or the model/feature validation fails.
        FileNotFoundError: If an expected artifact file is missing.
        KeyError: If an artifact lacks a required key.
    """
    lane = LANES[DEFAULT_LANE] if lane is None else lane
    tmp_dir = Path(tmp_dir)
    shadow_artifact = evaluate.load_model_form_artifact(
        tmp_dir.parent, tmp_dir.name
    )
    if shadow_artifact is None:
        raise ValueError("shadow artifacts lack model_form.json")
    policy = evaluate.model_form_map_scope_policy(shadow_artifact)
    if lane.name == ARM:
        if policy != lane.policy:
            raise ValueError(
                f"shadow model_form.json policy is {policy!r}, expected "
                f"{lane.policy!r}"
            )
    else:
        live_artifact = evaluate.load_model_form_artifact(
            output_dir, version
        )
        if live_artifact is None:
            raise ValueError(
                "live model_form.json is missing under "
                f"{output_dir}/{version}"
            )
        live_policy = evaluate.model_form_map_scope_policy(
            live_artifact
        )
        if policy != live_policy:
            raise ValueError(
                "shadow model_form.json policy is "
                f"{policy!r}, expected the live policy "
                f"{live_policy!r}"
            )
        form = shadow_artifact.get("model_form")
        if not isinstance(form, dict):
            raise ValueError(
                "shadow model_form.json lacks a model_form object"
            )
        if form.get("name") != lane.model_form:
            raise ValueError(
                f"shadow model form is {form.get('name')!r}, "
                f"expected {lane.model_form!r}"
            )
        raw_lambda = form.get("l2_lambda")
        if raw_lambda is None or float(raw_lambda) != float(
            lane.l2_lambda
        ):
            raise ValueError(
                f"shadow l2_lambda is {raw_lambda!r}, expected "
                f"{lane.l2_lambda!r}"
            )
    model_fn = evaluate.model_form_model_fn_from_dir(tmp_dir, pms_df)
    if model_fn is None:
        raise ValueError("shadow model directory lacks model_form.json")
    with open(tmp_dir / ORDINAL_FILENAME, encoding="utf-8") as handle:
        shadow_model = ordinal_logit.from_dict(json.load(handle))
    if shadow_model.converged is not True:
        raise ValueError("shadow model did not converge")
    live_path = (
        Path(output_dir) / version / ORDINAL_FILENAME
    )
    with open(live_path, encoding="utf-8") as handle:
        live_model = ordinal_logit.from_dict(json.load(handle))
    if shadow_model.n_train != live_model.n_train:
        raise ValueError(
            f"shadow n_train {shadow_model.n_train} differs from live "
            f"{live_model.n_train}"
        )
    if tuple(shadow_model.feature_names) != tuple(
        live_model.feature_names
    ):
        raise ValueError(
            "shadow feature_names differ from the live model's"
        )
    procedure_meta = None
    if lane.name != ARM:
        procedure_meta = _validate_procedure_sidecar(
            tmp_dir, lane, shadow_artifact
        )
    return shadow_model, shadow_artifact, procedure_meta


def _read_shadow_log(path) -> list[dict]:
    """Read and validate an existing shadow log line by line.

    Args:
        path: The shadow log path.

    Returns:
        The parsed entry dicts in file order.

    Raises:
        ValueError: If any line is not a JSON object, naming the
            1-based line number; malformed logs are never repaired.
        OSError: If the file cannot be read.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    entries: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        try:
            parsed = json.loads(line)
        except ValueError as exc:
            raise ValueError(
                f"{path}: line {lineno}: malformed shadow log entry "
                f"({exc})"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(  # noqa: TRY004 - ValueError contract
                f"{path}: line {lineno}: entry must be a JSON object"
            )
        entries.append(parsed)
    return entries


def _shadow_content_hash(entry: dict) -> str:
    """Compute the canonical content hash of one shadow entry.

    Hashes canonical JSON over every field except ``as_of``,
    ``logged_at`` and ``content_hash``, with both arms' probabilities
    rounded to 12 decimals (M54 noise rule).

    Args:
        entry: The shadow entry dict (without or with
            ``content_hash``).

    Returns:
        The lowercase hex SHA-256 digest string.

    Raises:
        TypeError: If the payload is not JSON-serializable.
    """
    payload = {
        key: value
        for key, value in entry.items()
        if key not in ("as_of", "logged_at", "content_hash")
    }
    arms = payload.get("arms")
    if isinstance(arms, dict):
        rounded = {}
        for arm, per_map in arms.items():
            rounded[arm] = {
                map_name: [
                    round(float(value), 12) for value in probs
                ]
                for map_name, probs in per_map.items()
            }
        payload["arms"] = rounded
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_shadow_log_atomic(
    path, existing_text: str, new_entries: list[dict]
) -> None:
    """Append serialized shadow entries atomically and append-only.

    Uses the ``drivers.append_forecast_log.write_log_atomic`` technique:
    a temp file in the same directory, flush + fsync, then
    ``os.replace``. Asserts the old bytes are a prefix of the new file.

    Args:
        path: The destination shadow log path.
        existing_text: The exact current bytes of the log as text (``""``
            when absent).
        new_entries: The non-empty list of entry dicts to append.

    Returns:
        Nothing.

    Raises:
        AssertionError: If the old bytes are not a prefix of the new
            content (append-only violation).
        TypeError: If an entry is not JSON-serializable.
        OSError: If the directory/temp file cannot be created or
            ``os.replace`` fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [
        json.dumps(entry, sort_keys=True, ensure_ascii=False)
        for entry in new_entries
    ]
    content = existing_text
    if content and not content.endswith("\n"):
        content += "\n"
    content += "\n".join(serialized) + "\n"
    old_bytes = existing_text.encode("utf-8")
    new_bytes = content.encode("utf-8")
    assert new_bytes.startswith(old_bytes), (
        "shadow log write would not preserve existing bytes"
    )
    fd = None
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp"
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


def _shadow_dir_from_args(args) -> Path:
    """Resolve the shadow directory from CLI arguments.

    Args:
        args: The parsed argparse namespace.

    Returns:
        The explicit ``--shadow-dir`` path or
        ``<output-dir>/<lane directory>`` (``shadow_era_d00`` for the
        default lane).

    Raises:
        ValueError: If ``args.lane`` is not a registered lane name
            (propagated from :func:`_lane_from_args`).
    """
    if getattr(args, "shadow_dir", None):
        return Path(args.shadow_dir)
    lane = _lane_from_args(args)
    return Path(args.output_dir) / lane.dir_name


def _remove_stale_train_dirs(
    parent: Path,
    prefix: str = TRAIN_TMP_PREFIX,
    lane_name: str = ARM,
) -> int:
    """Remove stale shadow train temp directories under a parent.

    Only entries whose name starts with ``prefix`` are considered, so
    sweeping one lane never removes another lane's temporary
    directories.

    Args:
        parent: Directory that may contain stale train temp entries.
        prefix: The temp-directory name prefix to sweep (default
            :data:`TRAIN_TMP_PREFIX`, the era_d00 prefix).
        lane_name: The lane name used in the INFO log line (default
            :data:`ARM`).

    Returns:
        The number of stale directories removed; ``0`` when ``parent``
        is not a directory. Only real directories (not files and not
        symlinks) matching the prefix are removed.

    Raises:
        OSError: Propagated from ``Path.iterdir``.
    """
    if not parent.is_dir():
        return 0
    removed = 0
    for entry in sorted(parent.iterdir()):
        if not entry.name.startswith(prefix):
            continue
        if not entry.is_dir() or entry.is_symlink():
            continue
        shutil.rmtree(entry, ignore_errors=True)
        logger.info(
            "shadow %s: removed stale train temp dir %s",
            lane_name,
            entry,
        )
        removed += 1
    return removed


def _run_train(args) -> int:
    """Run the ``train`` subcommand end to end for the selected lane.

    Args:
        args: The parsed argparse namespace (``version``,
            ``output_dir``, ``shadow_dir``, ``lane``).

    Returns:
        ``0`` on success, a no-op or a handled skip; ``1`` when shadow
        artifact validation fails (the old shadow files stay untouched
        and the temporary directory is removed).

    Raises:
        ValueError: If ``args.lane`` is unknown, if an artifact
            directory would overwrite the live model directory, or a
            required live artifact is missing.
        FileNotFoundError: If a required table/artifact is missing.
        OSError / KeyError / TypeError: Propagated from I/O or
            artifact parsing.
    """
    lane = _lane_from_args(args)
    output_dir = Path(args.output_dir)
    version = args.version
    shadow_dir = _shadow_dir_from_args(args)
    _validate_artifact_dir(shadow_dir, output_dir, version)

    sidecar = check_training_set.read_sidecar(
        output_dir / version / "training_set.json"
    )
    raw_matches = evaluate.load_matches_table(output_dir, version)
    current_sha = check_training_set.match_ids_sha256(
        check_training_set.current_match_ids(raw_matches)
    )
    if sidecar is None or sidecar.get("sha256") != current_sha:
        logger.warning(
            "shadow %s: tables differ from the live training set; "
            "skipping without writing",
            lane.name,
        )
        _append_summary(
            f"shadow {lane.name} train: skipped (tables differ from "
            "the live training set)"
        )
        return 0
    live_training_sha = sidecar["sha256"]
    era_sha = _era_config_sha256()
    provenance_path = shadow_dir / PROVENANCE_FILENAME
    provenance = _load_provenance(provenance_path)
    if (
        provenance is not None
        and _provenance_current(
            provenance,
            output_dir,
            version,
            shadow_dir,
            live_training_sha,
            era_sha,
        )
        and _provenance_matches_lane(provenance, lane)
    ):
        logger.info("shadow %s: up to date", lane.name)
        _append_summary(f"shadow {lane.name} train: up to date")
        return 0

    live_model_form = evaluate.load_model_form_artifact(
        output_dir, version
    )
    if live_model_form is None:
        raise ValueError(
            f"live model_form.json is missing under {output_dir}/{version}"
        )
    live_model_version = model_provenance.read_model_version(
        output_dir, version
    )
    splits_path = output_dir / version / "splits.parquet"
    if not splits_path.exists():
        rc = splits_driver.main(
            [
                "--version",
                version,
                "--output-dir",
                str(output_dir),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"drivers.splits.main exited {rc}")

    shadow_dir.parent.mkdir(parents=True, exist_ok=True)
    _remove_stale_train_dirs(
        shadow_dir.parent, lane.tmp_prefix, lane.name
    )
    tmp = Path(
        tempfile.mkdtemp(
            prefix=lane.tmp_prefix,
            dir=str(shadow_dir.parent),
        )
    )
    try:
        _validate_artifact_dir(tmp, output_dir, version)
        train_argv = [
            "--version",
            version,
            "--output-dir",
            str(output_dir),
            "--model-form",
            lane.model_form,
        ]
        if lane.map_scope_arg is not None:
            train_argv += ["--map-scope", lane.map_scope_arg]
        if lane.temperature_procedure is not None:
            train_argv += [
                "--temperature-procedure",
                lane.temperature_procedure,
            ]
        train_argv += ["--artifact-dir", str(tmp)]
        rc = train_model_form.main(train_argv)
        if rc != 0:
            raise RuntimeError(f"drivers.train_model_form.main exited {rc}")
        pms_df = evaluate.load_player_map_stats_table(
            output_dir, version
        )
        try:
            shadow_model, _shadow_artifact, procedure_meta = (
                _validate_shadow_artifacts(
                    tmp, output_dir, version, pms_df, lane
                )
            )
        except Exception as exc:  # noqa: BLE001 - validation failure path
            logger.warning(
                "shadow %s: trained artifact validation failed "
                "(%s: %s); keeping old shadow files",
                lane.name,
                type(exc).__name__,
                exc,
            )
            _append_summary(
                f"shadow {lane.name} train: validation failed; old "
                "files kept"
            )
            shutil.rmtree(tmp, ignore_errors=True)
            tmp = None
            return 1
        at_bound = bool(
            procedure_meta is not None
            and procedure_meta["temperature_at_bound"]
        )
        if at_bound:
            logger.warning(
                "shadow %s: temperature %.6f is at a temperature grid "
                "bound; serving it as fitted",
                lane.name,
                procedure_meta["temperature"],
            )
        feature_matches = evaluate.load_feature_matches_table(
            output_dir, version
        )
        maps_df = evaluate.load_maps_table(output_dir, version)
        ratings = cold_start_priors.in_corpus_initial_ratings_soft(
            feature_matches,
            maps_df,
            pms_df,
            output_dir / "tier2",
            context=(
                "shadow_era"
                if lane.name == ARM
                else f"shadow_{lane.name}"
            ),
        )
        cold_start_priors_count = len(ratings or {})
        shadow_dir.mkdir(parents=True, exist_ok=True)
        for name in ARTIFACT_FILES:
            os.replace(tmp / name, shadow_dir / name)
        shutil.rmtree(tmp, ignore_errors=True)
        tmp = None
        if lane.name == ARM:
            policy_obj = lane.policy
            map_scope_value = {
                "scope": policy_obj.scope,
                "discount": float(policy_obj.discount),
            }
            model_form_value = live_model_form["model_form"]["name"]
        else:
            live_policy = evaluate.model_form_map_scope_policy(
                live_model_form
            )
            map_scope_value = (
                None
                if live_policy is None
                else {
                    "scope": live_policy.scope,
                    "discount": float(live_policy.discount),
                }
            )
            model_form_value = lane.model_form
        provenance = {
            "schema": SCHEMA_VERSION,
            "artifact": "shadow_provenance",
            "arm": lane.name,
            "map_scope_policy": map_scope_value,
            "model_form": model_form_value,
            "live_model_version": live_model_version,
            "live_ordinal_sha256": _file_sha256(
                output_dir / version / ORDINAL_FILENAME
            ),
            "live_temperature_sha256": _file_sha256(
                output_dir / version / TEMPERATURE_FILENAME
            ),
            "live_model_form_sha256": _file_sha256(
                output_dir / version / MODEL_FORM_FILENAME
            ),
            "live_training_set_sha256": live_training_sha,
            "era_config_sha256": era_sha,
            "shadow_ordinal_sha256": _file_sha256(
                shadow_dir / ORDINAL_FILENAME
            ),
            "shadow_temperature_sha256": _file_sha256(
                shadow_dir / TEMPERATURE_FILENAME
            ),
            "shadow_model_form_sha256": _file_sha256(
                shadow_dir / MODEL_FORM_FILENAME
            ),
            "n_train": int(shadow_model.n_train),
            "converged": bool(shadow_model.converged),
            "cold_start_priors_count": cold_start_priors_count,
            "trained_at": _trained_at_now(),
        }
        if procedure_meta is not None:
            provenance["live_model_form"] = live_model_form[
                "model_form"
            ]["name"]
            provenance.update(procedure_meta)
        _write_json_atomic(provenance_path, provenance)
        logger.info(
            "shadow %s: trained on %d maps (converged=%s, "
            "cold_start_priors=%d)",
            lane.name,
            shadow_model.n_train,
            shadow_model.converged,
            cold_start_priors_count,
        )
        if procedure_meta is not None:
            logger.info(
                "shadow %s: T=%.6f T_all=%.6f procedure=%s folds=%s "
                "rows=%d",
                lane.name,
                procedure_meta["temperature"],
                procedure_meta["temperature_oof_all"],
                procedure_meta["temperature_procedure"],
                procedure_meta["folds_used"],
                procedure_meta["n_rows_used"],
            )
        _append_summary(
            f"shadow {lane.name} train: trained"
            + (" (T at bound)" if at_bound else "")
        )
        return 0
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _build_scorer(
    output_dir, version: str, shadow_dir, pre_debut_entries,
    cold_start_priors_map, lane=None,
):
    """Build the two-arm map scorer with the flat-prior fallback.

    Args:
        output_dir: The parent directory holding the live version.
        version: The live dataset version subdirectory name.
        shadow_dir: The flat shadow model directory.
        pre_debut_entries: The loaded pre-debut entries, or ``None``.
        cold_start_priors_map: The loaded cold-start priors mapping, or
            ``None``.
        lane: Optional :class:`ShadowLane`; ``None`` means the default
            ``era_d00`` lane. Its ``name`` is the shadow arm key.

    Returns:
        A ``(scorer, cold_start_priors_used)`` pair: the callable from
        :func:`drivers.predict.make_map_scorer` and whether the cold
        start priors ended up in effect.

    Raises:
        ValueError: If the live or shadow arm directory lacks
            ``model_form.json``, or the artifact/policy validation
            fails without a priors-only cause.
        TypeError: Propagated from the artifact loaders for malformed
            input types.
        FileNotFoundError: If a required table/artifact is missing.
        KeyError: If a table/artifact lacks a required column/key.
    """
    lane = LANES[DEFAULT_LANE] if lane is None else lane
    model_dirs = {
        "live": Path(output_dir) / version,
        lane.name: Path(shadow_dir),
    }
    kwargs: dict[str, object] = {}
    if pre_debut_entries is not None:
        kwargs["pre_debut_entries"] = pre_debut_entries
    if cold_start_priors_map is not None:
        kwargs["cold_start_priors"] = cold_start_priors_map
    try:
        scorer = predict.make_map_scorer(
            output_dir, version, model_dirs, **kwargs
        )
    except (ValueError, TypeError) as exc:
        if cold_start_priors_map is None:
            raise
        logger.warning(
            "shadow %s: scorer construction with cold-start priors "
            "failed (%s); reconstructing without priors (flat default)",
            lane.name,
            exc,
        )
        retry_kwargs = dict(kwargs)
        retry_kwargs.pop("cold_start_priors", None)
        scorer = predict.make_map_scorer(
            output_dir, version, model_dirs, **retry_kwargs
        )
        return scorer, False
    return scorer, cold_start_priors_map is not None


def _build_shadow_entry(
    fixture: dict,
    as_of: str,
    as_of_era,
    scheduled_era,
    era_sha: str,
    live_model_version: str,
    dataset_version: str,
    provenance_sha: str,
    cold_start_priors_used: bool,
    pool: list[str],
    scored: dict,
    parity_checked: int,
    parity_mismatched: int,
    *,
    lane=None,
    shadow_model: dict | None = None,
) -> dict:
    """Build one shadow log entry (log_schema 1).

    The entry always has the era_d00 fields with ``arms = {"live":
    {...}, <lane name>: {...}}`` and ``kind = lane.log_kind``. For a
    non-default lane a ``shadow_model`` block (the D6 per-retrain model
    metadata copied from the provenance) is added before the
    ``content_hash`` is computed, so a retrain changes the hash.

    Args:
        fixture: The contract-validated predictions.json fixture dict.
        as_of: The artifact's ``generated_at`` string.
        as_of_era: The resolved as-of :class:`utils.config.Era`.
        scheduled_era: The resolved scheduled-at
            :class:`utils.config.Era`.
        era_sha: The current era-config SHA-256.
        live_model_version: The live model version string.
        dataset_version: The live dataset version string.
        provenance_sha: The shadow provenance file's SHA-256.
        cold_start_priors_used: Whether cold-start priors were in
            effect.
        pool: The scheduled-era pool list in config order.
        scored: The two-arm scorer result mapping.
        parity_checked: Number of greedy maps checked against the live
            artifact.
        parity_mismatched: Number of parity mismatches.
        lane: Optional :class:`ShadowLane`; ``None`` means the default
            ``era_d00`` lane.
        shadow_model: Optional ``shadow_model`` block to record (the
            new lane only; ``None`` adds no block).

    Returns:
        The JSON-serializable shadow entry dict including
        ``content_hash``.

    Raises:
        KeyError: If ``fixture`` lacks a required field or ``scored``
            lacks an arm/map.
        TypeError: If a probability cannot be coerced to float.
    """
    lane = LANES[DEFAULT_LANE] if lane is None else lane
    live_arm = {
        map_name: [float(value) for value in probs]
        for map_name, probs in scored["live"]
    }
    shadow_arm = {
        map_name: [float(value) for value in probs]
        for map_name, probs in scored[lane.name]
    }
    entry = {
        "log_schema": LOG_SCHEMA,
        "kind": lane.log_kind,
        "match_id": fixture["match_id"],
        "event": fixture["event"],
        "scheduled_at": fixture["scheduled_at"],
        "team_a_id": fixture["team_a"]["id"],
        "team_b_id": fixture["team_b"]["id"],
        "best_of": fixture["best_of"],
        "as_of": as_of,
        "logged_at": as_of,
        "as_of_era": {
            "name": as_of_era.name,
            "start": as_of_era.start.isoformat(),
        },
        "scheduled_era": {
            "name": scheduled_era.name,
            "start": scheduled_era.start.isoformat(),
        },
        "era_config_sha256": era_sha,
        "live_model_version": live_model_version,
        "dataset_version": dataset_version,
        "shadow_provenance_sha256": provenance_sha,
        "cold_start_priors_used": bool(cold_start_priors_used),
        "pool": list(pool),
        "arms": {"live": live_arm, lane.name: shadow_arm},
        "live_parity": {
            "checked": int(parity_checked),
            "mismatched": int(parity_mismatched),
        },
    }
    if shadow_model is not None:
        entry["shadow_model"] = dict(shadow_model)
    entry["content_hash"] = _shadow_content_hash(entry)
    return entry


def _run_forecast(args) -> int:
    """Run the ``forecast`` subcommand end to end for the selected lane.

    Args:
        args: The parsed argparse namespace (``version``,
            ``site_version``, ``output_dir``, ``shadow_dir``,
            ``max_seconds``, ``lane``).

    Returns:
        ``0`` on success, a no-op or a handled skip.

    Raises:
        ValueError: If ``args.lane`` is unknown, if the predictions
            artifact is malformed or fails contract validation, if the
            existing shadow log is malformed, or if the artifact's
            generated_at is unparseable (propagated).
        FileNotFoundError: If the site predictions artifact is missing
            (propagated).
        OSError / KeyError / TypeError: Propagated from table reads,
            artifact parsing or the log write.
    """
    lane = _lane_from_args(args)
    output_dir = Path(args.output_dir)
    version = args.version
    site_version = (
        args.site_version
        if getattr(args, "site_version", None)
        else version
    )
    shadow_dir = _shadow_dir_from_args(args)
    predictions_path = (
        output_dir / site_version / "predictions.json"
    )
    artifact = json.loads(predictions_path.read_text(encoding="utf-8"))
    contract.validate_artifact(artifact)
    as_of = artifact["generated_at"]
    fixtures = list(artifact["fixtures"])
    provenance_path = shadow_dir / PROVENANCE_FILENAME
    if not fixtures:
        suffix = _temperature_suffix(
            lane, _load_provenance(provenance_path)
        )
        logger.info(
            "shadow %s: predictions.json has zero fixtures; no-op",
            lane.name,
        )
        _append_summary(
            f"shadow {lane.name} forecast: 0 fixtures, 0 appended, "
            f"0 skipped, parity 0/0{suffix}"
        )
        return 0

    provenance = _load_provenance(provenance_path)
    if provenance is None:
        logger.warning(
            "shadow %s: shadow stale/absent (%s missing or "
            "malformed); appending nothing",
            lane.name,
            provenance_path,
        )
        _append_summary(
            f"shadow {lane.name} forecast: shadow stale/absent; "
            "nothing appended"
        )
        return 0
    live_training_sha = _live_training_set_sha256(output_dir, version)
    try:
        era_sha = _era_config_sha256()
    except (OSError, KeyError, ValueError):
        era_sha = ""
    paired = _provenance_current(
        provenance,
        output_dir,
        version,
        shadow_dir,
        live_training_sha,
        era_sha,
    ) and _provenance_matches_lane(provenance, lane)
    if not paired:
        suffix = _temperature_suffix(lane, provenance)
        logger.warning(
            "shadow %s: shadow stale/absent (provenance pairing "
            "mismatch); appending nothing",
            lane.name,
        )
        _append_summary(
            f"shadow {lane.name} forecast: shadow stale/absent; "
            f"nothing appended{suffix}"
        )
        return 0
    shadow_model_block = None
    if lane.name != ARM:
        try:
            shadow_model_block = _shadow_model_block(provenance)
        except (KeyError, TypeError):
            suffix = _temperature_suffix(lane, provenance)
            logger.warning(
                "shadow %s: shadow stale/absent (provenance lacks "
                "shadow_model metadata); appending nothing",
                lane.name,
            )
            _append_summary(
                f"shadow {lane.name} forecast: shadow stale/absent; "
                f"nothing appended{suffix}"
            )
            return 0

    pre_debut_entries, cold_start_priors_map = (
        export_predictions.predictor_inputs(output_dir, version)
    )
    scorer, cold_start_priors_used = _build_scorer(
        output_dir,
        version,
        shadow_dir,
        pre_debut_entries,
        cold_start_priors_map,
        lane,
    )
    era_config = _load_era_config()
    as_of_dt = datetime.fromisoformat(as_of)
    provenance_sha = _file_sha256(provenance_path)
    live_model_version = model_provenance.read_model_version(
        output_dir, version
    )
    dataset_version = artifact.get("dataset_version", version)

    log_path = shadow_dir / LOG_FILENAME
    existing_text = ""
    existing_entries: list[dict] = []
    if log_path.exists():
        existing_text = log_path.read_text(encoding="utf-8")
        existing_entries = _read_shadow_log(log_path)

    sorted_fixtures = sorted(
        fixtures,
        key=lambda item: (
            str(item.get("scheduled_at", "")),
            str(item.get("match_id", "")),
        ),
    )
    started = time.monotonic()
    new_entries: list[dict] = []
    appended = 0
    skipped = 0
    total_checked = 0
    total_mismatched = 0
    for index, fixture in enumerate(sorted_fixtures):
        if (
            index > 0
            and (time.monotonic() - started) >= args.max_seconds
        ):
            left = len(sorted_fixtures) - index
            logger.warning(
                "shadow %s: time budget %.1fs reached; %d "
                "fixture(s) left unscheduled",
                lane.name,
                float(args.max_seconds),
                left,
            )
            skipped += left
            break
        try:
            scheduled_at = fixture["scheduled_at"]
            scheduled_dt = datetime.fromisoformat(scheduled_at)
            as_of_era = era_config.era_as_of(as_of_dt)
            scheduled_era = era_config.era_as_of(scheduled_dt)
            pool = list(scheduled_era.map_pool)
            scored = scorer(
                fixture["team_a"]["id"],
                fixture["team_b"]["id"],
                fixture["best_of"],
                pool,
                as_of,
                event_name=fixture["event"],
            )
            live_by_map = dict(scored["live"])
            parity_checked = 0
            parity_mismatched = 0
            for per_map in fixture["overall"]["per_map"]:
                parity_checked += 1
                logged = tuple(
                    float(value) for value in per_map["probabilities"]
                )
                got = live_by_map.get(per_map["map_name"])
                if got is None or tuple(
                    float(value) for value in got
                ) != logged:
                    parity_mismatched += 1
            if parity_mismatched:
                logger.warning(
                    "shadow %s: fixture %s live parity mismatch "
                    "%d/%d",
                    lane.name,
                    fixture["match_id"],
                    parity_mismatched,
                    parity_checked,
                )
            entry = _build_shadow_entry(
                fixture,
                as_of,
                as_of_era,
                scheduled_era,
                provenance["era_config_sha256"],
                live_model_version,
                dataset_version,
                provenance_sha,
                cold_start_priors_used,
                pool,
                scored,
                parity_checked,
                parity_mismatched,
                lane=lane,
                shadow_model=shadow_model_block,
            )
        except (ValueError, KeyError, config_mod.ConfigError) as exc:
            logger.warning(
                "shadow %s: fixture %s skipped (%s: %s)",
                lane.name,
                fixture.get("match_id"),
                type(exc).__name__,
                exc,
            )
            skipped += 1
            continue
        total_checked += parity_checked
        total_mismatched += parity_mismatched
        prior = [
            existing
            for existing in existing_entries + new_entries
            if existing.get("match_id") == entry["match_id"]
        ]
        if prior and prior[-1].get("content_hash") == entry["content_hash"]:
            continue
        new_entries.append(entry)
        appended += 1

    if new_entries:
        _write_shadow_log_atomic(log_path, existing_text, new_entries)
    matched = total_checked - total_mismatched
    suffix = _temperature_suffix(lane, provenance)
    summary = (
        f"shadow {lane.name} forecast: {len(fixtures)} fixtures, "
        f"{appended} appended, {skipped} skipped, "
        f"parity {matched}/{total_checked}{suffix}"
    )
    logger.info(summary)
    _append_summary(summary)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the shadow_era.py command line.

    Args:
        argv: The argument list to parse; ``None`` (the default) uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``subcommand`` in
        ``{"train", "forecast"}``, ``lane`` (default ``"era_d00"``,
        choices are the keys of :data:`LANES`), ``version`` (default
        ``"v1"``), ``output_dir`` (default ``data``), ``shadow_dir``
        (default ``None`` meaning ``<output-dir>/<lane directory>``),
        and for ``forecast`` also ``site_version`` (default ``None``
        meaning ``version``) and ``max_seconds`` (default ``600``,
        int).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour), including a negative ``--max-seconds`` or an
            unknown ``--lane``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train or forecast an M45/M56c shadow arm (era_d00 or "
            "l0p1_last2; never displayed; never alters live outputs)."
        )
    )
    subparsers = parser.add_subparsers(
        dest="subcommand", required=True
    )
    train = subparsers.add_parser(
        "train", help="train the shadow arm in lock-step with live"
    )
    train.add_argument(
        "--lane",
        choices=tuple(LANES),
        default=DEFAULT_LANE,
        help="shadow lane (default: era_d00)",
    )
    train.add_argument(
        "--version", default="v1", help="dataset version (default: v1)"
    )
    train.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory the live version lives under (default: data)",
    )
    train.add_argument(
        "--shadow-dir",
        default=None,
        help=(
            "shadow directory (default: <output-dir>/shadow_era_d00 "
            "for era_d00, <output-dir>/shadow_l0p1_last2 for "
            "l0p1_last2)"
        ),
    )
    forecast = subparsers.add_parser(
        "forecast", help="score both arms on every scheduled-era pool map"
    )
    forecast.add_argument(
        "--lane",
        choices=tuple(LANES),
        default=DEFAULT_LANE,
        help="shadow lane (default: era_d00)",
    )
    forecast.add_argument(
        "--version", default="v1", help="dataset version (default: v1)"
    )
    forecast.add_argument(
        "--site-version",
        default=None,
        help=(
            "site directory holding predictions.json (default: "
            "--version)"
        ),
    )
    forecast.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="parent directory (default: data)",
    )
    forecast.add_argument(
        "--shadow-dir",
        default=None,
        help=(
            "shadow directory (default: <output-dir>/shadow_era_d00 "
            "for era_d00, <output-dir>/shadow_l0p1_last2 for "
            "l0p1_last2)"
        ),
    )
    forecast.add_argument(
        "--max-seconds",
        type=int,
        default=DEFAULT_MAX_SECONDS,
        help="soft wall-clock cap on fixture scheduling (default: 600)",
    )
    args = parser.parse_args(argv)
    if (
        args.subcommand == "forecast"
        and args.max_seconds < 0
    ):
        parser.error("--max-seconds must be >= 0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run one shadow_era subcommand end to end.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success, a no-op or a handled skip; ``2`` on a usage
        error (argparse); ``1`` when ``train`` artifact validation
        fails; otherwise the return code of the invoked subcommand.

    Raises:
        FileNotFoundError: If a required table or artifact is missing
            (propagated).
        ValueError: If an artifact/config/log is malformed or
            validation fails (propagated where not handled).
        KeyError / TypeError / OSError: Propagated from loaders,
            artifact decoding or file I/O.
        ConfigError: Propagated where not caught by a per-fixture
            forecast guard.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.subcommand == "train":
        return _run_train(args)
    return _run_forecast(args)


if __name__ == "__main__":
    sys.exit(main())
