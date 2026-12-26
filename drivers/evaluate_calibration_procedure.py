"""M56b (task 164) calibration-procedure (temperature) study driver.

Research-only driver. It scores the 12 pre-registered (lambda,
procedure) cells of the calibration-procedure family on the decisive
world_multi CV, the four world-only targets and the 12 Kickoff 2027
fixtures, then writes the R4 study report and the frozen Kickoff table.

Nothing live changes: all artifacts are gitignored research outputs
under the report's ``.d/`` directory or the task artifacts directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drivers import (
    check_model_promotion,
    cold_start_priors,
    evaluate_model_scale,
    train_model_form,
)
from drivers import (
    evaluate as evaluate_driver,
)
from drivers import (
    tune_temporal_policy as tune,
)
from drivers.evaluate_region_splits import load_tables
from evaluation import harness, region_splits
from models import ordinal_logit
from utils import asof

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 2026
CV_SEED_OFFSET = 0
PC_SEED_OFFSETS = {"pc_1": 20, "pc_2": 21}
Z_975 = 1.959964
T_GRID_LOW = 0.05
T_GRID_HIGH = 20.0
TIE_TOLERANCE = 1e-12

PROTECTED_REPORT_SUBDIRS = (
    "world",
    "v1",
    "shadow_era_d00",
)

BASE_CELL = "l1p0_oofall"

# The ordered 12 cells: (name, lambda, procedure, block). The observed
# block cells were seen in task 162 and are ineligible for selection;
# the selectable block is the 6 new cells; l1p0_oofall is BASE.
CELLS = (
    ("l1p0_oofall", 1.0, "oof_all", "base"),
    ("l1p0_off", 1.0, "off", "observed"),
    ("l0p3_off", 0.3, "off", "observed"),
    ("l0p1_off", 0.1, "off", "observed"),
    ("l0p3_oofall", 0.3, "oof_all", "observed"),
    ("l0p1_oofall", 0.1, "oof_all", "observed"),
    ("l1p0_last2", 1.0, "oof_last2", "selectable"),
    ("l0p3_last2", 0.3, "oof_last2", "selectable"),
    ("l0p1_last2", 0.1, "oof_last2", "selectable"),
    ("l1p0_shrunk", 1.0, "oof_shrunk", "selectable"),
    ("l0p3_shrunk", 0.3, "oof_shrunk", "selectable"),
    ("l0p1_shrunk", 0.1, "oof_shrunk", "selectable"),
)

LAMBDA_FORM_NAMES = {
    1.0: "m48_sep_wide",
    0.3: "m48c_lam03",
    0.1: "m56_l2_0p1",
}

LAMBDA_R1_NAMES = {
    1.0: "base",
    0.3: "l2_0p3",
    0.1: "l2_0p1",
}

LAMBDA_LABELS = {
    1.0: "l2_1p0",
    0.3: "l2_0p3",
    0.1: "l2_0p1",
}

OOFALL_CELL_BY_LAMBDA = {
    1.0: "l1p0_oofall",
    0.3: "l0p3_oofall",
    0.1: "l0p1_oofall",
}

TARGET_NAMES = (
    "t25_late",
    "t25_kickoff",
    "t26_live",
    "t26_kickoff",
)

TARGET_ROLES = {
    "t25_late": "A4a_selectable_2025_analogue",
    "t25_kickoff": "descriptive_opener_prior_biased",
    "t26_live": "A4b_live_path_descriptive_2026",
    "t26_kickoff": "descriptive_opener_closest_analogue",
}

TARGET_SEED_OFFSETS = {
    "t25_late": 0,
    "t25_kickoff": 1,
    "t26_live": 3,
    "t26_kickoff": 4,
}

TARGET_EXPECTED_COUNTS = {
    "t25_late": (168, 62),
    "t25_kickoff": (235, 88),
    "t26_live": (197, 75),
    "t26_kickoff": (320, 120),
}

GENERIC_TARGETS = (
    "t25_late",
    "t25_kickoff",
    "t26_kickoff",
)

# D2 prototype live-path temperatures (world train split only; disclosed
# at PLAN). T_all is bit-exact; the others match within 1e-12.
PROTOTYPE_LIVE_T = {
    1.0: {
        "oof_all": 0.6637520512605343,
        "off": 1.0,
        "oof_last2": 0.5033235981983405,
        "oof_shrunk": 0.7371233743916278,
    },
    0.3: {
        "oof_all": 1.4542154334489537,
        "off": 1.0,
        "oof_last2": 0.8181179409348108,
        "oof_shrunk": 1.3034309757783689,
    },
    0.1: {
        "oof_all": 2.8892256167887904,
        "off": 1.0,
        "oof_last2": 1.1177376358858375,
        "oof_shrunk": 1.9738777322304477,
    },
}

PROTOTYPE_EXTRA_SHRUNK = {
    1.0: {"0.25": 0.865, "1.0": 0.684},
    0.3: {"0.25": 1.168, "1.0": 1.405},
    0.1: {"0.25": 1.530, "1.0": 2.435},
}

# D3 observed-block reference values (full precision, from R1/R2 at
# PLAN). G-PRE compares the R4 recomputation against these within 1e-6.
OBSERVED_REFERENCE = {
    "base": {
        "ll": 1.0235764088784616,
        "slope_point": 1.6488350647161945,
        "slope_low": 1.2297482200122833,
        "slope_high": 2.0718659216594153,
        "sharpness": 0.039285384173116084,
    },
    "cv": {
        "l1p0_off": {
            "delta": 0.0005433900073064102,
            "se": 0.0006373511744652251,
            "ci_low": -0.0007210883616907397,
            "ci_high": 0.0017772823529283812,
            "slope_point": 1.9112583891079458,
            "slope_low": 1.4505838096630137,
            "slope_high": 2.3848646839504375,
            "sharpness": 0.035674039206425416,
        },
        "l0p3_off": {
            "delta": -0.0026385340278922698,
            "se": 0.001083069411018657,
            "ci_low": -0.004796894619247971,
            "ci_high": -0.0005513405090524285,
            "slope_point": 1.2873312321002224,
            "slope_low": 0.9882732289396456,
            "slope_high": 1.5994036224237327,
            "sharpness": 0.05419652824707107,
        },
        "l0p1_off": {
            "delta": -0.0034773687261187014,
            "se": 0.001960308209544542,
            "ci_low": -0.0073443461377554545,
            "ci_high": 0.00033992090146806286,
            "slope_point": 1.0210479587908827,
            "slope_low": 0.7878450377401173,
            "slope_high": 1.2694857896318243,
            "sharpness": 0.06811324846948463,
        },
        "l0p3_oofall": {
            "delta": 0.0007717958693393978,
            "se": 0.0003594694927160295,
            "ci_low": 6.704219195648188e-05,
            "ci_high": 0.001476136721599842,
            "slope_point": 1.7992243116124822,
            "slope_low": 1.3386252290751173,
            "slope_high": 2.2742647096692834,
            "sharpness": 0.03513969218873219,
        },
        "l0p1_oofall": {
            "delta": 0.0018803988229745272,
            "se": 0.0007189400539688489,
            "ci_low": 0.0004737638153051706,
            "ci_high": 0.0032919570631791723,
            "slope_point": 1.9353780355636452,
            "slope_low": 1.4234976911551038,
            "slope_high": 2.469758581086321,
            "sharpness": 0.03136843835031567,
        },
    },
    "t25_late_base_ll": 1.0776297696697599,
    "t25_late_delta": {
        "l1p0_off": -0.0015709350822248336,
        "l0p3_off": 0.0027461377396755804,
        "l0p1_off": 0.009582173442756803,
        "l0p3_oofall": -0.0012379590474538293,
        "l0p1_oofall": -0.00167235213560879,
    },
    "observed_failing_gates": {
        "l1p0_off": {"A1", "A2", "A3"},
        "l0p3_off": {"A4a"},
        "l0p1_off": {"A1s", "A4a"},
        "l0p3_oofall": {"A1", "A2", "A3"},
        "l0p1_oofall": {"A1", "A2", "A3"},
    },
}

POWER_STATEMENT = (
    "Power: the live-corpus targets have SE about 0.005 against "
    "effects of about 0.003, so A4a/A4b are non-contradiction gates "
    "only, not evidence of improvement."
)

PROSPECTIVE_PROTOCOL = {
    "pc_1": {
        "name": "week-1 read (descriptive)",
        "population": (
            "actually played maps of the 12 frozen Kickoff 2027 "
            "fixtures; forfeits and unplayed maps excluded"
        ),
        "after": "the last frozen fixture 801942 (2027-01-15T18:00Z)",
        "metrics": [
            (
                "paired map 4-way LL from frozen per-pool-map "
                "probabilities looked up by map name vs frozen BASE"
            ),
            "series binary LL on the 12 series",
            "candidate minus BASE",
        ],
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED + PC_SEED_OFFSETS["pc_1"],
            "cluster": "match",
        },
        "contradiction_flag": (
            "for c*: point delta > 0 (does not block)"
        ),
        "power": "about 12 matches / 30 maps: no power; descriptive",
    },
    "pc_2": {
        "name": "Kickoff-end read (confirmation step)",
        "population": (
            "every played map of every Kickoff 2027 fixture with a "
            "live forecast-log entry"
        ),
        "replay_rule": (
            "for each match take the last live refresh whose as-of "
            "precedes scheduled_at, replay its export in a replica "
            "with the D8 vector capture, and score the frozen BASE "
            "and frozen c* artifacts on the identical vectors"
        ),
        "primary_endpoint": (
            "paired map 4-way LL delta = c* - BASE (both frozen), "
            "10000-draw match-cluster bootstrap, seed 2026+21"
        ),
        "secondary": [
            (
                "c* vs live as served if live was retrained during "
                "the Kickoff"
            ),
            "c* slope [CI]",
            "sharpness",
        ],
        "confirmation_rule": (
            "CONFIRMED iff delta point <= 0 and the c* slope CI high "
            ">= 1 (not significantly over-sharp); otherwise NOT "
            "CONFIRMED"
        ),
        "power": (
            "about 120 matches / 300 maps gives SE about 0.004-0.005: "
            "non-contradiction evidence, not proof"
        ),
        "if_not_candidate": (
            "if the D6 verdict is not candidate_for_prospective_check, "
            "PC-2 is descriptive for c_raw and the lambda-1 selectable "
            "cells with no confirmation claim"
        ),
        "live_change": (
            "only CONFIRMED plus an explicit user decision may open a "
            "live change in a separate task"
        ),
    },
}


def _cell_def(name: str) -> tuple[str, float, str, str]:
    """Return the ordered ``(name, lambda, procedure, block)`` tuple.

    Args:
        name: Cell name from :data:`CELLS`.

    Returns:
        The matching cell tuple.

    Raises:
        ValueError: If ``name`` is not one of the 12 cells.
    """
    for cell in CELLS:
        if cell[0] == name:
            return cell
    raise ValueError(f"unknown calibration-procedure cell {name!r}")


def _cell_map(name: str) -> dict:
    """Return one cell as a plain mapping.

    Args:
        name: Cell name from :data:`CELLS`.

    Returns:
        A dict with ``name``, ``l2_lambda``, ``temperature_procedure``
        and ``block``.

    Raises:
        ValueError: If ``name`` is not one of the 12 cells.
    """
    cell_name, lam, proc, block = _cell_def(name)
    return {
        "name": cell_name,
        "l2_lambda": float(lam),
        "temperature_procedure": proc,
        "block": block,
    }


def _normalize_cell(cell) -> dict:
    """Normalize a cell name or mapping into a plain cell dict.

    Args:
        cell: A cell name string or a mapping carrying at least
            ``name``.

    Returns:
        A dict with ``name``, ``l2_lambda``,
        ``temperature_procedure`` and ``block``.

    Raises:
        ValueError: If the cell name is unknown or the mapping lacks
            ``name``.
    """
    if isinstance(cell, str):
        return _cell_map(cell)
    if not isinstance(cell, Mapping):
        raise ValueError(  # noqa: TRY004
            "cell must be a cell name or mapping, got "
            f"{type(cell).__name__}"
        )
    name = str(cell["name"])
    base = _cell_map(name)
    for key in ("l2_lambda", "temperature_procedure", "block"):
        if key in cell and cell[key] is not None:
            base[key] = cell[key]
    base["l2_lambda"] = float(base["l2_lambda"])
    return base


def _sha256_file(path: Path) -> str:
    """Return the hex sha256 digest of a file's bytes.

    Args:
        path: The file path to read.

    Returns:
        The lowercase hex sha256 digest.

    Raises:
        FileNotFoundError / OSError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    """Load one JSON file as a dict.

    Args:
        path: The JSON path to read.

    Returns:
        The parsed dict.

    Raises:
        FileNotFoundError / OSError / json.JSONDecodeError: Propagated.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, obj: Mapping) -> Path:
    """Write one JSON object atomically with deterministic formatting.

    Creates the parent directory, writes
    ``json.dumps(obj, indent=2, sort_keys=True) + "\\n"`` to a sibling
    temporary file and replaces ``path``.

    Args:
        path: Destination path.
        obj: JSON-serializable mapping.

    Returns:
        The destination ``Path``.

    Raises:
        OSError / TypeError: Propagated from the filesystem or JSON
            serializer.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(target)
    return target


def served_probs(checkpoint: Mapping[str, object], procedure: str):
    """Return the served probability matrix of one checkpoint.

    Args:
        checkpoint: A tune-style checkpoint carrying ``probs`` with
            ``ordinal`` and ``temperature`` ``(n, 4)`` rows.
        procedure: Temperature procedure name: ``off`` serves the
            ordinal probabilities, any other registered procedure
            serves the temperature probabilities.

    Returns:
        An ``(n, 4)`` float ``numpy.ndarray`` of the served
        probabilities.

    Raises:
        ValueError: If ``procedure`` is not one of ``off``,
            ``oof_all``, ``oof_last2`` or ``oof_shrunk``, or if the
            stored matrix is not a 2-D ``(n, 4)`` block.
        KeyError: If ``probs`` or the required arm is missing.
    """
    valid = ("off", "oof_all", "oof_last2", "oof_shrunk")
    if procedure not in valid:
        raise ValueError(
            f"unknown temperature procedure {procedure!r}; expected "
            f"one of {valid}"
        )
    arm = "ordinal" if procedure == "off" else "temperature"
    probs = np.asarray(
        checkpoint["probs"][arm], dtype=float
    )
    if probs.ndim != 2 or probs.shape[1] != 4:
        raise ValueError(
            f"stored {arm} probs must be an (n, 4) block, got shape "
            f"{probs.shape}"
        )
    return probs


def _check_exact_equal(
    left, right, label: str, *, ctx: str
) -> None:
    """Assert two JSON-loaded values are exactly equal.

    Args:
        left: First value (lists/dicts/floats from JSON).
        right: Second value.
        label: Field label for the error message.
        ctx: Context label (checkpoint/config name).

    Returns:
        Nothing.

    Raises:
        ValueError: If the values are not exactly equal.
    """
    if left != right:
        raise ValueError(
            f"{ctx}: {label} mismatch (G-BASE/G-R1X/bit-exact check)"
        )


def _check_g_base(r1_base: Mapping, r3_base: Mapping) -> dict:
    """Assert G-BASE between R1 BASE and R3 BASE checkpoints.

    G-BASE requires bit-exact equality on ``match_ids``,
    ``map_indices``, ``window_indices`` and every
    ``losses[kind][metric]`` for both kinds and all three metrics.

    Args:
        r1_base: The R1 ``base.json`` checkpoint.
        r3_base: The R3 ``base.json`` checkpoint.

    Returns:
        A small summary dict naming the compared fields.

    Raises:
        ValueError: On any mismatch.
    """
    for key in ("match_ids", "map_indices", "window_indices"):
        _check_exact_equal(
            r3_base.get(key), r1_base.get(key), key, ctx="G-BASE"
        )
    for kind in ("ordinal", "temperature"):
        for metric in (
            "map_log_loss",
            "map_binary_log_loss",
            "map_rps",
        ):
            label = f"losses.{kind}.{metric}"
            _check_exact_equal(
                r3_base["losses"][kind][metric],
                r1_base["losses"][kind][metric],
                label,
                ctx="G-BASE",
            )
    return {
        "fields": [
            "match_ids",
            "map_indices",
            "window_indices",
            "losses.ordinal",
            "losses.temperature",
        ],
        "max_abs_diff": 0.0,
    }


def _check_g_r1x(r3_ckpt: Mapping, r1_ckpt: Mapping) -> None:
    """Assert G-R1X between one R3 checkpoint and its R1 lambda twin.

    Procedures never change fits: the ordinal probabilities must be
    bit-exact, every window's ``coefficients`` dict must be identical
    and ``temperature_detail.temperature_oof_all`` must equal the R1
    window's ``temperature`` bit-exactly. A config without a
    procedure (BASE, ``oof_all``) carries no ``temperature_detail``
    and its all-rows ``temperature`` field is compared instead.

    Args:
        r3_ckpt: One R3 checkpoint.
        r1_ckpt: The R1 checkpoint of the same lambda.

    Returns:
        Nothing.

    Raises:
        ValueError: On any key, ordinal-probability, coefficient or
            ``temperature_oof_all`` mismatch.
    """
    ctx = f"G-R1X[{r3_ckpt.get('config')}]"
    for key in (
        "match_ids",
        "map_indices",
        "window_indices",
        "outcome_ordinal",
    ):
        if key in r1_ckpt:
            _check_exact_equal(
                r3_ckpt.get(key), r1_ckpt.get(key), key, ctx=ctx
            )
    r3_ord = np.asarray(
        r3_ckpt["probs"]["ordinal"], dtype=float
    )
    r1_ord = np.asarray(
        r1_ckpt["probs"]["ordinal"], dtype=float
    )
    if not np.array_equal(r3_ord, r1_ord):
        raise ValueError(
            f"{ctx}: probs.ordinal differs from R1 "
            "(G-R1X bit-exact check)"
        )
    r3_windows = list(r3_ckpt.get("window_detail") or [])
    r1_windows = list(r1_ckpt.get("window_detail") or [])
    if len(r3_windows) != len(r1_windows):
        raise ValueError(
            f"{ctx}: window_detail length {len(r3_windows)} differs "
            f"from R1 {len(r1_windows)}"
        )
    for pos, (r3_entry, r1_entry) in enumerate(
        zip(r3_windows, r1_windows)
    ):
        _check_exact_equal(
            r3_entry.get("coefficients"),
            r1_entry.get("coefficients"),
            f"window_detail[{pos}].coefficients",
            ctx=ctx,
        )
        detail = r3_entry.get("temperature_detail")
        if isinstance(detail, Mapping) and (
            "temperature_oof_all" in detail
        ):
            r3_t_all = float(detail["temperature_oof_all"])
            field = "temperature_detail.temperature_oof_all"
        else:
            if "temperature" not in r3_entry:
                raise ValueError(
                    f"{ctx}: window_detail[{pos}] lacks both "
                    "temperature_detail and temperature"
                )
            r3_t_all = float(r3_entry["temperature"])
            field = "temperature"
        r1_t = float(r1_entry["temperature"])
        if r3_t_all != r1_t:
            raise ValueError(
                f"{ctx}: window_detail[{pos}] {field} "
                f"{r3_t_all!r} differs from R1 temperature {r1_t!r}"
            )


def load_cv_cells(
    r1_dir: str | Path, r3_dir: str | Path
) -> dict:
    """Load and align all 12 CV cells' served probabilities.

    Loads the three R1 lambda checkpoints and the seven R3 checkpoints
    (BASE plus the six selectable ``tp_*`` cells), runs G-BASE and
    G-R1X, checks that every cell's ``(match_id, map_index)`` keys and
    outcomes equal BASE's, and builds each cell's served probability
    matrix (ordinal for ``off``, temperature otherwise).

    Args:
        r1_dir: The R1 report's ``.d/`` directory.
        r3_dir: The R3 report's ``.d/`` directory.

    Returns:
        A dict with ``match_ids`` (list), ``map_indices`` (list),
        ``keys`` (list of (match_id, map_index)), ``dates`` (list),
        ``outcome_ordinal``
        (int ndarray), ``cells`` (name -> dict with ``probs``,
        ``l2_lambda``, ``temperature_procedure``, ``block``,
        ``source`` and ``window_detail``), and ``gates`` (G-BASE and
        G-R1X summaries).

    Raises:
        FileNotFoundError: If a required checkpoint file is missing.
        ValueError: On any G-BASE, G-R1X, outcome or key-alignment
            mismatch.
    """
    r1_path = Path(r1_dir)
    r3_path = Path(r3_dir)
    r1_by_lambda: dict[float, dict] = {}
    for lam, name in LAMBDA_R1_NAMES.items():
        path = r1_path / f"{name}.json"
        r1_by_lambda[lam] = _load_json(path)
    r1_base = r1_by_lambda[1.0]
    r3_base = _load_json(r3_path / "base.json")
    g_base = _check_g_base(r1_base, r3_base)
    r3_by_cell: dict[str, tuple[dict, float]] = {
        BASE_CELL: (r3_base, 1.0)
    }
    for cell_name, lam, _proc, block in CELLS:
        if block != "selectable":
            continue
        ckpt = _load_json(r3_path / f"tp_{cell_name}.json")
        r3_by_cell[cell_name] = (ckpt, lam)
    for cell_name, (ckpt, lam) in r3_by_cell.items():
        _check_g_r1x(ckpt, r1_by_lambda[lam])
    base_ids = r1_base["match_ids"]
    base_map_indices = r1_base["map_indices"]
    base_outcomes = r1_base["outcome_ordinal"]
    base_keys = list(
        zip(
            base_ids,
            [int(value) for value in base_map_indices],
        )
    )
    cells: dict[str, dict] = {}
    for cell_name, lam, proc, block in CELLS:
        if cell_name in r3_by_cell:
            ckpt, _ = r3_by_cell[cell_name]
            source = r3_path / (
                "base.json"
                if cell_name == BASE_CELL
                else f"tp_{cell_name}.json"
            )
        else:
            ckpt = r1_by_lambda[lam]
            source = r1_path / f"{LAMBDA_R1_NAMES[lam]}.json"
        keys = list(
            zip(
                ckpt["match_ids"],
                [int(v) for v in ckpt["map_indices"]],
            )
        )
        if keys != base_keys:
            raise ValueError(
                f"cell {cell_name}: (match_id, map_index) keys differ "
                "from BASE"
            )
        if ckpt.get("outcome_ordinal") != base_outcomes:
            raise ValueError(
                f"cell {cell_name}: outcome_ordinal differs from BASE"
            )
        cells[cell_name] = {
            "probs": served_probs(ckpt, proc),
            "l2_lambda": float(lam),
            "temperature_procedure": proc,
            "block": block,
            "source": str(source),
            "window_detail": list(
                ckpt.get("window_detail") or []
            ),
        }
    return {
        "match_ids": list(base_ids),
        "map_indices": [int(v) for v in base_map_indices],
        "keys": base_keys,
        "dates": [
            str(value) for value in r1_base.get("dates", [])
        ],
        "outcome_ordinal": np.asarray(base_outcomes, dtype=int),
        "cells": cells,
        "gates": {"g_base": g_base, "g_r1x": {"passed": True}},
    }


def live_path_temperature(
    form_name: str,
    procedure: str,
    tables: Sequence[pd.DataFrame],
    initial_ratings: Mapping[str, float] | None,
    *,
    artifact_dir: str | Path | None = None,
) -> tuple[float, dict]:
    """Compute one live-path cell's temperature and check its fit.

    Mirrors ``train_model_form.main``: builds the model-form design
    with :func:`train_model_form.build_model_form_design` (in-corpus
    priors when supplied), calls :func:`region_splits.fit_window` with
    the requested procedure (``None`` for ``oof_all``), asserts that
    the final model's :func:`models.ordinal_logit.to_dict` equals the
    trained artifact's ordinal JSON dict and that
    ``temperature_oof_all`` equals the artifact temperature
    bit-exactly, then returns ``(T, detail)``.

    Args:
        form_name: Model-form key (``m48_sep_wide``,
            ``m48c_lam03`` or ``m56_l2_0p1``).
        procedure: One of ``oof_all``, ``off``, ``oof_last2`` or
            ``oof_shrunk``.
        tables: The five live-world tables
            ``(matches, maps, labels, splits, player_map_stats)``.
        initial_ratings: In-corpus cold-start priors mapping, or
            ``None`` for flat priors.
        artifact_dir: Directory holding the trained
            ``ordinal_logit_model.json`` and
            ``temperature_scaling_model.json`` to assert against.

    Returns:
        A ``(temperature, detail)`` tuple: the procedure's live-path
        T (1.0 for ``off``, the artifact T for ``oof_all``, else the
        ``fit_window`` T) and its ``temperature_detail`` metadata dict.

    Raises:
        ValueError: If ``procedure`` is unknown, ``artifact_dir`` is
            missing, the final model JSON differs from the artifact,
            or ``temperature_oof_all`` differs from the artifact T.
        FileNotFoundError: If ``artifact_dir`` lacks a model JSON.
        KeyError: If a table lacks a required column.
    """
    valid = ("oof_all", "off", "oof_last2", "oof_shrunk")
    if procedure not in valid:
        raise ValueError(
            f"unknown temperature procedure {procedure!r}; expected "
            f"one of {valid}"
        )
    if artifact_dir is None:
        raise ValueError(
            "artifact_dir is required to assert the trained artifact"
        )
    matches_df, maps_df, labels_df, splits_df, pms_df = tables
    design = train_model_form.build_model_form_design(
        form_name,
        matches_df,
        maps_df,
        labels_df,
        splits_df,
        pms_df,
        initial_ratings=initial_ratings,
    )
    fit = region_splits.fit_window(
        design.X,
        design.y,
        design.rows["match_id"].to_numpy(),
        np.ones(len(design.rows), dtype=bool),
        design.train_matches_df,
        design.l2_lambda,
        feature_names=design.feature_names,
        penalty_weights=design.penalty_weights,
        row_is_cross=design.row_is_cross,
        cross_temperature_prior_sd=design.cross_temperature_prior_sd,
        temperature_procedure=(
            None if procedure == "oof_all" else procedure
        ),
    )
    artifact_path = Path(artifact_dir)
    ordinal_artifact = _load_json(
        artifact_path / "ordinal_logit_model.json"
    )
    temp_artifact = _load_json(
        artifact_path / "temperature_scaling_model.json"
    )
    model_dict = ordinal_logit.to_dict(fit.model)
    if model_dict != ordinal_artifact:
        raise ValueError(
            f"{form_name}/{procedure}: final ordinal model differs "
            "from the trained artifact"
        )
    artifact_t = float(temp_artifact["temperature"])
    if procedure == "oof_all":
        t_all = float(fit.temperature)
        if t_all != artifact_t:
            raise ValueError(
                f"{form_name}/{procedure}: temperature_oof_all "
                f"{t_all!r} differs from artifact T {artifact_t!r}"
            )
        return artifact_t, {
            "procedure": "oof_all",
            "temperature_oof_all": artifact_t,
        }
    detail = dict(fit.temperature_detail or {})
    t_all = float(detail.get("temperature_oof_all"))
    if t_all != artifact_t:
        raise ValueError(
            f"{form_name}/{procedure}: temperature_oof_all "
            f"{t_all!r} differs from artifact T {artifact_t!r}"
        )
    if procedure == "off":
        return 1.0, detail
    return float(fit.temperature), detail


def _live_cell_fingerprint(
    *,
    target: Mapping[str, object],
    cell: Mapping[str, object],
    temperature: float,
    git_head: str,
    inputs_sha256: Mapping[str, str] | None,
    priors_key_count: int,
) -> dict:
    """Build the resume fingerprint for one live-path cell.

    Args:
        target: The ``t26_live`` target dict.
        cell: Normalized cell dict.
        temperature: The procedure's live-path T.
        git_head: Git HEAD string.
        inputs_sha256: Input file hashes (may be ``None``).
        priors_key_count: Number of in-corpus priors.

    Returns:
        A JSON-serializable fingerprint dict covering schema,
        ``git_head``, target, cell, lambda, procedure, temperature,
        boundary, end, ``n_train``, ``n_target``, input hashes and the
        priors key count.

    Raises:
        KeyError: If the target's ``W`` arm or name is missing.
    """
    arm = target["arms"]["W"]
    return {
        "schema": SCHEMA_VERSION,
        "git_head": str(git_head),
        "target": str(target["name"]),
        "arm": "W",
        "cell": str(cell["name"]),
        "l2_lambda": float(cell["l2_lambda"]),
        "temperature_procedure": str(
            cell["temperature_procedure"]
        ),
        "temperature": float(temperature),
        "boundary": str(target["boundary"]),
        "end": str(target["end"]),
        "n_train": int(arm["n_train_rows"]),
        "n_target": int(target["n_target_rows"]),
        "inputs_sha256": {
            str(key): str(value)
            for key, value in sorted(
                (inputs_sha256 or {}).items()
            )
        },
        "priors_key_count": int(priors_key_count),
    }


def run_live_cell(
    cell,
    out_dir: str | Path,
    *,
    target: Mapping[str, object],
    temperature: float,
    source_dir: str | Path | None = None,
    output_dir: str | Path = "data",
    score_tables: Sequence[pd.DataFrame] | None = None,
    initial_ratings: Mapping[str, float] | None = None,
    git_head: str = "unknown",
    inputs_sha256: Mapping[str, str] | None = None,
    score_fn: Callable | None = None,
) -> dict:
    """Score one live-path cell with its procedure temperature.

    Copies the fresh lambda artifact dir into ``out_dir`` when
    ``source_dir`` is given, rewrites only ``temperature`` in the
    replica's ``temperature_scaling_model.json`` (recording the
    original), scores it with ``score_model_dir`` (or a stub
    ``score_fn``) including the in-corpus priors, recomputes the
    losses with ``region_splits.map_row_losses`` and asserts them
    against the scored frame within 1e-12, then writes the 162-format
    live checkpoint plus ``cell``, ``temperature_procedure`` and
    ``temperature``.

    A matching existing checkpoint (fingerprint equality) is returned
    without rescoring or rewriting.

    Args:
        cell: Cell name string or mapping.
        out_dir: The live-path cell artifact directory.
        target: The ``t26_live`` target dict (for the fingerprint).
        temperature: Target temperature for this cell.
        source_dir: Fresh lambda artifact directory to copy from; when
            ``None`` ``out_dir`` must already hold the artifacts.
        output_dir: Parent data directory for loading tables when
            ``score_tables`` is ``None``.
        score_tables: Optional preloaded
            ``(matches, maps, labels, splits, pms)`` tuple.
        initial_ratings: In-corpus priors passed to the scorer.
        git_head: Git HEAD recorded in the fingerprint.
        inputs_sha256: Input file hashes recorded in the fingerprint.
        score_fn: Optional scorer override with the
            ``score_model_dir(model_dir, tables, *, initial_ratings)``
            signature.

    Returns:
        The written (or matched existing) live checkpoint dict.

    Raises:
        ValueError: If the cell procedure is unknown, the recomputed
            losses disagree with the scored frame, or the target is
            not ``t26_live``.
        FileNotFoundError / KeyError: Propagated from copying or
            scoring.
    """
    cell_info = _normalize_cell(cell)
    if str(target["name"]) != "t26_live":
        raise ValueError(
            "run_live_cell only supports t26_live, got "
            f"{target['name']!r}"
        )
    procedure = str(cell_info["temperature_procedure"])
    if procedure not in ("oof_all", "off", "oof_last2", "oof_shrunk"):
        raise ValueError(
            f"unknown temperature procedure {procedure!r}"
        )
    out_path = Path(out_dir)
    priors_count = (
        0 if initial_ratings is None else len(initial_ratings)
    )
    expected_fp = _live_cell_fingerprint(
        target=target,
        cell=cell_info,
        temperature=float(temperature),
        git_head=git_head,
        inputs_sha256=inputs_sha256,
        priors_key_count=priors_count,
    )
    cell_name = str(cell_info["name"])
    checkpoint_path = out_path.parent / (
        f"t26_live__W__{cell_name}.json"
    )
    artifact_names = (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
    )
    if checkpoint_path.exists() and all(
        (out_path / name).exists() for name in artifact_names
    ):
        existing = _load_json(checkpoint_path)
        if existing.get("fingerprint") == expected_fp:
            logger.info(
                "skip live cell %s (fingerprint match)",
                cell_name,
            )
            return existing
    out_path.mkdir(parents=True, exist_ok=True)
    if source_dir is not None:
        source = Path(source_dir)
        if source.resolve() != out_path.resolve():
            for name in artifact_names:
                shutil.copy2(source / name, out_path / name)
    temp_path = out_path / "temperature_scaling_model.json"
    if not temp_path.exists():
        raise FileNotFoundError(
            f"temperature artifact missing in {out_path}"
        )
    started = time.perf_counter()
    temp_doc = _load_json(temp_path)
    original_temperature = float(temp_doc["temperature"])
    target_temperature = float(temperature)
    if target_temperature != original_temperature:
        temp_doc["temperature"] = target_temperature
        temp_path.write_text(
            json.dumps(temp_doc, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if score_tables is None:
        score_tables = (
            evaluate_model_scale._world_score_tables(
                Path(output_dir)
            )
        )
    scorer = (
        check_model_promotion.score_model_dir
        if score_fn is None
        else score_fn
    )
    scored = scorer(
        out_path,
        tuple(score_tables),
        initial_ratings=initial_ratings,
    )
    frame = scored["frame"]
    probs = frame[
        list(harness.PREDICTION_COLUMNS)
    ].to_numpy(dtype=float)
    y = frame["outcome_ordinal"].to_numpy(dtype=int)
    losses = region_splits.map_row_losses(probs, y)
    frame_ll = frame["log_loss"].to_numpy(dtype=float)
    diff = np.abs(losses["map_log_loss"] - frame_ll)
    if float(diff.max()) > 1e-12:
        raise ValueError(
            "recomputed log_loss disagrees with scored frame: "
            f"max abs diff {float(diff.max())}"
        )
    if (
        abs(
            float(losses["map_log_loss"].mean())
            - float(scored["log_loss"])
        )
        > 1e-12
    ):
        raise ValueError(
            "recomputed mean log_loss disagrees with score_model_dir"
        )
    model_dict = _load_json(
        out_path / "ordinal_logit_model.json"
    )
    feature_names = [
        str(name) for name in model_dict["feature_names"]
    ]
    coefficients = {
        name: float(value)
        for name, value in zip(
            feature_names, model_dict["coefficients"]
        )
    }
    keys = [
        [mid, int(mi)]
        for mid, mi in zip(
            frame["match_id"].tolist(),
            frame["map_index"]
            .to_numpy(dtype=int)
            .tolist(),
        )
    ]
    checkpoint = {
        "schema": SCHEMA_VERSION,
        "config": f"t26_live__W__{cell_name}",
        "family": "corpus",
        "label": "W",
        "cell": cell_name,
        "temperature_procedure": procedure,
        "temperature": target_temperature,
        "original_temperature": original_temperature,
        "fingerprint": expected_fp,
        "keys": keys,
        "match_ids": [item[0] for item in keys],
        "map_indices": [item[1] for item in keys],
        "dates": [
            str(value) for value in frame["date"].tolist()
        ],
        "y": [int(value) for value in y.tolist()],
        "probs": [
            [float(value) for value in row]
            for row in probs.tolist()
        ],
        "losses": {
            "map_log_loss": [
                float(value)
                for value in losses["map_log_loss"].tolist()
            ],
            "map_binary_log_loss": [
                float(value)
                for value in losses[
                    "map_binary_log_loss"
                ].tolist()
            ],
            "map_rps": [
                float(value)
                for value in losses["map_rps"].tolist()
            ],
        },
        "T": target_temperature,
        "coefficients": coefficients,
        "n_train": int(model_dict["n_train"]),
        "ordinal": None,
        "priors_key_count": int(priors_count),
        "sidecar_copied": None,
        "runtime_seconds": float(
            time.perf_counter() - started
        ),
    }
    _write_json_atomic(checkpoint_path, checkpoint)
    return checkpoint


def _delta_block(cell_stats: Mapping[str, object]) -> Mapping:
    """Return the delta-vs-BASE block from cell stats.

    Args:
        cell_stats: One cell's CV stats mapping.

    Returns:
        The delta mapping (``delta_vs_base`` or ``delta``).

    Raises:
        KeyError: If neither key is present.
    """
    if "delta_vs_base" in cell_stats:
        return cell_stats["delta_vs_base"]
    return cell_stats["delta"]


def _sharpness_point(cell_stats: Mapping[str, object]) -> float:
    """Return the sharpness point from cell stats.

    Args:
        cell_stats: One cell's stats mapping.

    Returns:
        The float sharpness point.

    Raises:
        KeyError / TypeError: If the sharpness block is malformed.
    """
    raw = cell_stats["sharpness"]
    if isinstance(raw, Mapping):
        return float(raw["point"])
    return float(raw)


def _slope_block(cell_stats: Mapping[str, object]) -> Mapping:
    """Return the slope summary from cell stats.

    Args:
        cell_stats: One cell's stats mapping.

    Returns:
        The slope summary mapping (``slope`` or ``slope_ci``).

    Raises:
        KeyError: If neither key is present.
    """
    if "slope" in cell_stats:
        return cell_stats["slope"]
    return cell_stats["slope_ci"]


def _world_ll_delta(
    world_stats: Mapping[str, Mapping[str, object]],
    target: str,
    cell: str,
) -> Mapping[str, object]:
    """Return one target/cell LL delta-vs-BASE block.

    Args:
        world_stats: Mapping target -> cell -> stats.
        target: Target name.
        cell: Cell name.

    Returns:
        A delta mapping with ``point``, ``se``, ``ci95_low`` and
        ``ci95_high`` (or the nested ``ll4`` block).

    Raises:
        KeyError: If the target or cell is missing.
    """
    entry = world_stats[target][cell]
    if "delta_vs_base" in entry:
        delta = entry["delta_vs_base"]
        if "ll4" in delta:
            return delta["ll4"]
        return delta
    for key in ("delta_ll", "ll_delta"):
        if key in entry:
            return entry[key]
    raise KeyError(
        f"world stats for {target}/{cell} lack a delta block"
    )


def _common_sense_evaluable(common_sense, cell: str) -> tuple[bool, bool]:
    """Return ``(evaluable, has_flag)`` for one cell's common sense.

    Args:
        common_sense: Mapping cell -> ``{"evaluable": bool,
            "flags": {"F1": list, "F2": list, "F3": list}}`` or
            ``None``.
        cell: Cell name.

    Returns:
        A ``(evaluable, has_flag)`` tuple; ``(False, True)`` when the
        cell is absent from ``common_sense``.

    Raises:
        ValueError: If a present entry is not a mapping.
    """
    if common_sense is None:
        return False, True
    entry = common_sense.get(cell)
    if entry is None:
        return False, True
    if not isinstance(entry, Mapping):
        raise ValueError(  # noqa: TRY004
            f"common sense entry for {cell!r} must be a mapping"
        )
    evaluable = bool(entry.get("evaluable", True))
    if "has_flag" in entry:
        has_flag = bool(entry["has_flag"])
    else:
        flags = entry.get("flags", {})
        if isinstance(flags, Mapping):
            has_flag = any(
                bool(value) for value in flags.values()
            )
        else:
            has_flag = bool(flags)
        for key in ("F1", "F2", "F3"):
            if entry.get(key):
                has_flag = True
    return evaluable, has_flag


def _gate_booleans(
    cell: str,
    cv_stats: Mapping[str, Mapping[str, object]],
    world_stats: Mapping[str, Mapping[str, object]],
    common_sense,
) -> dict:
    """Evaluate the D6 A1-A5 gate booleans for one candidate cell.

    Args:
        cell: Candidate cell name.
        cv_stats: Mapping cell -> CV stats (see
            :func:`decide_calibration_procedure`).
        world_stats: Mapping target -> cell -> world stats.
        common_sense: Mapping cell -> common-sense flags mapping (or
            ``None``).

    Returns:
        A dict with boolean keys ``A1``, ``A1s``, ``A2``, ``A3``,
        ``A4a``, ``A4b``, ``A5`` plus ``a5_evaluable``.

    Raises:
        KeyError: If a required stats entry is missing.
    """
    delta = _delta_block(cv_stats[cell])
    point = float(delta["point"])
    se = float(delta["se"])
    ci_high = float(delta["ci95_high"])
    a1 = (
        cell != BASE_CELL and -point > se
    )
    a1s = (
        cell != BASE_CELL and ci_high < 0.0
    )
    slope = _slope_block(cv_stats[cell])
    a2 = (
        float(slope["ci95_low"]) <= 1.0
        <= float(slope["ci95_high"])
    )
    a3 = _sharpness_point(cv_stats[cell]) > _sharpness_point(
        cv_stats[BASE_CELL]
    )
    a4a = (
        float(
            _world_ll_delta(world_stats, "t25_late", cell)[
                "point"
            ]
        )
        <= 0.0
    )
    a4b = (
        float(
            _world_ll_delta(world_stats, "t26_live", cell)[
                "point"
            ]
        )
        <= 0.0
    )
    evaluable, has_flag = _common_sense_evaluable(
        common_sense, cell
    )
    a5 = bool(evaluable and not has_flag)
    return {
        "A1": bool(a1),
        "A1s": bool(a1s),
        "A2": bool(a2),
        "A3": bool(a3),
        "A4a": bool(a4a),
        "A4b": bool(a4b),
        "A5": a5,
        "a5_evaluable": bool(evaluable),
    }


def _verdict_from_gates(
    gates: Mapping[str, bool], *, include_a1s: bool = True
) -> tuple[str, str | None]:
    """Apply the ordered D6 gate chain and return verdict/first failure.

    Args:
        gates: Mapping with A1, A1s, A2, A3, A4a, A4b and A5 booleans.
        include_a1s: Whether the A1s strict gate is in the chain.

    Returns:
        A ``(verdict, first_failed_gate)`` tuple: verdict is one of
        ``candidate_for_prospective_check``, ``world_multi_only``,
        ``fails_common_sense`` or ``BASE``; ``first_failed_gate`` is
        ``None`` when all pass.

    Raises:
        KeyError: If a required gate boolean is missing.
    """
    order = ["A1"]
    if include_a1s:
        order.append("A1s")
    order.extend(["A2", "A3", "A4a", "A4b", "A5"])
    first_failed = None
    for gate in order:
        if not bool(gates[gate]):
            first_failed = gate
            break
    if first_failed is None:
        return "candidate_for_prospective_check", None
    early = order[: order.index("A4a")]
    early_pass = all(bool(gates[gate]) for gate in early)
    a4a = bool(gates["A4a"])
    a4b = bool(gates["A4b"])
    if early_pass and not (a4a and a4b):
        return "world_multi_only", first_failed
    if (
        early_pass
        and a4a
        and a4b
        and not bool(gates["A5"])
    ):
        return "fails_common_sense", first_failed
    return "BASE", first_failed


def decide_calibration_procedure(
    cv_stats: Mapping[str, Mapping[str, object]],
    world_stats: Mapping[str, Mapping[str, object]],
    common_sense,
) -> dict:
    """Apply the pre-registered D6 selection and gate chain.

    Selection is one-SE over the 6 selectable cells only: ``c_raw`` is
    the argmin of mean served LL (ties within 1e-12 broken by
    ``(proc_rank, -lambda)`` with ``oof_last2`` 0 and ``oof_shrunk``
    1); ``c*`` is ``c_raw`` iff ``-delta_point > se`` else BASE.
    Gates A1 -> A1s -> A2 -> A3 -> A4a -> A4b -> A5 are then checked
    for ``c*`` (when ``c*`` is BASE the verdict is BASE and the gates
    are reported for ``c_raw`` as descriptive). The observed block is
    never chosen; each observed cell is also scored through the same
    chain as if it were ``c*``.

    Args:
        cv_stats: Mapping cell name -> dict with ``mean_ll``,
            ``delta_vs_base`` (point/se/ci95_low/ci95_high),
            ``slope`` (ci95_low/ci95_high) and ``sharpness`` (point
            float or dict).
        world_stats: Mapping target name -> cell name -> dict with
            ``delta_vs_base.ll4`` (or ``delta_ll``) carrying
            ``point``/``se``/``ci95_low``/``ci95_high``.
        common_sense: Mapping cell name -> ``{"evaluable": bool,
            "flags": {"F1": list, "F2": list, "F3": list}}`` or
            ``None``.

    Returns:
        A dict with ``c_raw``, ``chosen``, ``selection``,
        ``evaluated_cell``, ``gates`` (for the evaluated cell),
        ``chosen_gates``, ``c_raw_gates``, ``first_failed_gate``,
        ``verdict``, ``plain_one_se_verdict``,
        ``plain_one_se_first_failed_gate``, ``observed_cells``,
        ``a4`` and ``power_statement``.

    Raises:
        KeyError: If a required cell or world stats key is missing.
        ValueError: If the selectable block is malformed.
    """
    selectable = [
        cell
        for cell in CELLS
        if cell[3] == "selectable"
    ]
    losses = {
        name: float(cv_stats[name]["mean_ll"])
        for name, _lam, _proc, _block in selectable
    }
    min_loss = min(losses.values())
    tied = [
        name
        for name, value in losses.items()
        if value <= min_loss + TIE_TOLERANCE
    ]
    proc_rank = {"oof_last2": 0, "oof_shrunk": 1}
    cell_lambda = {
        name: float(lam)
        for name, lam, _proc, _block in selectable
    }
    cell_proc = {
        name: proc
        for name, _lam, proc, _block in selectable
    }
    c_raw = min(
        tied,
        key=lambda name: (
            proc_rank[cell_proc[name]],
            -cell_lambda[name],
        ),
    )
    raw_delta = _delta_block(cv_stats[c_raw])
    raw_point = float(raw_delta["point"])
    raw_se = float(raw_delta["se"])
    threshold_met = (
        c_raw != BASE_CELL and -raw_point > raw_se
    )
    chosen = c_raw if threshold_met else BASE_CELL
    c_raw_gates = _gate_booleans(
        c_raw, cv_stats, world_stats, common_sense
    )
    chosen_gates = _gate_booleans(
        chosen, cv_stats, world_stats, common_sense
    )
    if chosen == BASE_CELL:
        verdict, first_failed = _verdict_from_gates(
            chosen_gates, include_a1s=True
        )
        evaluated_cell = c_raw
        reported_gates = dict(c_raw_gates)
    else:
        verdict, first_failed = _verdict_from_gates(
            chosen_gates, include_a1s=True
        )
        evaluated_cell = chosen
        reported_gates = dict(chosen_gates)
    plain_verdict, plain_first = _verdict_from_gates(
        c_raw_gates, include_a1s=False
    )
    observed_cells: dict[str, dict] = {}
    for name, _lam, _proc, block in CELLS:
        if block != "observed":
            continue
        gates = _gate_booleans(
            name, cv_stats, world_stats, common_sense
        )
        cell_verdict, cell_first = _verdict_from_gates(
            gates, include_a1s=True
        )
        obs_plain, _obs_plain_first = _verdict_from_gates(
            gates, include_a1s=False
        )
        observed_cells[name] = {
            "ineligible": True,
            "reason": "values seen before this plan",
            "gates": gates,
            "failed_gates": sorted(
                gate
                for gate in (
                    "A1",
                    "A1s",
                    "A2",
                    "A3",
                    "A4a",
                    "A4b",
                    "A5",
                )
                if not gates[gate]
            ),
            "first_failed_gate": cell_first,
            "verdict": cell_verdict,
            "plain_one_se_verdict": obs_plain,
        }
    a4 = {}
    for target in ("t25_late", "t26_live"):
        block = dict(
            _world_ll_delta(world_stats, target, evaluated_cell)
        )
        a4[target] = {
            "cell": evaluated_cell,
            "delta": float(block["point"]),
            "se": float(block["se"]),
            "ci95_low": float(block["ci95_low"]),
            "ci95_high": float(block["ci95_high"]),
        }
    return {
        "c_raw": c_raw,
        "chosen": chosen,
        "selection": {
            "selectable_block": [
                name for name, *_rest in selectable
            ],
            "raw_delta_point": raw_point,
            "raw_se": raw_se,
            "threshold_met": bool(threshold_met),
            "rule": (
                "c_raw = argmin mean served LL over the 6 selectable "
                "cells (ties: oof_last2 then oof_shrunk, then larger "
                "lambda); c* = c_raw iff -delta > SE else BASE"
            ),
        },
        "evaluated_cell": evaluated_cell,
        "gates": reported_gates,
        "chosen_gates": chosen_gates,
        "c_raw_gates": c_raw_gates,
        "first_failed_gate": first_failed,
        "verdict": verdict,
        "plain_one_se_verdict": plain_verdict,
        "plain_one_se_first_failed_gate": plain_first,
        "observed_cells": observed_cells,
        "a4": a4,
        "power_statement": POWER_STATEMENT,
    }


def common_sense_flags(
    fixtures: Sequence[Mapping[str, object]],
    cell_probs: Mapping[str, Mapping[str, float]],
) -> dict:
    """Evaluate the pre-registered D8 F1-F3 common-sense flags.

    F1 fires when a side with at most 1 established player (est26) is
    favoured above 55% series probability over a side with at least 3
    established players; a missing roster (``est26`` ``None``) blocks
    F1 and is recorded in ``F1_na``. F2 fires on a cold-v-cold fixture
    with series ``P(A) > 0.75`` or ``< 0.25``. F3 fires on any
    ``|z| > 4`` entry supplied in a fixture's ``z_checks``.

    Args:
        fixtures: Sequence of fixture mappings with ``match_id``,
            ``est26_a``/``est26_b`` (int or ``None``),
            ``cold_start_a``/``cold_start_b`` (bool) and optional
            ``z_checks`` (sequence of ``{"map_name", "feature", "z"}``
            mappings).
        cell_probs: Mapping cell name -> mapping match_id -> series
            ``p_a`` float (or dict carrying ``p_a_series``).

    Returns:
        A mapping cell name -> dict with ``F1``, ``F2``, ``F3``
        (lists of flag dicts), ``F1_na`` (list of match ids), and
        ``has_flag`` / ``n_flags``.

    Raises:
        KeyError: If a cell's probabilities omit a fixture match id.
    """
    result: dict[str, dict] = {}
    for cell, by_match in cell_probs.items():
        f1_flags: list[dict] = []
        f2_flags: list[dict] = []
        f3_flags: list[dict] = []
        f1_na: list[str] = []
        for fixture in fixtures:
            mid = str(fixture["match_id"])
            raw = by_match[mid]
            if isinstance(raw, Mapping):
                p_a = float(raw["p_a_series"])
            else:
                p_a = float(raw)
            est_a = fixture.get("est26_a")
            est_b = fixture.get("est26_b")
            fav = "A" if p_a >= 0.5 else "B"
            p_fav = p_a if fav == "A" else 1.0 - p_a
            est_fav = est_a if fav == "A" else est_b
            est_oth = est_b if fav == "A" else est_a
            if est_fav is None or est_oth is None:
                f1_na.append(mid)
            elif (
                int(est_fav) <= 1
                and int(est_oth) >= 3
                and p_fav > 0.55
            ):
                f1_flags.append(
                    {
                        "match_id": mid,
                        "p_a_series": p_a,
                        "favourite": fav,
                        "est26_favourite": int(est_fav),
                        "est26_other": int(est_oth),
                    }
                )
            cold_a = bool(fixture.get("cold_start_a"))
            cold_b = bool(fixture.get("cold_start_b"))
            if cold_a and cold_b and (
                p_a > 0.75 or p_a < 0.25
            ):
                f2_flags.append(
                    {"match_id": mid, "p_a_series": p_a}
                )
            for check in fixture.get("z_checks") or ():
                z_value = float(check["z"])
                if abs(z_value) > 4.0:
                    f3_flags.append(
                        {
                            "match_id": mid,
                            "map_name": check.get("map_name"),
                            "feature": check.get("feature"),
                            "z": z_value,
                        }
                    )
        n_flags = len(f1_flags) + len(f2_flags) + len(f3_flags)
        result[str(cell)] = {
            "F1": f1_flags,
            "F2": f2_flags,
            "F3": f3_flags,
            "F1_na": f1_na,
            "has_flag": bool(n_flags > 0),
            "n_flags": int(n_flags),
        }
    return result


def resolve_report_path(
    report_path: str | Path | None, output_dir: str | Path
) -> Path:
    """Resolve and validate the R4 report output path.

    Args:
        report_path: Explicit path or ``None`` for
            ``<output_dir>/world_multi/calibration_procedure_study_"
            "m56b.json``.
        output_dir: Parent data directory.

    Returns:
        The validated report path as a :class:`pathlib.Path`.

    Raises:
        ValueError: If the filename ends in ``_model.json`` or the
            resolved path lies under a protected data directory
            (``world``, ``v1`` or ``shadow_era_d00``).
    """
    if report_path is None:
        path = (
            Path(output_dir)
            / "world_multi"
            / "calibration_procedure_study_m56b.json"
        )
    else:
        path = Path(report_path)
    if path.name.endswith("_model.json"):
        raise ValueError(
            f"report path {str(path)!r} must not end in '_model.json'"
        )
    resolved = path.resolve()
    for name in PROTECTED_REPORT_SUBDIRS:
        protected = (Path(output_dir) / name).resolve()
        if (
            resolved == protected
            or protected in resolved.parents
        ):
            raise ValueError(
                f"report path {str(path)!r} must not lie under "
                f"{str(protected)!r}"
            )
    return path


def _fresh_lambda_expected(
    output_dir: Path,
    form_name: str,
    inputs_sha256: Mapping[str, str],
    git_head: str,
) -> dict:
    """Build the fresh-lambda training marker metadata.

    Args:
        output_dir: Parent data directory.
        form_name: Model-form key trained for this lambda.
        inputs_sha256: Input file hash mapping.
        git_head: Git HEAD string.

    Returns:
        A JSON-serializable dict describing the trained fresh lambda.

    Raises:
        Nothing.
    """
    return {
        "schema": SCHEMA_VERSION,
        "git_head": str(git_head),
        "form_name": str(form_name),
        "output_dir": str(output_dir),
        "inputs_sha256": {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        },
    }


def _ensure_fresh_lambda(
    cell_name: str,
    *,
    checkpoint_dir: Path,
    output_dir: Path,
    inputs_sha256: Mapping[str, str],
    git_head: str,
) -> Path:
    """Train (once) a fresh live-path lambda artifact directory.

    Trains the lambda's model form with ``train_model_form.main`` into
    ``<checkpoint_dir>/t26_live__W__<cell_name>/`` using the exact live
    world path, recording a marker so a resumed run skips retraining.

    Args:
        cell_name: The ``oof_all`` cell name for this lambda.
        checkpoint_dir: The R4 ``.d`` checkpoint directory.
        output_dir: Parent data directory (holds ``world``/``tier2``).
        inputs_sha256: Input file hashes recorded in the marker.
        git_head: Git HEAD recorded in the marker.

    Returns:
        The fresh lambda artifact directory.

    Raises:
        RuntimeError: If ``train_model_form.main`` returns non-zero.
        FileNotFoundError / OSError: Propagated from training.
    """
    cell = _cell_map(cell_name)
    form_name = LAMBDA_FORM_NAMES[cell["l2_lambda"]]
    out_dir = Path(checkpoint_dir) / f"t26_live__W__{cell_name}"
    marker_path = (
        Path(checkpoint_dir) / f"_fresh_lambda_{cell_name}.json"
    )
    expected = _fresh_lambda_expected(
        output_dir, form_name, inputs_sha256, git_head
    )
    files = (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
    )
    if (
        marker_path.exists()
        and _load_json(marker_path) == expected
        and all((out_dir / name).exists() for name in files)
    ):
        logger.info(
            "skip fresh lambda %s (marker match)", cell_name
        )
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = train_model_form.main(
        [
            "--version",
            "world",
            "--output-dir",
            str(output_dir),
            "--model-form",
            form_name,
            "--artifact-dir",
            str(out_dir),
        ]
    )
    if rc != 0:
        raise RuntimeError(
            f"train_model_form failed for {form_name} rc={rc}"
        )
    _write_json_atomic(marker_path, expected)
    return out_dir


def _json_dict_diff(left: Mapping, right: Mapping) -> list[str]:
    """Return the top-level keys whose values differ.

    Args:
        left: First loaded JSON object.
        right: Second loaded JSON object.

    Returns:
        A sorted list of differing top-level keys (including keys
        present on only one side).

    Raises:
        Nothing.
    """
    keys = sorted(set(left) | set(right))
    return [
        key for key in keys if left.get(key) != right.get(key)
    ]


def _check_g_w(
    fresh_dirs: Mapping[float, Path],
    output_dir: Path,
    base_live_checkpoint: Mapping[str, object],
) -> dict:
    """Run the G-W live-path reproduction gate.

    Args:
        fresh_dirs: Lambda -> fresh artifact directory.
        output_dir: Parent data directory (holds ``world`` and the
            R2 ``.d/`` directory).
        base_live_checkpoint: The scored BASE live checkpoint
            (``l1p0_oofall``), used for the served-LL check.

    Returns:
        A dict with ``passed`` and the per-comparison details.

    Raises:
        FileNotFoundError: If a required artifact directory/file is
            missing.
    """
    world_dir = Path(output_dir) / "world"
    r2_dir = (
        Path(output_dir)
        / "world_multi"
        / "model_scale_study_m56.json.d"
    )
    details: dict[str, object] = {}
    passed = True
    filenames = (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
    )
    base_dir = Path(fresh_dirs[1.0])
    base_cmp = {}
    for name in filenames:
        left = _load_json(base_dir / name)
        right = _load_json(world_dir / name)
        diff = _json_dict_diff(left, right)
        base_cmp[name] = {
            "equal": not diff,
            "differing_keys": diff,
        }
        if diff:
            passed = False
    details["base_vs_world"] = base_cmp
    base_t = float(
        _load_json(
            base_dir / "temperature_scaling_model.json"
        )["temperature"]
    )
    base_t_ok = base_t == 0.6637520512605343
    details["base_t"] = {
        "temperature": base_t,
        "expected": 0.6637520512605343,
        "passed": bool(base_t_ok),
    }
    if not base_t_ok:
        passed = False
    for lam, dirname in (
        (0.3, "t26_live__W__m48c_lam03"),
        (0.1, "t26_live__W__m56_l2_0p1"),
    ):
        fresh_cmp = {}
        fresh_path = Path(fresh_dirs[lam])
        r2_path = r2_dir / dirname
        for name in filenames:
            left = _load_json(fresh_path / name)
            right = _load_json(r2_path / name)
            diff = _json_dict_diff(left, right)
            fresh_cmp[name] = {
                "equal": not diff,
                "differing_keys": diff,
            }
            if diff:
                passed = False
        details[f"lambda_{lam}_vs_r2"] = fresh_cmp
    ll_values = np.asarray(
        base_live_checkpoint["losses"]["map_log_loss"],
        dtype=float,
    )
    served_ll = float(ll_values.mean())
    expected_ll = 0.9247838291380269
    n_rows = int(ll_values.shape[0])
    served_ok = (
        n_rows == 197
        and abs(served_ll - expected_ll) <= 1e-12
    )
    details["base_served_ll"] = {
        "n_rows": n_rows,
        "served_ll": served_ll,
        "expected": expected_ll,
        "abs_diff": abs(served_ll - expected_ll),
        "passed": bool(served_ok),
    }
    if not served_ok:
        passed = False
    return {"passed": bool(passed), "details": details}


def _load_live_temperature_cache(
    checkpoint_dir: Path,
    inputs_sha256: Mapping[str, str],
    git_head: str,
    priors_key_count: int,
) -> dict | None:
    """Load a matching live-temperature cache if present.

    Args:
        checkpoint_dir: The R4 ``.d`` directory.
        inputs_sha256: Current input hash mapping.
        git_head: Current git HEAD string.
        priors_key_count: Current in-corpus priors key count.

    Returns:
        The cached ``cells`` mapping when the cache metadata matches
        and covers all 12 cells, else ``None``.

    Raises:
        Nothing (malformed caches are treated as absent).
    """
    path = Path(checkpoint_dir) / "live_temperatures.json"
    if not path.exists():
        return None
    try:
        doc = _load_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    expected_meta = {
        "schema": SCHEMA_VERSION,
        "git_head": str(git_head),
        "inputs_sha256": {
            str(key): str(value)
            for key, value in sorted(inputs_sha256.items())
        },
        "priors_key_count": int(priors_key_count),
    }
    for key, value in expected_meta.items():
        if doc.get(key) != value:
            return None
    cells = doc.get("cells")
    if not isinstance(cells, Mapping):
        return None
    if not all(cell[0] in cells for cell in CELLS):
        return None
    return dict(cells)


def _ensure_live_temperatures(
    checkpoint_dir: Path,
    *,
    score_tables: Sequence[pd.DataFrame],
    priors: Mapping[str, float] | None,
    fresh_dirs: Mapping[float, Path],
    inputs_sha256: Mapping[str, str],
    git_head: str,
) -> tuple[dict, dict]:
    """Ensure every live-path cell's T is computed and checked (G-T).

    Reads a matching ``live_temperatures.json`` cache from
    ``checkpoint_dir`` when present; otherwise computes each cell's T
    and detail through :func:`live_path_temperature` and writes the
    cache. Then compares every T with the D2 prototype values (T_all
    bit-exact, others within 1e-12).

    Args:
        checkpoint_dir: The R4 ``.d`` directory.
        score_tables: The live-world ``(matches, maps, labels, splits,
            pms)`` tables.
        priors: In-corpus priors mapping, or ``None``.
        fresh_dirs: Lambda -> fresh artifact directory.
        inputs_sha256: Input file hashes recorded in the cache.
        git_head: Git HEAD recorded in the cache.

    Returns:
        A ``(cells, gate_t)`` tuple: ``cells`` maps cell name ->
        ``{"T": float, "detail": dict}``; ``gate_t`` has ``passed``
        and the per-cell prototype comparison details.

    Raises:
        ValueError: If a prototype comparison fails (G-T mismatch).
        KeyError: If an expected cell is missing from the cache.
    """
    priors_count = 0 if priors is None else len(priors)
    cells = _load_live_temperature_cache(
        checkpoint_dir, inputs_sha256, git_head, priors_count
    )
    if cells is None:
        cells = {}
        for cell_name, lam, proc, _block in CELLS:
            form_name = LAMBDA_FORM_NAMES[lam]
            temperature, detail = live_path_temperature(
                form_name,
                proc,
                score_tables,
                priors,
                artifact_dir=fresh_dirs[lam],
            )
            cells[cell_name] = {
                "T": float(temperature),
                "detail": detail,
            }
        _write_json_atomic(
            Path(checkpoint_dir) / "live_temperatures.json",
            {
                "schema": SCHEMA_VERSION,
                "git_head": str(git_head),
                "inputs_sha256": {
                    str(key): str(value)
                    for key, value in sorted(
                        inputs_sha256.items()
                    )
                },
                "priors_key_count": int(priors_count),
                "cells": cells,
            },
        )
    details: dict[str, dict] = {}
    passed = True
    for cell_name, lam, proc, _block in CELLS:
        actual = float(cells[cell_name]["T"])
        expected = float(PROTOTYPE_LIVE_T[lam][proc])
        diff = abs(actual - expected)
        if proc == "oof_all":
            ok = actual == expected
        else:
            ok = diff <= 1e-12
        details[cell_name] = {
            "lambda": float(lam),
            "procedure": proc,
            "T": actual,
            "expected": expected,
            "abs_diff": diff,
            "bit_exact_required": proc == "oof_all",
            "passed": bool(ok),
        }
        if not ok:
            passed = False
    gate_t = {"passed": bool(passed), "cells": details}
    return cells, gate_t


def _probs_by_key(
    checkpoint: Mapping[str, object], arm: str
) -> tuple[list[tuple], np.ndarray]:
    """Return a checkpoint's probability rows keyed by V row keys.

    Args:
        checkpoint: A generic tune-style checkpoint.
        arm: ``"ordinal"`` or ``"temperature"``.

    Returns:
        A ``(keys, probs)`` tuple with keys in stored order and the
        aligned ``(n, 4)`` float probability matrix.

    Raises:
        KeyError / ValueError: Propagated from missing or malformed
            fields.
    """
    keys = list(
        zip(
            checkpoint["match_ids"],
            [
                int(value)
                for value in checkpoint["map_indices"]
            ],
        )
    )
    probs = np.asarray(checkpoint["probs"][arm], dtype=float)
    if probs.shape[0] != len(keys) or probs.shape[1] != 4:
        raise ValueError(
            f"probs[{arm}] shape {probs.shape} does not align with "
            f"{len(keys)} keys"
        )
    return keys, probs


def _align_probs(
    keys_ref: Sequence[tuple],
    keys_other: Sequence[tuple],
    probs_other: np.ndarray,
) -> np.ndarray:
    """Reorder one keyed probability matrix to a reference key list.

    Args:
        keys_ref: Reference key order.
        keys_other: Keys of ``probs_other``.
        probs_other: The probability rows to reorder.

    Returns:
        Probability rows aligned to ``keys_ref``.

    Raises:
        ValueError: If key sets differ or keys repeat.
    """
    if len(set(keys_other)) != len(keys_other):
        raise ValueError("duplicate keys in checkpoint")
    mapping = {
        key: probs_other[pos]
        for pos, key in enumerate(keys_other)
    }
    if set(mapping) != set(keys_ref):
        raise ValueError(
            "checkpoint key set differs from the reference"
        )
    return np.asarray(
        [mapping[key] for key in keys_ref], dtype=float
    )


def _check_g_r2(
    checkpoint_dir: Path,
    output_dir: Path,
    targets: Sequence[str] = GENERIC_TARGETS,
    cells: Sequence[str] | None = None,
) -> dict:
    """Run the G-R2 W-arm reproduction gate against R2.

    Args:
        checkpoint_dir: The R4 ``.d`` directory.
        output_dir: Parent data directory (holds R2's ``.d``).
        targets: Generic target names to compare.
        cells: Optional cell-name subset; ``None`` compares all 12.

    Returns:
        A dict with ``passed`` and per-target/cell comparison detail.

    Raises:
        FileNotFoundError: If a required R4 or R2 checkpoint is
            missing.
    """
    r2_dir = (
        Path(output_dir)
        / "world_multi"
        / "model_scale_study_m56.json.d"
    )
    cell_list = (
        [cell[0] for cell in CELLS]
        if cells is None
        else list(cells)
    )
    details: dict[str, dict] = {}
    passed = True
    for target in targets:
        target_details: dict[str, dict] = {}
        for cell_name in cell_list:
            _name, lam, proc, _block = _cell_def(cell_name)
            r4_path = (
                Path(checkpoint_dir)
                / f"{target}__W__{cell_name}.json"
            )
            r2_path = (
                r2_dir
                / f"{target}__W__{LAMBDA_LABELS[lam]}.json"
            )
            if proc not in ("oof_all", "off"):
                continue
            r4_ckpt = _load_json(r4_path)
            r2_ckpt = _load_json(r2_path)
            if proc == "off":
                keys_ref, r2_probs = _probs_by_key(
                    r2_ckpt, "ordinal"
                )
                keys_r4, r4_probs = _probs_by_key(
                    r4_ckpt, "temperature"
                )
                r4_aligned = _align_probs(
                    keys_ref, keys_r4, r4_probs
                )
                max_diff = float(
                    np.max(np.abs(r4_aligned - r2_probs))
                )
                ok = max_diff <= 1e-12
                entry = {
                    "kind": "off_vs_r2_ordinal",
                    "max_abs_diff": max_diff,
                    "tolerance": 1e-12,
                    "passed": bool(ok),
                }
            else:
                keys_ref, r2_probs = _probs_by_key(
                    r2_ckpt, "temperature"
                )
                keys_r4, r4_probs = _probs_by_key(
                    r4_ckpt, "temperature"
                )
                r4_aligned = _align_probs(
                    keys_ref, keys_r4, r4_probs
                )
                exact = bool(
                    np.array_equal(r4_aligned, r2_probs)
                )
                max_diff = float(
                    np.max(np.abs(r4_aligned - r2_probs))
                )
                ok = exact
                entry = {
                    "kind": "oof_all_vs_r2_temperature",
                    "bit_exact": exact,
                    "max_abs_diff": max_diff,
                    "passed": bool(ok),
                }
            target_details[cell_name] = entry
            if not ok:
                passed = False
        details[target] = target_details
    return {"passed": bool(passed), "details": details}


def _run_generic_target_arms(
    target: Mapping[str, object],
    *,
    checkpoint_dir: Path,
    inputs_sha256: Mapping[str, str],
    git_head: str,
    cells: Sequence[str] | None = None,
) -> None:
    """Run the W generic corpus arms for one target.

    Args:
        target: One target dict from ``build_targets``.
        checkpoint_dir: The R4 ``.d`` directory.
        inputs_sha256: Input file hashes.
        git_head: Git HEAD string.
        cells: Optional cell subset; ``None`` runs all 12.

    Returns:
        Nothing.

    Raises:
        ValueError / KeyError: Propagated from corpus preparation or
            arm scoring.
    """
    target_name = str(target["name"])
    prepared = evaluate_model_scale.prepare_corpus(
        target["arms"]["W"]["tables"]
    )
    cell_list = (
        [cell[0] for cell in CELLS]
        if cells is None
        else list(cells)
    )
    for cell_name in cell_list:
        _name, lam, proc, _block = _cell_def(cell_name)
        evaluate_model_scale.run_generic_arm(
            target,
            "W",
            float(lam),
            prepared=prepared,
            checkpoint_dir=Path(checkpoint_dir),
            git_head=git_head,
            inputs_sha256=inputs_sha256,
            temperature_procedure=(
                None if proc == "oof_all" else proc
            ),
            config_name=f"{target_name}__W__{cell_name}",
        )


def _run_live_cell_arms(
    target: Mapping[str, object],
    *,
    checkpoint_dir: Path,
    output_dir: Path,
    fresh_dirs: Mapping[float, Path],
    live_cells: Mapping[str, Mapping[str, object]],
    score_tables: Sequence[pd.DataFrame],
    priors: Mapping[str, float] | None,
    inputs_sha256: Mapping[str, str],
    git_head: str,
    cells: Sequence[str] | None = None,
) -> None:
    """Run the live-path t26_live W arms for the requested cells.

    Args:
        target: The ``t26_live`` target dict.
        checkpoint_dir: The R4 ``.d`` directory.
        output_dir: Parent data directory.
        fresh_dirs: Lambda -> fresh artifact directory.
        live_cells: Mapping cell name -> ``{"T", "detail"}``.
        score_tables: The live-world scoring tables.
        priors: In-corpus priors mapping, or ``None``.
        inputs_sha256: Input file hashes.
        git_head: Git HEAD string.
        cells: Optional cell subset; ``None`` runs all 12.

    Returns:
        Nothing.

    Raises:
        ValueError / KeyError: Propagated from ``run_live_cell``.
    """
    cell_list = (
        [cell[0] for cell in CELLS]
        if cells is None
        else list(cells)
    )
    for cell_name in cell_list:
        cell = _cell_map(cell_name)
        lam = float(cell["l2_lambda"])
        source = fresh_dirs[lam]
        out_dir = (
            Path(checkpoint_dir) / f"t26_live__W__{cell_name}"
        )
        run_live_cell(
            cell,
            out_dir,
            target=target,
            temperature=float(live_cells[cell_name]["T"]),
            source_dir=source,
            output_dir=output_dir,
            score_tables=score_tables,
            initial_ratings=priors,
            git_head=git_head,
            inputs_sha256=inputs_sha256,
        )


def run_arms(
    output_dir: Path,
    report_path: Path,
    *,
    gate_only: bool = False,
) -> int:
    """Run the R4 arms (or only the pre-launch gates).

    ``gate_only`` runs only G-W, G-T and the ``t25_late`` BASE piece of
    G-R2 (plus the fresh live-path training and BASE live scoring those
    gates need). The full run scores every cell on the three generic W
    targets and the live-path ``t26_live`` target, then verifies G-W,
    G-T and G-R2.

    Args:
        output_dir: Parent data directory.
        report_path: The resolved R4 report path; its ``.d/`` holds all
            checkpoints and live-cell directories.
        gate_only: When true run only the gate subset.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: On any G-W, G-T or G-R2 mismatch.
        FileNotFoundError / KeyError: Propagated from loading or
            scoring.
    """
    output_path = Path(output_dir)
    checkpoint_dir = Path(str(report_path) + ".d")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    wm_tables = load_tables(output_path, "world_multi")
    world_tables = load_tables(output_path, "world")
    world_splits = evaluate_driver.load_splits_table(
        output_path, "world"
    )
    targets = evaluate_model_scale.build_targets(
        wm_tables, world_tables, world_splits=world_splits
    )
    by_name = {target["name"]: target for target in targets}
    inputs_sha = evaluate_model_scale._study_inputs_sha256(
        output_path
    )
    git_head = tune._git_head()
    score_tables = evaluate_model_scale._world_score_tables(
        output_path
    )
    priors = cold_start_priors.in_corpus_initial_ratings_soft(
        score_tables[0],
        score_tables[1],
        score_tables[4],
        output_path / "tier2",
        context="evaluate_calibration_procedure",
    )
    fresh_dirs = {
        lam: _ensure_fresh_lambda(
            OOFALL_CELL_BY_LAMBDA[lam],
            checkpoint_dir=checkpoint_dir,
            output_dir=output_path,
            inputs_sha256=inputs_sha,
            git_head=git_head,
        )
        for lam in (1.0, 0.3, 0.1)
    }
    live_cells, gate_t = _ensure_live_temperatures(
        checkpoint_dir,
        score_tables=score_tables,
        priors=priors,
        fresh_dirs=fresh_dirs,
        inputs_sha256=inputs_sha,
        git_head=git_head,
    )
    gates: dict[str, object] = {
        "gate_only": bool(gate_only),
        "git_head": str(git_head),
        "inputs_sha256": inputs_sha,
        "g_t": gate_t,
    }
    if gate_only:
        _run_live_cell_arms(
            by_name["t26_live"],
            checkpoint_dir=checkpoint_dir,
            output_dir=output_path,
            fresh_dirs=fresh_dirs,
            live_cells=live_cells,
            score_tables=score_tables,
            priors=priors,
            inputs_sha256=inputs_sha,
            git_head=git_head,
            cells=(BASE_CELL,),
        )
        base_live = _load_json(
            checkpoint_dir / f"t26_live__W__{BASE_CELL}.json"
        )
        gate_w = _check_g_w(fresh_dirs, output_path, base_live)
        gates["g_w"] = gate_w
        _run_generic_target_arms(
            by_name["t25_late"],
            checkpoint_dir=checkpoint_dir,
            inputs_sha256=inputs_sha,
            git_head=git_head,
            cells=(BASE_CELL,),
        )
        gate_r2 = _check_g_r2(
            checkpoint_dir,
            output_path,
            targets=("t25_late",),
            cells=(BASE_CELL,),
        )
        gates["g_r2"] = gate_r2
        _write_json_atomic(
            checkpoint_dir / "gates.json", gates
        )
        if not gate_w["passed"]:
            raise ValueError("S2: G-W failed")
        if not gate_t["passed"]:
            raise ValueError("S2: G-T failed")
        if not gate_r2["passed"]:
            raise ValueError("G-R2 t25_late BASE failed")
        return 0
    for target_name in GENERIC_TARGETS:
        logger.info("run generic W arms for %s", target_name)
        _run_generic_target_arms(
            by_name[target_name],
            checkpoint_dir=checkpoint_dir,
            inputs_sha256=inputs_sha,
            git_head=git_head,
        )
    logger.info("run live-path W arms for t26_live")
    _run_live_cell_arms(
        by_name["t26_live"],
        checkpoint_dir=checkpoint_dir,
        output_dir=output_path,
        fresh_dirs=fresh_dirs,
        live_cells=live_cells,
        score_tables=score_tables,
        priors=priors,
        inputs_sha256=inputs_sha,
        git_head=git_head,
    )
    base_live = _load_json(
        checkpoint_dir / f"t26_live__W__{BASE_CELL}.json"
    )
    gate_w = _check_g_w(fresh_dirs, output_path, base_live)
    gate_r2 = _check_g_r2(
        checkpoint_dir, output_path
    )
    gates["g_w"] = gate_w
    gates["g_r2"] = gate_r2
    _write_json_atomic(checkpoint_dir / "gates.json", gates)
    if not gate_w["passed"]:
        raise ValueError("S2: G-W failed")
    if not gate_t["passed"]:
        raise ValueError("S2: G-T failed")
    if not gate_r2["passed"]:
        raise ValueError("G-R2 failed")
    return 0


def _paired_delta(losses_a, losses_b, draw) -> dict:
    """Compute one paired cluster-bootstrap delta with its SE.

    Args:
        losses_a: Candidate per-row losses.
        losses_b: BASE per-row losses.
        draw: The ``(inverse, counts, idx)`` draw tuple.

    Returns:
        The ``paired_bootstrap_delta`` dict plus ``se``.

    Raises:
        ValueError: Propagated from ``paired_bootstrap_delta``.
    """
    inverse, counts, idx = draw
    result = region_splits.paired_bootstrap_delta(
        losses_a, losses_b, inverse, counts, idx
    )
    result["se"] = tune._standard_error(result)
    return result


def _subsets_cv(
    match_ids: Sequence[str],
    dates: Sequence[str],
    map_indices: Sequence[int],
    cell_losses: np.ndarray,
    base_losses: np.ndarray,
) -> dict:
    """Compute the four descriptive CV subset LL comparisons.

    Args:
        match_ids: V row match ids.
        dates: V row ISO date strings.
        map_indices: V row map indices.
        cell_losses: Candidate per-row 4-way LL.
        base_losses: BASE per-row 4-way LL.

    Returns:
        A dict subset name -> ``{"n_rows", "mean_ll",
        "delta_vs_base"}`` for ``early_season``, ``rest_season``,
        ``season_2024`` and ``season_2025``.

    Raises:
        ValueError: If a subset's bootstrap draws fail.
    """
    parsed = asof.parse_date_column(pd.Series(list(dates)))
    years_arr = parsed.dt.year.to_numpy(dtype=int)
    years = sorted({int(year) for year in years_arr.tolist()})
    early = np.zeros(len(dates), dtype=bool)
    for year in years:
        cutoff = asof.parse_query_date(
            tune._season_cutoff(year)
        )
        year_mask = years_arr == year
        early |= year_mask & (
            parsed < cutoff
        ).to_numpy(dtype=bool)
    masks = {
        "early_season": early,
        "rest_season": ~early,
        "season_2024": years_arr == 2024,
        "season_2025": years_arr == 2025,
    }
    offsets = tune._subset_offsets(years)
    ids_arr = np.asarray(match_ids)
    out: dict[str, dict] = {}
    for subset in (
        "early_season",
        "rest_season",
        "season_2024",
        "season_2025",
    ):
        mask = masks[subset]
        n_rows = int(mask.sum())
        if n_rows == 0:
            out[subset] = {
                "n_rows": 0,
                "mean_ll": None,
                "delta_vs_base": None,
            }
            continue
        draw = region_splits.make_cluster_draws(
            ids_arr[mask],
            BOOTSTRAP_DRAWS,
            BOOTSTRAP_SEED + int(offsets[subset]),
        )
        delta = _paired_delta(
            cell_losses[mask], base_losses[mask], draw
        )
        out[subset] = {
            "n_rows": n_rows,
            "mean_ll": float(cell_losses[mask].mean()),
            "delta_vs_base": delta,
        }
    return out


def _per_window_t(window_detail: Sequence[Mapping]) -> dict:
    """Summarise one selectable cell's per-window temperature table.

    Args:
        window_detail: The R3 checkpoint's ``window_detail`` entries.

    Returns:
        A dict with ``n_windows``, ``min``, ``max``, ``median``,
        ``n_low_bound``, ``n_high_bound`` and
        ``median_ratio_vs_oof_all``.

    Raises:
        KeyError / ValueError: If an entry lacks its temperature or
            ``temperature_detail.temperature_oof_all``.
    """
    temps = []
    ratios = []
    for entry in window_detail:
        temp = float(entry["temperature"])
        detail = entry["temperature_detail"]
        t_all = float(detail["temperature_oof_all"])
        temps.append(temp)
        if t_all > 0.0:
            ratios.append(temp / t_all)
    if not temps:
        return {
            "n_windows": 0,
            "min": None,
            "max": None,
            "median": None,
            "n_low_bound": 0,
            "n_high_bound": 0,
            "median_ratio_vs_oof_all": None,
        }
    arr = np.asarray(temps, dtype=float)
    return {
        "n_windows": len(temps),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "n_low_bound": int(
            np.sum(arr <= T_GRID_LOW + 1e-12)
        ),
        "n_high_bound": int(
            np.sum(arr >= T_GRID_HIGH - 1e-12)
        ),
        "median_ratio_vs_oof_all": (
            float(np.median(np.asarray(ratios, dtype=float)))
            if ratios
            else None
        ),
    }


def _cv_section(loaded: Mapping[str, object]) -> dict:
    """Compute the CV served-arm metrics for all 12 cells.

    Args:
        loaded: The dict returned by :func:`load_cv_cells`.

    Returns:
        A dict with ``n_rows``, ``n_matches``, ``base`` and ``cells``
        (each cell carrying LL, delta, slope, ECE point, sharpness,
        delta sharpness, descriptive subsets and selectable
        per-window T).

    Raises:
        KeyError / ValueError: If a cell or bootstrap input is
            malformed.
    """
    match_ids = list(loaded["match_ids"])
    y = np.asarray(loaded["outcome_ordinal"], dtype=int)
    ids_arr = np.asarray(match_ids)
    draw = region_splits.make_cluster_draws(
        ids_arr,
        BOOTSTRAP_DRAWS,
        BOOTSTRAP_SEED + CV_SEED_OFFSET,
    )
    cells_in = loaded["cells"]
    base_probs = np.asarray(
        cells_in[BASE_CELL]["probs"], dtype=float
    )
    base_p_a = base_probs[:, 0] + base_probs[:, 1]
    base_losses = region_splits.map_row_losses(
        base_probs, y
    )["map_log_loss"]
    out_cells: dict[str, dict] = {}
    for cell_name, _lam, _proc, _block in CELLS:
        info = cells_in[cell_name]
        probs = np.asarray(info["probs"], dtype=float)
        losses = region_splits.map_row_losses(probs, y)
        ll_arr = losses["map_log_loss"]
        delta = _paired_delta(ll_arr, base_losses, draw)
        p_a = probs[:, 0] + probs[:, 1]
        boot = evaluate_model_scale.bootstrap_binary_diagnostics(
            p_a,
            y < 2,
            ids_arr,
            draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED + CV_SEED_OFFSET,
            reference_p_a=base_p_a,
        )
        record = {
            "cell": cell_name,
            "l2_lambda": float(info["l2_lambda"]),
            "temperature_procedure": str(
                info["temperature_procedure"]
            ),
            "block": str(info["block"]),
            "eligible": info["block"] != "observed",
            "mean_ll": float(ll_arr.mean()),
            "ll4": float(ll_arr.mean()),
            "binll": float(
                losses["map_binary_log_loss"].mean()
            ),
            "rps": float(losses["map_rps"].mean()),
            "delta_vs_base": delta,
            "slope": boot["slope"],
            "ece_point": float(boot["ece"]["point"]),
            "sharpness": boot["sharpness"],
            "delta_sharpness": boot["delta_sharpness"],
            "delta_slope": boot["delta_slope"],
            "subsets": _subsets_cv(
                match_ids,
                loaded["dates"],
                loaded["map_indices"],
                ll_arr,
                base_losses,
            ),
        }
        if info["block"] == "selectable":
            record["per_window_T"] = _per_window_t(
                info["window_detail"]
            )
        out_cells[cell_name] = record
    return {
        "n_rows": len(y),
        "n_matches": int(np.unique(ids_arr).shape[0]),
        "base": out_cells[BASE_CELL],
        "cells": out_cells,
    }


def _load_target_cell(
    checkpoint_dir: Path, target_name: str, cell_name: str
) -> dict:
    """Load one R4 target/cell checkpoint in a uniform shape.

    Args:
        checkpoint_dir: The R4 ``.d`` directory.
        target_name: Target name.
        cell_name: Cell name.

    Returns:
        A dict with ``keys``, ``y``, ``probs``, ``T``,
        ``temperature_detail``, ``l2_lambda``,
        ``temperature_procedure`` and ``raw``.

    Raises:
        FileNotFoundError: If the checkpoint file is missing.
        ValueError: If the stored profile is malformed.
    """
    path = (
        Path(checkpoint_dir)
        / f"{target_name}__W__{cell_name}.json"
    )
    ckpt = _load_json(path)
    _name, lam, proc, _block = _cell_def(cell_name)
    if "keys" in ckpt:
        keys = [
            (item[0], int(item[1]))
            for item in ckpt["keys"]
        ]
        y = np.asarray(ckpt["y"], dtype=int)
        probs = np.asarray(ckpt["probs"], dtype=float)
        t_value = float(ckpt["T"])
        detail = ckpt.get("temperature_detail")
    else:
        keys = list(
            zip(
                ckpt["match_ids"],
                [
                    int(value)
                    for value in ckpt["map_indices"]
                ],
            )
        )
        y = np.asarray(ckpt["outcome_ordinal"], dtype=int)
        probs = served_probs(ckpt, proc)
        windows = list(ckpt.get("window_detail") or [])
        if not windows:
            raise ValueError(
                f"{target_name}/{cell_name}: no window_detail"
            )
        t_value = float(windows[0]["temperature"])
        detail = windows[0].get("temperature_detail")
    if probs.ndim != 2 or probs.shape[1] != 4:
        raise ValueError(
            f"{target_name}/{cell_name}: probs must be (n, 4)"
        )
    return {
        "keys": keys,
        "y": y,
        "probs": probs,
        "T": t_value,
        "temperature_detail": detail,
        "l2_lambda": float(lam),
        "temperature_procedure": proc,
        "raw": ckpt,
    }


def _world_targets_section(checkpoint_dir: Path) -> dict:
    """Compute the world-target metrics for all cells and targets.

    Args:
        checkpoint_dir: The R4 ``.d`` directory.

    Returns:
        A mapping target -> ``{"meta", "base_cell", "cells"}``.

    Raises:
        FileNotFoundError: If a checkpoint is missing.
        ValueError: If row counts, keys or outcomes disagree, or a
            target/cell is missing.
    """
    out: dict[str, dict] = {}
    for target in TARGET_NAMES:
        loaded = {
            cell[0]: _load_target_cell(
                checkpoint_dir, target, cell[0]
            )
            for cell in CELLS
        }
        base = loaded[BASE_CELL]
        keys_ref = base["keys"]
        y_ref = base["y"]
        expected_rows, expected_matches = (
            TARGET_EXPECTED_COUNTS[target]
        )
        n_matches = len({key[0] for key in base["keys"]})
        if len(keys_ref) != expected_rows or (
            n_matches != expected_matches
        ):
            raise ValueError(
                f"{target}: base checkpoint has "
                f"{len(keys_ref)} rows / {n_matches} matches, "
                f"expected {expected_rows} / {expected_matches}"
            )
        aligned: dict[str, np.ndarray] = {}
        for cell_name, info in loaded.items():
            if info["keys"] != keys_ref:
                raise ValueError(
                    f"{target}/{cell_name}: keys differ from BASE"
                )
            if not np.array_equal(info["y"], y_ref):
                raise ValueError(
                    f"{target}/{cell_name}: outcomes differ from BASE"
                )
            aligned[cell_name] = info["probs"]
        match_ids = [key[0] for key in keys_ref]
        ids_arr = np.asarray(match_ids)
        offset = TARGET_SEED_OFFSETS[target]
        draw = region_splits.make_cluster_draws(
            ids_arr,
            BOOTSTRAP_DRAWS,
            BOOTSTRAP_SEED + offset,
        )
        base_probs = aligned[BASE_CELL]
        base_p_a = base_probs[:, 0] + base_probs[:, 1]
        base_losses = region_splits.map_row_losses(
            base_probs, y_ref
        )
        out_cells: dict[str, dict] = {}
        for cell_name, _lam, _proc, _block in CELLS:
            probs = aligned[cell_name]
            losses = region_splits.map_row_losses(
                probs, y_ref
            )
            delta_vs_base = {}
            for metric_key, metric in (
                ("ll4", "map_log_loss"),
                ("binll", "map_binary_log_loss"),
                ("rps", "map_rps"),
            ):
                delta_vs_base[metric_key] = _paired_delta(
                    losses[metric],
                    base_losses[metric],
                    draw,
                )
            p_a = probs[:, 0] + probs[:, 1]
            boot = (
                evaluate_model_scale.bootstrap_binary_diagnostics(
                    p_a,
                    y_ref < 2,
                    ids_arr,
                    draws=BOOTSTRAP_DRAWS,
                    seed=BOOTSTRAP_SEED + offset,
                    reference_p_a=base_p_a,
                )
            )
            info = loaded[cell_name]
            out_cells[cell_name] = {
                "cell": cell_name,
                "l2_lambda": info["l2_lambda"],
                "temperature_procedure": info[
                    "temperature_procedure"
                ],
                "n_rows": len(y_ref),
                "n_matches": int(n_matches),
                "T": info["T"],
                "temperature_detail": info[
                    "temperature_detail"
                ],
                "ll4": float(
                    losses["map_log_loss"].mean()
                ),
                "binll": float(
                    losses["map_binary_log_loss"].mean()
                ),
                "rps": float(losses["map_rps"].mean()),
                "delta_vs_base": delta_vs_base,
                "slope": boot["slope"],
                "ece_point": float(boot["ece"]["point"]),
                "sharpness": boot["sharpness"],
                "delta_sharpness": boot["delta_sharpness"],
                "delta_slope": boot["delta_slope"],
            }
        fingerprint = base["raw"].get("fingerprint", {})
        out[target] = {
            "meta": {
                "target": target,
                "role": TARGET_ROLES[target],
                "seed_offset": int(offset),
                "n_rows": len(keys_ref),
                "n_matches": int(n_matches),
                "boundary": fingerprint.get("boundary"),
                "end": fingerprint.get("end"),
                "arm": "W",
                "base_cell": BASE_CELL,
            },
            "base_cell": BASE_CELL,
            "cells": out_cells,
        }
    return out


def _t_bound_flags(cv_section: Mapping, world_targets: Mapping) -> list:
    """Collect the T-bound flags across CV windows and world targets.

    Args:
        cv_section: The report CV section.
        world_targets: The report world-target section.

    Returns:
        A list of flag dicts naming any cell/target T at the 0.05 or
        20.0 bound and any selectable CV cell with windows at a bound.

    Raises:
        Nothing.
    """
    flags: list[dict] = []
    for cell_name, cell in cv_section["cells"].items():
        per_window = cell.get("per_window_T")
        if not per_window:
            continue
        if per_window.get("n_low_bound", 0) > 0:
            flags.append(
                {
                    "scope": "cv_selectable_windows",
                    "cell": cell_name,
                    "bound": T_GRID_LOW,
                    "count": int(per_window["n_low_bound"]),
                }
            )
        if per_window.get("n_high_bound", 0) > 0:
            flags.append(
                {
                    "scope": "cv_selectable_windows",
                    "cell": cell_name,
                    "bound": T_GRID_HIGH,
                    "count": int(per_window["n_high_bound"]),
                }
            )
    for target, block in world_targets.items():
        for cell_name, cell in block["cells"].items():
            t_value = float(cell["T"])
            if t_value <= T_GRID_LOW + 1e-12:
                flags.append(
                    {
                        "scope": "world_target",
                        "target": target,
                        "cell": cell_name,
                        "bound": T_GRID_LOW,
                        "T": t_value,
                    }
                )
            elif t_value >= T_GRID_HIGH - 1e-12:
                flags.append(
                    {
                        "scope": "world_target",
                        "target": target,
                        "cell": cell_name,
                        "bound": T_GRID_HIGH,
                        "T": t_value,
                    }
                )
    return flags


def _before_state_hashes(path: Path) -> dict[str, str]:
    """Parse a ``before_state.txt`` file into path -> sha256.

    Args:
        path: Path to the before-state file.

    Returns:
        A mapping of file path string to sha256 hex digest.

    Raises:
        FileNotFoundError: If the file is missing.
    """
    mapping: dict[str, str] = {}
    for line in Path(path).read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if parts[0] == "CACHE":
            continue
        if len(parts) >= 2:
            mapping[parts[0]] = parts[1]
    return mapping


def _check_r3_protocol(
    r3_report: Mapping,
    *,
    before_state_path: Path,
    launch_head_path: Path,
) -> dict:
    """Verify the R3 protocol, row counts, configs and input hashes.

    Args:
        r3_report: The parsed R3 report.
        before_state_path: Path to the task before-state file.
        launch_head_path: Path to the task launch-head file.

    Returns:
        A checks summary dict with ``passed``.

    Raises:
        ValueError: If any protocol, count, config or input check
            fails.
    """
    launch_head = Path(launch_head_path).read_text(
        encoding="utf-8"
    ).strip()
    before = _before_state_hashes(before_state_path)
    protocol = r3_report["protocol"]
    windows = r3_report["windows"]
    validation = r3_report["validation_set"]
    checks = {
        "eval_start_2024_01_01": (
            protocol.get("eval_start") == "2024-01-01"
        ),
        "refit_days_7": windows.get("refit_days") == 7,
        "guard_disabled": (
            protocol.get("runtime_guard_enabled") is False
            and windows.get("runtime_guard", {}).get("enabled")
            is False
            and windows.get("runtime_guard", {}).get("triggered")
            is False
        ),
        "git_head_launch_head": (
            r3_report.get("git_head") == launch_head
        ),
        "windows_56": windows.get("count") == 56,
        "rows_2376": validation.get("n_rows") == 2376,
        "matches_932": validation.get("n_matches") == 932,
        "configs_7": len(r3_report.get("configs", {})) == 7,
        "grid_6": (
            len(protocol.get("temperature_procedure_grid") or [])
            == 6
        ),
        "constants_ok": (
            protocol.get("temperature_procedure_constants")
            == {"latest_folds": 2, "shrunk_prior_sd": 0.5}
        ),
    }
    inputs = r3_report.get("inputs") or {}
    input_mismatches = {}
    for key, value in inputs.items():
        if before.get(str(key)) != str(value):
            input_mismatches[str(key)] = {
                "r3": value,
                "before_state": before.get(str(key)),
            }
    passed = all(bool(v) for v in checks.values()) and (
        not input_mismatches
    ) and bool(inputs)
    result = {
        "checks": checks,
        "input_mismatches": input_mismatches,
        "inputs_count": len(inputs),
        "launch_head": launch_head,
        "passed": bool(passed),
    }
    if not passed:
        raise ValueError(
            "R3 protocol verification failed: "
            f"{result}"
        )
    return result


def _g_pre(
    cv_section: Mapping,
    world_targets: Mapping,
    common_sense,
) -> dict:
    """Run the G-PRE pre-registration check against the D3 table.

    Args:
        cv_section: The report CV section.
        world_targets: The report world-target section.
        common_sense: Mapping cell -> common-sense flags mapping.

    Returns:
        A dict with ``passed`` and per-value comparisons.

    Raises:
        ValueError: If any observed value differs from D3 by more than
            1e-6 or any gate listed as already failing in D3 passes
            (S7). Extra failing gates (e.g. the strict A1s alongside
            A1) are recorded but do not change the D3 basis.
    """
    ref = OBSERVED_REFERENCE
    comparisons: dict[str, dict] = {}
    failed: list[str] = []

    def _check(label: str, recomputed: float, expected: float) -> None:
        """Record one recomputed-vs-reference comparison.

        Args:
            label: Comparison label.
            recomputed: Recomputed float.
            expected: Reference float.

        Returns:
            Nothing.

        Raises:
            Nothing (failures are recorded in the enclosing lists).
        """
        diff = abs(float(recomputed) - float(expected))
        ok = diff <= 1e-6
        comparisons[label] = {
            "recomputed": float(recomputed),
            "expected": float(expected),
            "abs_diff": diff,
            "passed": bool(ok),
        }
        if not ok:
            failed.append(label)

    base = cv_section["base"]
    _check("base.ll", base["mean_ll"], ref["base"]["ll"])
    _check(
        "base.slope_point",
        base["slope"]["point"],
        ref["base"]["slope_point"],
    )
    _check(
        "base.slope_low",
        base["slope"]["ci95_low"],
        ref["base"]["slope_low"],
    )
    _check(
        "base.slope_high",
        base["slope"]["ci95_high"],
        ref["base"]["slope_high"],
    )
    _check(
        "base.sharpness",
        base["sharpness"]["point"],
        ref["base"]["sharpness"],
    )
    for cell_name, expected in ref["cv"].items():
        cell = cv_section["cells"][cell_name]
        delta = cell["delta_vs_base"]
        _check(
            f"{cell_name}.delta",
            delta["point"],
            expected["delta"],
        )
        _check(
            f"{cell_name}.se", delta["se"], expected["se"]
        )
        _check(
            f"{cell_name}.ci_low",
            delta["ci95_low"],
            expected["ci_low"],
        )
        _check(
            f"{cell_name}.ci_high",
            delta["ci95_high"],
            expected["ci_high"],
        )
        slope = cell["slope"]
        _check(
            f"{cell_name}.slope_point",
            slope["point"],
            expected["slope_point"],
        )
        _check(
            f"{cell_name}.slope_low",
            slope["ci95_low"],
            expected["slope_low"],
        )
        _check(
            f"{cell_name}.slope_high",
            slope["ci95_high"],
            expected["slope_high"],
        )
        _check(
            f"{cell_name}.sharpness",
            cell["sharpness"]["point"],
            expected["sharpness"],
        )
    late_cells = world_targets["t25_late"]["cells"]
    _check(
        "t25_late.base_ll",
        late_cells[BASE_CELL]["ll4"],
        ref["t25_late_base_ll"],
    )
    for cell_name, expected_delta in ref[
        "t25_late_delta"
    ].items():
        _check(
            f"t25_late.{cell_name}.delta",
            late_cells[cell_name]["delta_vs_base"]["ll4"][
                "point"
            ],
            expected_delta,
        )
    world_cells = {
        target: block["cells"]
        for target, block in world_targets.items()
    }
    gate_results: dict[str, dict] = {}
    for cell_name, expected_failed in ref[
        "observed_failing_gates"
    ].items():
        gates = _gate_booleans(
            cell_name,
            cv_section["cells"],
            world_cells,
            common_sense,
        )
        evaluable, _has_flag = _common_sense_evaluable(
            common_sense, cell_name
        )
        gate_names = [
            "A1",
            "A1s",
            "A2",
            "A3",
            "A4a",
            "A4b",
        ]
        if evaluable:
            gate_names.append("A5")
        actual_failed = {
            gate for gate in gate_names if not gates[gate]
        }
        expected_set = set(expected_failed)
        if not evaluable:
            expected_set.discard("A5")
        ok = expected_set.issubset(actual_failed)
        gate_results[cell_name] = {
            "gates": gates,
            "failed_gates": sorted(actual_failed),
            "expected_failed_gates": sorted(expected_set),
            "extra_failed_gates": sorted(
                actual_failed - expected_set
            ),
            "passed": bool(ok),
        }
        if not ok:
            failed.append(f"gates.{cell_name}")
    passed = not failed
    result = {
        "passed": bool(passed),
        "comparisons": comparisons,
        "gate_checks": gate_results,
        "failed": failed,
    }
    if not passed:
        raise ValueError(
            f"S7: G-PRE mismatch: {failed}"
        )
    return result


def _g_draws(
    cv_section: Mapping, r1_report: Mapping
) -> dict:
    """Verify G-DRAWS reproduces R1 and D3 bootstrap values.

    Args:
        cv_section: The report CV section.
        r1_report: The parsed R1 report.

    Returns:
        A dict with ``passed`` and the compared differences.

    Raises:
        ValueError: If any value differs by more than 1e-9.
    """
    r1_delta = r1_report["configs"]["l2_0p1"]["primary"][
        "delta_vs_base"
    ]
    our_l0p1 = cv_section["cells"]["l0p1_oofall"][
        "delta_vs_base"
    ]
    checks = {
        "r1_l2_0p1_point": {
            "recomputed": float(our_l0p1["point"]),
            "expected": float(r1_delta["point"]),
            "abs_diff": abs(
                float(our_l0p1["point"])
                - float(r1_delta["point"])
            ),
            "passed": abs(
                float(our_l0p1["point"])
                - float(r1_delta["point"])
            )
            <= 1e-9,
        },
        "r1_l2_0p1_se": {
            "recomputed": float(our_l0p1["se"]),
            "expected": float(r1_delta["se"]),
            "abs_diff": abs(
                float(our_l0p1["se"])
                - float(r1_delta["se"])
            ),
            "passed": abs(
                float(our_l0p1["se"])
                - float(r1_delta["se"])
            )
            <= 1e-9,
        },
    }
    for cell_name, expected in OBSERVED_REFERENCE[
        "cv"
    ].items():
        delta = cv_section["cells"][cell_name][
            "delta_vs_base"
        ]
        for key, ref_key in (
            ("point", "delta"),
            ("se", "se"),
            ("ci95_low", "ci_low"),
            ("ci95_high", "ci_high"),
        ):
            diff = abs(
                float(delta[key]) - float(expected[ref_key])
            )
            checks[f"{cell_name}.{key}"] = {
                "recomputed": float(delta[key]),
                "expected": float(expected[ref_key]),
                "abs_diff": diff,
                "passed": bool(diff <= 1e-9),
            }
    passed = all(
        bool(item["passed"]) for item in checks.values()
    )
    result = {"passed": passed, "checks": checks}
    if not passed:
        raise ValueError("G-DRAWS mismatch")
    return result


def _g_r3(
    decision: Mapping,
    cv_cells: Mapping,
    r3_report: Mapping,
) -> dict:
    """Verify G-R3 reproduces R3's chosen cell, delta and SE.

    Args:
        decision: The D6 decision dict.
        cv_cells: The CV per-cell stats mapping.
        r3_report: The parsed R3 report.

    Returns:
        A dict with ``passed`` and comparison detail.

    Raises:
        ValueError: If the chosen cell, delta or SE disagree.
    """
    family = r3_report["families"]["temperature_procedure"]
    r3_chosen_config = str(family["chosen"]["config"])
    r3_chosen_label = str(family["chosen"]["label"])
    r3_raw_config = str(family["raw_argmin"]["config"])
    if r3_chosen_config == "base":
        expected_cell = BASE_CELL
    elif r3_chosen_label.startswith("tp_"):
        expected_cell = r3_chosen_label[3:]
    else:
        expected_cell = r3_chosen_label
    curve_entry = next(
        entry
        for entry in family["curve"]
        if str(entry["config"]) == r3_chosen_config
    )
    r3_point = float(curve_entry["delta"]["point"])
    r3_se = float(curve_entry["delta"]["se"])
    chosen = str(decision["chosen"])
    if chosen == BASE_CELL:
        our_point = 0.0
        our_se = 0.0
    else:
        our_delta = _delta_block(cv_cells[chosen])
        our_point = float(our_delta["point"])
        our_se = float(our_delta["se"])
    point_diff = abs(our_point - r3_point)
    se_diff = abs(our_se - r3_se)
    raw_cell = None
    if r3_raw_config != "base":
        raw_label = str(family["raw_argmin"]["label"])
        if raw_label.startswith("tp_"):
            raw_cell = raw_label[3:]
        else:
            raw_cell = raw_label
    checks = {
        "chosen_config_matches": chosen == expected_cell,
        "delta_diff": point_diff,
        "se_diff": se_diff,
        "r3_chosen_config": r3_chosen_config,
        "r3_chosen_label": r3_chosen_label,
        "r4_chosen": chosen,
        "expected_cell": expected_cell,
        "r3_raw_config": r3_raw_config,
        "r4_c_raw": decision["c_raw"],
        "raw_argmin_checked": raw_cell is not None,
    }
    passed = (
        checks["chosen_config_matches"]
        and point_diff <= 1e-12
        and se_diff <= 1e-12
    )
    if raw_cell is not None:
        raw_ok = decision["c_raw"] == raw_cell
        checks["raw_argmin_matches"] = bool(raw_ok)
        if not raw_ok:
            passed = False
    result = {"passed": bool(passed), "checks": checks}
    if not passed:
        raise ValueError(f"G-R3 mismatch: {result}")
    return result


def _flag_explanations(
    flags_by_cell: Mapping[str, Mapping], fixtures: Sequence[Mapping]
) -> dict:
    """Build one human-readable explanation per flag.

    Args:
        flags_by_cell: Mapping cell -> ``{"F1","F2","F3"}`` flag lists.
        fixtures: The artifact fixture metadata list.

    Returns:
        Mapping cell -> list of explanation strings.

    Raises:
        Nothing.
    """
    names = {
        str(item["match_id"]): (
            f"{item['team_a']} v {item['team_b']}"
        )
        for item in fixtures
    }
    explanations: dict[str, list] = {}
    for cell, flags in flags_by_cell.items():
        lines = []
        for flag in flags.get("F1", []):
            lines.append(
                "F1: favourite "
                f"{flag['favourite']} in {flag['match_id']} "
                f"({names.get(str(flag['match_id']), '?')}) "
                "with <=1 established player "
                f"({flag['est26_favourite']}) is favoured "
                f">55% ({flag['p_a_series']:.4f}) over a side "
                f"with >=3 ({flag['est26_other']})"
            )
        for flag in flags.get("F2", []):
            lines.append(
                f"F2: cold-v-cold fixture {flag['match_id']} "
                f"({names.get(str(flag['match_id']), '?')}) "
                f"has series P(A)={flag['p_a_series']:.4f} "
                "outside [0.25, 0.75]"
            )
        for flag in flags.get("F3", []):
            lines.append(
                f"F3: fixture {flag['match_id']} map "
                f"{flag['map_name']} feature {flag['feature']} "
                f"has |z|={abs(float(flag['z'])):.3f} > 4"
            )
        explanations[cell] = lines
    return explanations


def _kickoff_section(
    kickoff_path: Path,
) -> tuple[dict, dict, dict]:
    """Load the Kickoff artifact and recompute its common-sense flags.

    Args:
        kickoff_path: Path to the frozen Kickoff artifact JSON.

    Returns:
        A ``(kickoff_section, common_sense, flags_by_cell)`` tuple.

    Raises:
        FileNotFoundError: If the artifact is missing.
        ValueError: If the artifact shape is malformed.
    """
    artifact = _load_json(kickoff_path)
    sha = _sha256_file(kickoff_path)
    status = str(artifact.get("status", "unknown"))
    fixtures_meta = list(artifact.get("fixtures") or [])
    fixtures_for_flags = [
        {
            "match_id": str(item["match_id"]),
            "est26_a": item.get("est26_a"),
            "est26_b": item.get("est26_b"),
            "cold_start_a": bool(item.get("cold_start_a")),
            "cold_start_b": bool(item.get("cold_start_b")),
            "z_checks": list(item.get("z_checks") or []),
        }
        for item in fixtures_meta
    ]
    common_sense: dict[str, dict] = {}
    flags_by_cell: dict[str, dict] = {}
    cell_section: dict[str, dict] = {}
    if status != "ok":
        for cell_name, *_rest in CELLS:
            common_sense[cell_name] = {
                "evaluable": False,
                "flags": {"F1": [], "F2": [], "F3": []},
            }
            flags_by_cell[cell_name] = {
                "F1": [],
                "F2": [],
                "F3": [],
            }
            cell_section[cell_name] = {
                "available": False,
                "error": artifact.get("reason", status),
                "series_p_a": {},
                "flags": {
                    "F1": [],
                    "F2": [],
                    "F3": [],
                },
                "explanations": [],
            }
    else:
        art_cells = artifact.get("cells") or {}
        available_probs: dict[str, dict] = {}
        for cell_name, *_rest in CELLS:
            entry = art_cells.get(cell_name)
            if (
                entry is None
                or not entry.get("available", True)
                or not entry.get("series_p_a")
            ):
                common_sense[cell_name] = {
                    "evaluable": False,
                    "flags": {"F1": [], "F2": [], "F3": []},
                }
                flags_by_cell[cell_name] = {
                    "F1": [],
                    "F2": [],
                    "F3": [],
                }
                cell_section[cell_name] = {
                    "available": False,
                    "error": (
                        None
                        if entry is None
                        else entry.get("error")
                    ),
                    "series_p_a": {},
                    "flags": {
                        "F1": [],
                        "F2": [],
                        "F3": [],
                    },
                    "explanations": [],
                }
                continue
            series = {
                str(mid): float(value)
                for mid, value in entry["series_p_a"].items()
            }
            available_probs[cell_name] = series
            cell_section[cell_name] = {
                "available": True,
                "error": None,
                "series_p_a": {},
                "flags": {"F1": [], "F2": [], "F3": []},
                "explanations": [],
            }
        flags_recomputed = common_sense_flags(
            fixtures_for_flags, available_probs
        )
        for cell_name, series in available_probs.items():
            entry = art_cells[cell_name]
            flags = {
                "F1": flags_recomputed[cell_name]["F1"],
                "F2": flags_recomputed[cell_name]["F2"],
                "F3": flags_recomputed[cell_name]["F3"],
            }
            flags_by_cell[cell_name] = flags
            common_sense[cell_name] = {
                "evaluable": True,
                "flags": flags,
            }
    explanations = _flag_explanations(
        flags_by_cell, fixtures_meta
    )
    for cell_name, flags in flags_by_cell.items():
        if cell_name in cell_section:
            cell_section[cell_name]["flags"] = flags
            cell_section[cell_name]["explanations"] = (
                explanations[cell_name]
            )
            art_entry = (artifact.get("cells") or {}).get(
                cell_name
            )
            if art_entry is not None:
                cell_section[cell_name]["series_p_a"] = (
                    art_entry.get("series_p_a", {})
                )
                for key in (
                    "summary",
                    "export_only",
                    "consistency",
                    "T",
                    "sum_abs_beta",
                    "effective_scale_t",
                    "frozen_model_sha256",
                ):
                    if key in art_entry:
                        cell_section[cell_name][key] = (
                            art_entry[key]
                        )
    section = {
        "path": str(kickoff_path),
        "sha256": sha,
        "status": status,
        "as_of": artifact.get("as_of"),
        "git_head": artifact.get("git_head"),
        "s4_base_gate": artifact.get("base_gate"),
        "fixtures": fixtures_meta,
        "cells": cell_section,
        "frozen_models_sha256": artifact.get(
            "frozen_models_sha256", {}
        ),
        "captured_vectors_sha256": artifact.get(
            "captured_vectors_sha256"
        ),
        "table_sha256": sha,
    }
    return section, common_sense, flags_by_cell


def run_report(
    output_dir: Path,
    report_path: Path,
    *,
    r1_report: Path,
    r2_report: Path,
    r3_report: Path,
    kickoff_table: Path,
) -> int:
    """Assemble and write the R4 calibration-procedure report.

    Args:
        output_dir: Parent data directory.
        report_path: The resolved R4 report path.
        r1_report: R1 report path (its ``.d/`` holds checkpoints).
        r2_report: R2 report path (its ``.d/`` holds checkpoints).
        r3_report: R3 report path (its ``.d/`` holds checkpoints).
        kickoff_table: Path to the frozen Kickoff 2027 artifact.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: If any gate (G-PRE, G-DRAWS, G-R2, G-R3, R3
            protocol) fails or required inputs are malformed.
        FileNotFoundError / KeyError: Propagated from loading.
    """
    r1_path = Path(r1_report)
    r2_path = Path(r2_report)
    r3_path = Path(r3_report)
    r1_dir = Path(str(r1_path) + ".d")
    r3_dir = Path(str(r3_path) + ".d")
    checkpoint_dir = Path(str(report_path) + ".d")
    r1_doc = _load_json(r1_path)
    r3_doc = _load_json(r3_path)
    loaded = load_cv_cells(r1_dir, r3_dir)
    cv_section = _cv_section(loaded)
    world_targets = _world_targets_section(checkpoint_dir)
    world_cells = {
        target: block["cells"]
        for target, block in world_targets.items()
    }
    kickoff_section, common_sense, flags_by_cell = (
        _kickoff_section(kickoff_table)
    )
    repo_root = Path(__file__).resolve().parents[1]
    task_dir = (
        repo_root / "tasks/164-calibration-procedure-followup"
    )
    r3_protocol = _check_r3_protocol(
        r3_doc,
        before_state_path=task_dir / "before_state.txt",
        launch_head_path=task_dir / "launch_head.txt",
    )
    gates_doc_path = checkpoint_dir / "gates.json"
    gates_doc = (
        _load_json(gates_doc_path)
        if gates_doc_path.exists()
        else {}
    )
    gate_w = gates_doc.get("g_w")
    gate_t = gates_doc.get("g_t")
    if gate_w is None or gate_t is None:
        gate_w = _load_json(
            task_dir / "artifacts" / "gate_w.json"
        ).get("g_w", gate_t)
    gate_r2 = _check_g_r2(checkpoint_dir, Path(output_dir))
    g_pre = _g_pre(
        cv_section, world_targets, common_sense
    )
    g_draws = _g_draws(cv_section, r1_doc)
    decision = decide_calibration_procedure(
        cv_section["cells"], world_cells, common_sense
    )
    g_r3 = _g_r3(
        decision, cv_section["cells"], r3_doc
    )
    t_flags = _t_bound_flags(cv_section, world_targets)
    designated = str(decision["chosen"])
    confirmation = (
        decision["verdict"] == "candidate_for_prospective_check"
    )
    prospective = {
        "designated_cell": designated,
        "c_raw": decision["c_raw"],
        "confirmation_claim": bool(confirmation),
        "protocol": PROSPECTIVE_PROTOCOL,
        "note": (
            "PC-2 is descriptive for c_raw and the lambda-1 "
            "selectable cells with no confirmation claim"
            if not confirmation
            else (
                "c* is the designated cell for the confirmation "
                "read; adoption still needs CONFIRMED plus an "
                "explicit user decision"
            )
        ),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "git_head": r3_doc.get("git_head"),
        "inputs": {
            "r1_report": {
                "path": str(r1_path),
                "sha256": _sha256_file(r1_path),
            },
            "r2_report": {
                "path": str(r2_path),
                "sha256": _sha256_file(r2_path),
            },
            "r3_report": {
                "path": str(r3_path),
                "sha256": _sha256_file(r3_path),
            },
            "kickoff_table": {
                "path": str(kickoff_table),
                "sha256": _sha256_file(kickoff_table),
            },
        },
        "protocol": {
            "cells": [
                {
                    "name": name,
                    "l2_lambda": float(lam),
                    "temperature_procedure": proc,
                    "block": block,
                    "eligible": block != "observed",
                }
                for name, lam, proc, block in CELLS
            ],
            "base_cell": BASE_CELL,
            "lambda_form_names": {
                str(key): value
                for key, value in LAMBDA_FORM_NAMES.items()
            },
            "bootstrap": {
                "draws": BOOTSTRAP_DRAWS,
                "seed": BOOTSTRAP_SEED,
                "cv_seed_offset": CV_SEED_OFFSET,
                "target_seed_offsets": dict(
                    TARGET_SEED_OFFSETS
                ),
                "pc_seed_offsets": dict(PC_SEED_OFFSETS),
                "cluster": "match",
            },
            "selection_rule": (
                "one-SE over the 6 selectable cells only; c* = "
                "c_raw iff -delta_point > SE else BASE; ties within "
                "1e-12 break by (oof_last2, oof_shrunk) then larger "
                "lambda"
            ),
            "gate_order": [
                "A1",
                "A1s",
                "A2",
                "A3",
                "A4a",
                "A4b",
                "A5",
            ],
            "observed_block_ineligible": True,
            "d2_prototype_live_t": {
                str(key): dict(value)
                for key, value in PROTOTYPE_LIVE_T.items()
            },
            "d2_prototype_extra_shrunk": {
                str(key): dict(value)
                for key, value in PROTOTYPE_EXTRA_SHRUNK.items()
            },
            "target_roles": dict(TARGET_ROLES),
            "ece_bins": evaluate_model_scale.ECE_BINS,
            "t_grid_bounds": [T_GRID_LOW, T_GRID_HIGH],
            "power_statement": POWER_STATEMENT,
            "freeze_deadline": "2027-01-11T05:00Z",
            "live_model_unchanged": True,
        },
        "gates": {
            "g_base": loaded["gates"]["g_base"],
            "g_r1x": loaded["gates"]["g_r1x"],
            "g_pre": g_pre,
            "g_draws": g_draws,
            "g_r3": g_r3,
            "g_r2": gate_r2,
            "g_w": gate_w,
            "g_t": gate_t,
            "r3_protocol": r3_protocol,
            "row_counts": {
                target: {
                    "n_rows": int(
                        TARGET_EXPECTED_COUNTS[target][0]
                    ),
                    "n_matches": int(
                        TARGET_EXPECTED_COUNTS[target][1]
                    ),
                }
                for target in TARGET_NAMES
            },
            "cell_presence": {
                target: {
                    "n_cells": len(
                        world_targets[target]["cells"]
                    ),
                    "cells": list(
                        world_targets[target]["cells"].keys()
                    ),
                }
                for target in TARGET_NAMES
            },
            "t_bound_flags": t_flags,
        },
        "cv": cv_section,
        "world_targets": world_targets,
        "decision": decision,
        "kickoff": kickoff_section,
        "flags_by_cell": flags_by_cell,
        "prospective": prospective,
        "caveats": {
            "post_hoc_origin": (
                "The family was designed after the task-162 review "
                "saw the ordinal arm; the strict A1s bar protects "
                "against winner's curse."
            ),
            "observed_cells_ineligible": (
                "The 5 observed cells were seen before this plan and "
                "are scored but never selectable."
            ),
            "adoption_is_a_user_decision": (
                "No live change; c* is only a candidate for the "
                "pre-registered PC-2 prospective confirmation."
            ),
            "live_model_unchanged": True,
        },
    }
    _write_json_atomic(report_path, report)
    print(
        "wrote "
        f"{report_path} chosen={designated} "
        f"verdict={decision['verdict']}"
    )
    return 0


def parse_args(argv: Sequence[str] | None = None):
    """Parse the calibration-procedure driver command line.

    Args:
        argv: Argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``command`` (``arms`` or
        ``report``) and command-specific fields.

    Raises:
        SystemExit: On invalid arguments (argparse behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "M56b calibration-procedure study (tasks 164): arms and "
            "report."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    arms = sub.add_parser("arms")
    arms.add_argument("--output-dir", default="data")
    arms.add_argument("--report-path", default=None)
    arms.add_argument(
        "--gate-only", action="store_true", default=False
    )
    report = sub.add_parser("report")
    report.add_argument("--output-dir", default="data")
    report.add_argument("--report-path", default=None)
    report.add_argument(
        "--r1-report",
        default=(
            "data/world_multi/"
            "temporal_policy_selection_m56_l2_lambda_2023_2025.json"
        ),
    )
    report.add_argument(
        "--r2-report",
        default="data/world_multi/model_scale_study_m56.json",
    )
    report.add_argument(
        "--r3-report",
        default=(
            "data/world_multi/"
            "temporal_policy_selection_m56b_"
            "temperature_procedure_2023_2025.json"
        ),
    )
    report.add_argument(
        "--kickoff-table",
        default=(
            "tasks/164-calibration-procedure-followup/"
            "artifacts/kickoff2027_calibration_table.json"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested calibration-procedure subcommand.

    Args:
        argv: Argument list; ``None`` uses ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        ValueError: Propagated from arms/report gate failures or
            invalid paths.
    """
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    report_path = resolve_report_path(
        args.report_path, output_dir
    )
    if args.command == "arms":
        return run_arms(
            output_dir, report_path, gate_only=args.gate_only
        )
    return run_report(
        output_dir,
        report_path,
        r1_report=Path(args.r1_report),
        r2_report=Path(args.r2_report),
        r3_report=Path(args.r3_report),
        kickoff_table=Path(args.kickoff_table),
    )


if __name__ == "__main__":
    sys.exit(main())
