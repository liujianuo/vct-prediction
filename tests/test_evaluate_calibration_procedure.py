"""Fast synthetic tests for drivers.evaluate_calibration_procedure."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivers import evaluate_calibration_procedure as driver
from evaluation import harness, region_splits


def _write_json(path: Path, obj) -> None:
    """Write one JSON object with deterministic formatting.

    Args:
        path: Destination path.
        obj: JSON-serializable object.

    Returns:
        Nothing.

    Raises:
        OSError: Propagated from writing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _checkpoint_payload(
    *,
    probs_ordinal,
    probs_temperature,
    coefficients,
    window_temperature,
    temp_oof_all,
    wins=None,
) -> dict:
    """Build one synthetic tune-style checkpoint.

    Args:
        probs_ordinal: ``(n, 4)`` ordinal probability rows.
        probs_temperature: ``(n, 4)`` temperature probability rows.
        coefficients: Per-window coefficient dict.
        window_temperature: Per-window served temperature list.
        temp_oof_all: Per-window all-rows OOF temperature list.
        wins: Optional per-row window indices.

    Returns:
        A dict shaped like a tune checkpoint with two windows.

    Raises:
        Nothing.
    """
    n_rows = len(probs_ordinal)
    n_windows = len(window_temperature)
    keys = [f"m{i}" for i in range(n_rows)]
    losses = {
        "ordinal": {
            "map_log_loss": [0.1 * (i + 1) for i in range(n_rows)],
            "map_binary_log_loss": [0.2] * n_rows,
            "map_rps": [0.3] * n_rows,
        },
        "temperature": {
            "map_log_loss": [0.11 * (i + 1) for i in range(n_rows)],
            "map_binary_log_loss": [0.21] * n_rows,
            "map_rps": [0.31] * n_rows,
        },
    }
    window_detail = []
    for pos in range(n_windows):
        entry = {
            "index": pos,
            "temperature": float(window_temperature[pos]),
            "n_train_maps": 10,
            "converged": True,
            "coefficients": dict(coefficients),
        }
        if temp_oof_all is not None:
            entry["temperature_detail"] = {
                "procedure": "synthetic",
                "temperature_oof_all": float(temp_oof_all[pos]),
                "folds_used": [1],
                "n_rows_used": 1,
            }
        window_detail.append(entry)
    return {
        "config": "synthetic",
        "family": "synthetic",
        "label": "synthetic",
        "params": {},
        "fingerprint": {},
        "runtime_seconds": 0.0,
        "feature_seconds": 0.0,
        "match_ids": keys,
        "map_indices": [0] * n_rows,
        "window_indices": list(
            wins
            if wins is not None
            else [i % n_windows for i in range(n_rows)]
        ),
        "outcome_ordinal": [i % 4 for i in range(n_rows)],
        "losses": losses,
        "probs": {
            "ordinal": [[float(x) for x in row] for row in probs_ordinal],
            "temperature": [
                [float(x) for x in row] for row in probs_temperature
            ],
        },
        "window_detail": window_detail,
    }


def _synthetic_cv_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Write synthetic R1/R3 checkpoint directories.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        A ``(r1_dir, r3_dir)`` tuple.

    Raises:
        Nothing.
    """
    r1_dir = tmp_path / "r1.d"
    r3_dir = tmp_path / "r3.d"
    rng = np.random.default_rng(0)
    n_rows = 12
    base_temp = rng.random((n_rows, 4))
    base_temp = base_temp / base_temp.sum(axis=1, keepdims=True)
    base_ord = np.clip(base_temp + 0.01, 0.01, 0.9)
    base_ord = base_ord / base_ord.sum(axis=1, keepdims=True)
    r1_by_lam = {}
    for lam, name in (
        (1.0, "base"),
        (0.3, "l2_0p3"),
        (0.1, "l2_0p1"),
    ):
        ord_probs = np.clip(
            base_ord + 0.02 * lam, 0.01, 0.9
        )
        ord_probs = ord_probs / ord_probs.sum(
            axis=1, keepdims=True
        )
        temp_probs = np.clip(
            base_temp + 0.01 * lam, 0.01, 0.9
        )
        temp_probs = temp_probs / temp_probs.sum(
            axis=1, keepdims=True
        )
        payload = _checkpoint_payload(
            probs_ordinal=ord_probs,
            probs_temperature=temp_probs,
            coefficients={"f": 0.1 * lam},
            window_temperature=[0.5 + lam, 0.6 + lam],
            temp_oof_all=None,
        )
        payload["config"] = name
        _write_json(r1_dir / f"{name}.json", payload)
        r1_by_lam[lam] = payload
    base_r3 = copy.deepcopy(r1_by_lam[1.0])
    base_r3["window_detail"][0]["temperature_detail"] = {
        "procedure": "oof_all",
        "temperature_oof_all": 0.5 + 1.0,
        "folds_used": [1],
        "n_rows_used": 1,
    }
    base_r3["window_detail"][1]["temperature_detail"] = {
        "procedure": "oof_all",
        "temperature_oof_all": 0.6 + 1.0,
        "folds_used": [1],
        "n_rows_used": 1,
    }
    _write_json(r3_dir / "base.json", base_r3)
    for name, lam, proc, block in driver.CELLS:
        if block != "selectable":
            continue
        src = r1_by_lam[lam]
        payload = copy.deepcopy(src)
        payload["config"] = f"tp_{name}"
        payload["params"] = {
            "l2_lambda": lam,
            "temperature_procedure": proc,
        }
        # ordinal probs stay equal to R1 (G-R1X); temperature varies.
        temp_probs = np.clip(
            np.asarray(src["probs"]["temperature"], dtype=float)
            + 0.005,
            0.01,
            0.9,
        )
        temp_probs = temp_probs / temp_probs.sum(
            axis=1, keepdims=True
        )
        payload["probs"]["temperature"] = temp_probs.tolist()
        for pos, entry in enumerate(payload["window_detail"]):
            entry["temperature"] = 0.4 + 0.1 * lam + 0.01 * pos
            entry["temperature_detail"] = {
                "procedure": proc,
                "temperature_oof_all": src["window_detail"][pos][
                    "temperature"
                ],
                "folds_used": [1],
                "n_rows_used": 1,
            }
        _write_json(r3_dir / f"tp_{name}.json", payload)
    return r1_dir, r3_dir


def test_served_probs_off_uses_ordinal_and_others_temperature():
    # off serves the ordinal arm; every other procedure serves the
    # temperature arm.
    ckpt = {
        "probs": {
            "ordinal": [[0.1, 0.2, 0.3, 0.4]],
            "temperature": [[0.4, 0.3, 0.2, 0.1]],
        }
    }
    assert driver.served_probs(ckpt, "off").tolist() == [
        [0.1, 0.2, 0.3, 0.4]
    ]
    for proc in ("oof_all", "oof_last2", "oof_shrunk"):
        assert driver.served_probs(ckpt, proc).tolist() == [
            [0.4, 0.3, 0.2, 0.1]
        ]
    with pytest.raises(ValueError, match="unknown temperature"):
        driver.served_probs(ckpt, "bogus")


def test_load_cv_cells_aligns_all_twelve_cells(tmp_path):
    # The synthetic R1/R3 pair passes G-BASE, G-R1X and key alignment
    # and yields 12 served probability matrices.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    loaded = driver.load_cv_cells(r1_dir, r3_dir)
    assert len(loaded["cells"]) == 12
    assert loaded["cells"][driver.BASE_CELL]["block"] == "base"
    assert len(loaded["match_ids"]) == 12
    assert loaded["gates"]["g_base"]["max_abs_diff"] == 0.0
    assert (
        loaded["cells"]["l1p0_oofall"]["probs"].shape
        == (12, 4)
    )
    assert loaded["cells"]["l1p0_off"]["temperature_procedure"] == (
        "off"
    )


def test_load_cv_cells_raises_on_g_base_loss_mismatch(tmp_path):
    # A single losses bit difference in R3 BASE triggers G-BASE.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    path = r3_dir / "base.json"
    doc = json.loads(path.read_text())
    doc["losses"]["temperature"]["map_log_loss"][0] += 1e-12
    _write_json(path, doc)
    with pytest.raises(ValueError, match="G-BASE"):
        driver.load_cv_cells(r1_dir, r3_dir)


def test_load_cv_cells_raises_on_g_base_key_mismatch(tmp_path):
    # A match_ids difference in R3 BASE triggers G-BASE.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    path = r3_dir / "base.json"
    doc = json.loads(path.read_text())
    doc["match_ids"][0] = "other"
    _write_json(path, doc)
    with pytest.raises(ValueError, match="G-BASE"):
        driver.load_cv_cells(r1_dir, r3_dir)


def test_load_cv_cells_raises_on_g_r1x_ordinal_probs(tmp_path):
    # A changed ordinal probability in any R3 config triggers G-R1X.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    path = r3_dir / "tp_l0p3_last2.json"
    doc = json.loads(path.read_text())
    doc["probs"]["ordinal"][0][0] += 1e-9
    _write_json(path, doc)
    with pytest.raises(ValueError, match="G-R1X"):
        driver.load_cv_cells(r1_dir, r3_dir)


def test_load_cv_cells_raises_on_g_r1x_coefficients(tmp_path):
    # Changed window coefficients trigger G-R1X.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    path = r3_dir / "tp_l0p3_shrunk.json"
    doc = json.loads(path.read_text())
    doc["window_detail"][0]["coefficients"]["f"] += 0.01
    _write_json(path, doc)
    with pytest.raises(ValueError, match="G-R1X"):
        driver.load_cv_cells(r1_dir, r3_dir)


def test_load_cv_cells_raises_on_g_r1x_temperature_oof_all(
    tmp_path,
):
    # A changed temperature_oof_all triggers G-R1X.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    path = r3_dir / "tp_l0p1_last2.json"
    doc = json.loads(path.read_text())
    doc["window_detail"][0]["temperature_detail"][
        "temperature_oof_all"
    ] += 0.01
    _write_json(path, doc)
    with pytest.raises(ValueError, match="G-R1X"):
        driver.load_cv_cells(r1_dir, r3_dir)


def test_load_cv_cells_raises_on_outcome_mismatch(tmp_path):
    # Key alignment checks outcome_ordinal equality across cells.
    r1_dir, r3_dir = _synthetic_cv_dirs(tmp_path)
    path = r1_dir / "l2_0p1.json"
    doc = json.loads(path.read_text())
    doc["outcome_ordinal"][0] += 1
    _write_json(path, doc)
    with pytest.raises(ValueError, match="outcome"):
        driver.load_cv_cells(r1_dir, r3_dir)


def _base_cv_stats() -> dict:
    """Build a passing CV stats mapping for all 12 cells.

    Args:
        Nothing.

    Returns:
        A cell -> stats mapping with the chosen selectable candidate
        ``l0p3_shrunk`` winning and all gates passing.

    Raises:
        Nothing.
    """
    stats = {}
    for name, _lam, _proc, _block in driver.CELLS:
        if name == driver.BASE_CELL:
            stats[name] = {
                "mean_ll": 1.0,
                "delta_vs_base": {
                    "point": 0.0,
                    "se": 0.0,
                    "ci95_low": 0.0,
                    "ci95_high": 0.0,
                },
                "slope": {
                    "point": 1.0,
                    "ci95_low": 0.8,
                    "ci95_high": 1.3,
                },
                "sharpness": {"point": 0.04},
            }
        elif name == "l0p3_shrunk":
            stats[name] = {
                "mean_ll": 0.95,
                "delta_vs_base": {
                    "point": -0.01,
                    "se": 0.001,
                    "ci95_low": -0.012,
                    "ci95_high": -0.008,
                },
                "slope": {
                    "point": 1.0,
                    "ci95_low": 0.9,
                    "ci95_high": 1.1,
                },
                "sharpness": {"point": 0.06},
            }
        else:
            stats[name] = {
                "mean_ll": 1.0,
                "delta_vs_base": {
                    "point": 0.0,
                    "se": 0.001,
                    "ci95_low": -0.002,
                    "ci95_high": 0.002,
                },
                "slope": {
                    "point": 1.0,
                    "ci95_low": 0.9,
                    "ci95_high": 1.1,
                },
                "sharpness": {"point": 0.05},
            }
    return stats


def _base_world_stats() -> dict:
    """Build a passing world stats mapping for all cells/targets.

    Args:
        Nothing.

    Returns:
        A target -> cell -> stats mapping with all A4 deltas negative.

    Raises:
        Nothing.
    """
    out = {}
    for target in ("t25_late", "t26_live", "t25_kickoff", "t26_kickoff"):
        out[target] = {}
        for name, *_rest in driver.CELLS:
            out[target][name] = {
                "delta_vs_base": {
                    "ll4": {
                        "point": -0.001,
                        "se": 0.002,
                        "ci95_low": -0.005,
                        "ci95_high": 0.003,
                    }
                }
            }
    return out


def _base_common_sense() -> dict:
    """Build a passing common-sense mapping for all 12 cells.

    Args:
        Nothing.

    Returns:
        A cell -> ``{"evaluable": True, "flags": empty}`` mapping.

    Raises:
        Nothing.
    """
    return {
        name: {
            "evaluable": True,
            "flags": {"F1": [], "F2": [], "F3": []},
        }
        for name, *_rest in driver.CELLS
    }


def test_decide_all_gates_pass_is_candidate():
    # With l0p3_shrunk selected and every gate passing, the verdict is
    # the prospective-check candidate (not adoption).
    decision = driver.decide_calibration_procedure(
        _base_cv_stats(),
        _base_world_stats(),
        _base_common_sense(),
    )
    assert decision["c_raw"] == "l0p3_shrunk"
    assert decision["chosen"] == "l0p3_shrunk"
    assert decision["verdict"] == "candidate_for_prospective_check"
    assert decision["first_failed_gate"] is None
    assert decision["plain_one_se_verdict"] == (
        "candidate_for_prospective_check"
    )
    assert decision["a4"]["t25_late"]["delta"] == -0.001
    assert "power" in decision["power_statement"].lower()


def test_decide_single_failed_gates():
    # Each single failed gate yields the stated verdict and first
    # failed gate.
    cases = []

    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["delta_vs_base"]["point"] = 0.01
    cases.append(
        ("A1", "BASE", cv, _base_world_stats(), _base_common_sense())
    )

    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["delta_vs_base"]["ci95_high"] = -0.0
    cv["l0p3_shrunk"]["delta_vs_base"]["ci95_high"] = 0.0
    cases.append(
        ("A1s", "BASE", cv, _base_world_stats(), _base_common_sense())
    )

    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["slope"]["ci95_low"] = 1.2
    cv["l0p3_shrunk"]["slope"]["ci95_high"] = 1.5
    cases.append(
        ("A2", "BASE", cv, _base_world_stats(), _base_common_sense())
    )

    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["sharpness"] = {"point": 0.03}
    cases.append(
        ("A3", "BASE", cv, _base_world_stats(), _base_common_sense())
    )

    world = _base_world_stats()
    world["t25_late"]["l0p3_shrunk"]["delta_vs_base"]["ll4"][
        "point"
    ] = 0.001
    cases.append(
        ("A4a", "world_multi_only", _base_cv_stats(), world,
         _base_common_sense())
    )

    world = _base_world_stats()
    world["t26_live"]["l0p3_shrunk"]["delta_vs_base"]["ll4"][
        "point"
    ] = 0.001
    cases.append(
        ("A4b", "world_multi_only", _base_cv_stats(), world,
         _base_common_sense())
    )

    cs = _base_common_sense()
    cs["l0p3_shrunk"]["flags"]["F2"] = [{"match_id": "x"}]
    cases.append(
        ("A5", "fails_common_sense", _base_cv_stats(),
         _base_world_stats(), cs)
    )

    for gate, verdict, cv_s, world_s, cs_s in cases:
        decision = driver.decide_calibration_procedure(
            cv_s, world_s, cs_s
        )
        assert decision["first_failed_gate"] == gate, gate
        assert decision["verdict"] == verdict, gate


def test_decide_one_se_not_met_reports_c_raw_gates():
    # One-SE not met -> c*=BASE, verdict BASE, A1 first; the gates are
    # still reported for c_raw as descriptive.
    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["delta_vs_base"]["point"] = 0.0005
    cv["l0p3_shrunk"]["delta_vs_base"]["se"] = 0.001
    decision = driver.decide_calibration_procedure(
        cv, _base_world_stats(), _base_common_sense()
    )
    assert decision["c_raw"] == "l0p3_shrunk"
    assert decision["chosen"] == driver.BASE_CELL
    assert decision["verdict"] == "BASE"
    assert decision["first_failed_gate"] == "A1"
    assert decision["evaluated_cell"] == "l0p3_shrunk"
    assert decision["gates"] == decision["c_raw_gates"]
    assert decision["gates"]["A2"] is True
    assert decision["gates"]["A3"] is True


def test_decide_observed_cells_never_chosen():
    # An observed cell with the lowest LL anywhere is still excluded
    # from selection and reported in the ineligible observed table.
    cv = _base_cv_stats()
    cv["l0p1_off"]["mean_ll"] = 0.1
    decision = driver.decide_calibration_procedure(
        cv, _base_world_stats(), _base_common_sense()
    )
    assert decision["c_raw"] != "l0p1_off"
    assert decision["chosen"] != "l0p1_off"
    assert set(decision["observed_cells"]) == {
        "l1p0_off",
        "l0p3_off",
        "l0p1_off",
        "l0p3_oofall",
        "l0p1_oofall",
    }
    assert all(
        entry["ineligible"] is True
        for entry in decision["observed_cells"].values()
    )


def test_decide_tie_break_order():
    # Exact LL ties prefer oof_last2 over oof_shrunk, then the larger
    # lambda.
    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["mean_ll"] = 0.95
    cv["l0p3_last2"]["mean_ll"] = 0.95
    decision = driver.decide_calibration_procedure(
        cv, _base_world_stats(), _base_common_sense()
    )
    assert decision["c_raw"] == "l0p3_last2"
    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["mean_ll"] = 1.0
    cv["l0p3_last2"]["mean_ll"] = 1.0
    cv["l1p0_last2"]["mean_ll"] = 1.0
    cv["l0p1_last2"]["mean_ll"] = 1.0
    cv["l1p0_last2"]["delta_vs_base"] = {
        "point": -0.01,
        "se": 0.001,
        "ci95_low": -0.012,
        "ci95_high": -0.008,
    }
    cv["l1p0_last2"]["slope"] = {
        "point": 1.0,
        "ci95_low": 0.9,
        "ci95_high": 1.1,
    }
    cv["l1p0_last2"]["sharpness"] = {"point": 0.06}
    decision = driver.decide_calibration_procedure(
        cv, _base_world_stats(), _base_common_sense()
    )
    assert decision["c_raw"] == "l1p0_last2"


def test_decide_plain_one_se_verdict_skips_a1s():
    # Strict A1s fails but every other gate passes: strict verdict is
    # BASE (first A1s) while the plain one-SE screening chain reaches
    # the candidate verdict.
    cv = _base_cv_stats()
    cv["l0p3_shrunk"]["delta_vs_base"]["ci95_high"] = 0.0001
    decision = driver.decide_calibration_procedure(
        cv, _base_world_stats(), _base_common_sense()
    )
    assert decision["verdict"] == "BASE"
    assert decision["first_failed_gate"] == "A1s"
    assert decision["plain_one_se_verdict"] == (
        "candidate_for_prospective_check"
    )
    assert decision["plain_one_se_first_failed_gate"] is None
    world = _base_world_stats()
    world["t25_late"]["l0p3_shrunk"]["delta_vs_base"]["ll4"][
        "point"
    ] = 0.001
    decision = driver.decide_calibration_procedure(
        cv, world, _base_common_sense()
    )
    assert decision["verdict"] == "BASE"
    assert decision["plain_one_se_verdict"] == "world_multi_only"


def _fixture(mid, est_a, est_b, cold_a=False, cold_b=False, zs=None):
    """Build one common-sense fixture mapping.

    Args:
        mid: Match id string.
        est_a: Side A est26 count or ``None``.
        est_b: Side B est26 count or ``None``.
        cold_a: Side A cold-start flag.
        cold_b: Side B cold-start flag.
        zs: Optional sequence of z-check dicts.

    Returns:
        A fixture mapping.

    Raises:
        Nothing.
    """
    return {
        "match_id": mid,
        "est26_a": est_a,
        "est26_b": est_b,
        "cold_start_a": cold_a,
        "cold_start_b": cold_b,
        "z_checks": list(zs or []),
    }


def test_common_sense_flags_f1_and_na_roster():
    # F1 fires at 0.551 but not at 0.549, in either favourite
    # direction; a side without a roster blocks F1 and is recorded.
    fixtures = [
        _fixture("m1", 1, 3),
        _fixture("m2", 1, 3),
        _fixture("m3", 3, 1),
        _fixture("m4", 3, 1),
        _fixture("m5", 1, None),
        _fixture("m6", None, 0),
    ]
    cell_probs = {
        "c": {
            "m1": 0.551,
            "m2": 0.549,
            "m3": 0.449,
            "m4": 0.451,
            "m5": 0.95,
            "m6": 0.95,
        }
    }
    result = driver.common_sense_flags(fixtures, cell_probs)["c"]
    fired = [item["match_id"] for item in result["F1"]]
    assert fired == ["m1", "m3"]
    assert result["F1_na"] == ["m5", "m6"]
    assert result["F2"] == []
    assert result["F3"] == []
    assert result["has_flag"] is True
    assert result["n_flags"] == 2


def test_common_sense_flags_f2_bounds():
    # F2 is strict: cold-v-cold 0.75/0.25 do not fire, 0.751/0.249 do.
    fixtures = [
        _fixture("hi0", 0, 0, True, True),
        _fixture("hi1", 0, 0, True, True),
        _fixture("lo0", 0, 0, True, True),
        _fixture("lo1", 0, 0, True, True),
        _fixture("warm", 0, 0, True, False),
    ]
    cell_probs = {
        "c": {
            "hi0": 0.75,
            "hi1": 0.751,
            "lo0": 0.25,
            "lo1": 0.249,
            "warm": 0.99,
        }
    }
    result = driver.common_sense_flags(fixtures, cell_probs)["c"]
    assert [item["match_id"] for item in result["F2"]] == [
        "hi1",
        "lo1",
    ]


def test_common_sense_flags_f3_threshold():
    # F3 fires only on |z| > 4 (strict).
    fixtures = [
        _fixture(
            "m1",
            2,
            2,
            zs=[{"map_name": "Haven", "feature": "elo", "z": 4.0}],
        ),
        _fixture(
            "m2",
            2,
            2,
            zs=[
                {
                    "map_name": "Split",
                    "feature": "acs",
                    "z": -4.001,
                }
            ],
        ),
    ]
    cell_probs = {"c": {"m1": 0.5, "m2": 0.5}}
    result = driver.common_sense_flags(fixtures, cell_probs)["c"]
    assert [item["match_id"] for item in result["F3"]] == ["m2"]
    assert result["F3"][0]["z"] == -4.001


def _write_live_source(
    source: Path,
    *,
    temperature: float = 2.0,
) -> None:
    """Write minimal live-path model JSONs into a directory.

    Args:
        source: Destination directory.
        temperature: Temperature stored in the temperature artifact.

    Returns:
        Nothing.

    Raises:
        OSError: Propagated from writing.
    """
    _write_json(
        source / "ordinal_logit_model.json",
        {
            "feature_names": ["f1", "f2"],
            "coefficients": [0.5, -0.25],
            "n_train": 10,
            "thresholds": [-0.5, 0.0, 0.5],
        },
    )
    _write_json(
        source / "temperature_scaling_model.json",
        {
            "temperature": temperature,
            "thresholds": [-0.5, 0.0, 0.5],
            "n_calibration": 8,
            "oof_coverage": {},
            "t_grid_min": 0.05,
            "t_grid_max": 20.0,
            "calibration_nll_at_t1": 1.0,
            "calibration_nll_at_t_star": 0.9,
        },
    )
    _write_json(source / "model_form.json", {"artifact": "model_form"})


def _live_target(n_rows: int) -> dict:
    """Build a minimal t26_live target dict for run_live_cell.

    Args:
        n_rows: Target row count.

    Returns:
        A target dict with the fields run_live_cell fingerprints.

    Raises:
        Nothing.
    """
    return {
        "name": "t26_live",
        "boundary": "2026-08-22",
        "end": "2026-10-19",
        "n_target_rows": n_rows,
        "arms": {"W": {"n_train_rows": 10}},
    }


def test_run_live_cell_rewrites_t_records_original_and_scores(
    tmp_path,
):
    # The stub scorer sees the rewritten T; the checkpoint records the
    # original T and recomputed losses; a second call resumes without
    # rescoring.
    source = tmp_path / "fresh"
    _write_live_source(source, temperature=2.0)
    out_dir = tmp_path / "cell"
    calls = {"n": 0}

    def stub_score(model_dir, tables, *, initial_ratings=None):
        """Score deterministic probs derived from the stored T.

        Args:
            model_dir: Model artifact directory.
            tables: Score tables tuple.
            initial_ratings: Priors mapping.

        Returns:
            A score dict with ``log_loss`` and ``frame``.

        Raises:
            Nothing.
        """
        calls["n"] += 1
        temp = json.loads(
            (Path(model_dir) / "temperature_scaling_model.json").read_text()
        )["temperature"]
        rows = [
            {
                "match_id": "m1",
                "map_index": 0,
                "date": "2026-09-01",
                "outcome_ordinal": 0,
                "p_a_regulation": 0.4 + 0.01 * temp,
                "p_a_ot": 0.1,
                "p_b_ot": 0.1,
                "p_b_regulation": 0.4 - 0.01 * temp,
            },
            {
                "match_id": "m1",
                "map_index": 1,
                "date": "2026-09-01",
                "outcome_ordinal": 2,
                "p_a_regulation": 0.2,
                "p_a_ot": 0.1,
                "p_b_ot": 0.1,
                "p_b_regulation": 0.6,
            },
        ]
        frame = pd.DataFrame(rows)
        probs = frame[
            list(region_splits_prediction_columns())
        ].to_numpy(dtype=float)
        y = frame["outcome_ordinal"].to_numpy(dtype=int)
        losses = region_splits.map_row_losses(probs, y)
        frame["log_loss"] = losses["map_log_loss"]
        return {
            "log_loss": float(losses["map_log_loss"].mean()),
            "rps": float(losses["map_rps"].mean()),
            "n_test_maps": len(frame),
            "frame": frame,
        }

    def region_splits_prediction_columns():
        """Return the harness prediction column names.

        Args:
            Nothing.

        Returns:
            The four category probability column names.

        Raises:
            Nothing.
        """
        return tuple(harness.PREDICTION_COLUMNS)

    target = _live_target(2)
    ckpt = driver.run_live_cell(
        "l0p3_shrunk",
        out_dir,
        target=target,
        temperature=3.0,
        source_dir=source,
        score_tables=(),
        initial_ratings={"k": 1.0},
        git_head="toy",
        inputs_sha256={"x": "y"},
        score_fn=stub_score,
    )
    assert calls["n"] == 1
    temp_doc = json.loads(
        (out_dir / "temperature_scaling_model.json").read_text()
    )
    assert temp_doc["temperature"] == 3.0
    assert temp_doc["n_calibration"] == 8
    assert ckpt["original_temperature"] == 2.0
    assert ckpt["temperature"] == 3.0
    assert ckpt["T"] == 3.0
    assert ckpt["cell"] == "l0p3_shrunk"
    assert ckpt["temperature_procedure"] == "oof_shrunk"
    assert len(ckpt["losses"]["map_log_loss"]) == 2
    assert ckpt["priors_key_count"] == 1
    saved_path = tmp_path / "t26_live__W__l0p3_shrunk.json"
    assert saved_path.exists()
    saved = json.loads(saved_path.read_text())
    assert saved["fingerprint"]["temperature"] == 3.0
    second = driver.run_live_cell(
        "l0p3_shrunk",
        out_dir,
        target=target,
        temperature=3.0,
        source_dir=source,
        score_tables=(),
        initial_ratings={"k": 1.0},
        git_head="toy",
        inputs_sha256={"x": "y"},
        score_fn=stub_score,
    )
    assert calls["n"] == 1
    assert second == ckpt
    changed = driver.run_live_cell(
        "l0p3_shrunk",
        out_dir,
        target=target,
        temperature=4.0,
        source_dir=source,
        score_tables=(),
        initial_ratings={"k": 1.0},
        git_head="toy",
        inputs_sha256={"x": "y"},
        score_fn=stub_score,
    )
    assert calls["n"] == 2
    assert changed["temperature"] == 4.0


def test_run_live_cell_raises_on_loss_disagreement(tmp_path):
    # A stub whose frame log_loss disagrees with map_row_losses raises.
    source = tmp_path / "fresh"
    _write_live_source(source, temperature=2.0)
    out_dir = tmp_path / "cell"

    def bad_score(model_dir, tables, *, initial_ratings=None):
        """Return a frame whose log_loss column is wrong.

        Args:
            model_dir: Model directory.
            tables: Unused tables.
            initial_ratings: Unused priors.

        Returns:
            A score dict with a corrupted log_loss column.

        Raises:
            Nothing.
        """

        frame = pd.DataFrame(
            [
                {
                    "match_id": "m1",
                    "map_index": 0,
                    "date": "2026-09-01",
                    "outcome_ordinal": 0,
                    "p_a_regulation": 0.4,
                    "p_a_ot": 0.1,
                    "p_b_ot": 0.1,
                    "p_b_regulation": 0.4,
                    "log_loss": 99.0,
                }
            ]
        )
        return {
            "log_loss": 99.0,
            "rps": 0.0,
            "n_test_maps": 1,
            "frame": frame,
        }

    with pytest.raises(ValueError, match="recomputed log_loss"):
        driver.run_live_cell(
            "l0p3_shrunk",
            out_dir,
            target=_live_target(1),
            temperature=3.0,
            source_dir=source,
            score_tables=(),
            score_fn=bad_score,
        )


def test_resolve_report_path_rejections(tmp_path):
    # The default path is allowed; *_model.json and protected data
    # subdirs are rejected.
    default = driver.resolve_report_path(None, tmp_path)
    assert default == (
        tmp_path
        / "world_multi"
        / "calibration_procedure_study_m56b.json"
    )
    for bad in (
        tmp_path / "world_multi" / "x_model.json",
        tmp_path / "world" / "report.json",
        tmp_path / "v1" / "report.json",
        tmp_path / "shadow_era_d00" / "report.json",
    ):
        with pytest.raises(ValueError):
            driver.resolve_report_path(bad, tmp_path)
    allowed = tmp_path / "world_multi" / "ok_report.json"
    assert driver.resolve_report_path(allowed, tmp_path) == allowed


def test_cli_parses_arms_gate_only_and_report(tmp_path):
    # The CLI accepts the arms gate-only and report forms.
    args = driver.parse_args(
        [
            "arms",
            "--gate-only",
            "--output-dir",
            "data",
            "--report-path",
            str(tmp_path / "r4.json"),
        ]
    )
    assert args.command == "arms"
    assert args.gate_only is True
    assert args.report_path == str(tmp_path / "r4.json")
    report = driver.parse_args(
        [
            "report",
            "--r1-report",
            "a.json",
            "--r2-report",
            "b.json",
            "--r3-report",
            "c.json",
            "--kickoff-table",
            "d.json",
            "--report-path",
            str(tmp_path / "r4.json"),
        ]
    )
    assert report.command == "report"
    assert report.r1_report == "a.json"
    assert report.kickoff_table == "d.json"


def test_ensure_fresh_lambda_skips_on_matching_marker(
    tmp_path, monkeypatch
):
    # A matching marker plus model files skips train_model_form.main.
    checkpoint_dir = tmp_path / "ckpt"
    output_dir = tmp_path / "data"
    checkpoint_dir.mkdir()
    cell_name = driver.BASE_CELL
    out_dir = checkpoint_dir / f"t26_live__W__{cell_name}"
    out_dir.mkdir()
    _write_live_source(out_dir, temperature=1.0)
    inputs = {"data/world/x.parquet": "abc"}
    expected = driver._fresh_lambda_expected(
        output_dir, "m48_sep_wide", inputs, "head"
    )
    _write_json(
        checkpoint_dir / f"_fresh_lambda_{cell_name}.json",
        expected,
    )
    called = {"n": 0}

    def fake_main(argv):
        """Fail if training is attempted on a matching marker.

        Args:
            argv: CLI argument list.

        Returns:
            Zero.

        Raises:
            AssertionError: Always, to catch an unwanted retrain.
        """
        called["n"] += 1
        return 0

    monkeypatch.setattr(driver.train_model_form, "main", fake_main)
    got = driver._ensure_fresh_lambda(
        cell_name,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        inputs_sha256=inputs,
        git_head="head",
    )
    assert got == out_dir
    assert called["n"] == 0
