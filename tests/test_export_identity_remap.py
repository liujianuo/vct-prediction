"""Tests for task 169's identity-key veto remap in the export driver.

The predictor maps each fixture side's page id to its identity feature
key before simulating the veto, so veto actions can carry keys that
contain ``@`` (a page hosting several identities, or a rebrand identity
spanning two pages). The export recomputes the key the predictor used
for each side (:func:`drivers.export_predictions._fixture_key_to_page`)
and maps every veto action team back to the side page id before
reshaping (:func:`drivers.export_predictions._remap_result_veto_teams`).
"""

import json
import logging
from pathlib import Path

import pandas as pd
import pytest

from drivers import evaluate, identity_keys, predict
from drivers import export_predictions as ep
from models.greedy_veto_simulator import SimulatedVetoAction
from presentation import reshape
from tests._presentation_fixture_builders import (
    _make_actions,
    _make_ranked_entry,
    _make_result,
    _make_series,
    _make_spec,
    _StubPredictor,
    _write_json,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORLD_DIR = _REPO_ROOT / "data" / "world"
_WORLD_TABLES = ("matches", "maps", "team_identities", "player_map_stats")
_WORLD_ARTIFACTS = (
    "ordinal_logit_model.json",
    "temperature_scaling_model.json",
    "conditional_logit_ban_model.json",
    "conditional_logit_pick_model.json",
    "model_form.json",
)
_RECORD_805806 = {
    "match_id": "805806",
    "event": "VCT 2027: China Kickoff",
    "scheduled_at": "2027-01-15T04:00:00",
    "best_of": "Bo3",
    "team_a_id": "12685",
    "team_b_id": "12010",
    "team_a_name": "Trace Esports",
    "team_b_name": "Bilibili Gaming",
}

# --------------------------------------------------------------------------
# Local helpers (this file only).
# --------------------------------------------------------------------------


def _identity_tables():
    """Build the synthetic raw matches and identities tables for remaps.

    Args:
        Nothing.

    Returns:
        A ``(matches, identities)`` pair of DataFrames: matches ``m1``
        (2026-01-01, 500 vs 600), ``m2`` (2026-03-01, 500 vs 700) and
        ``m3`` (2026-04-01, 600 vs 700); page 500 hosts two identities
        (``500@m1`` and ``500@m2``), so it keeps ``@`` keys, while pages
        600 and 700 each host one identity and collapse to ``"600"``
        and ``"700"``.

    Raises:
        Nothing.
    """
    matches = pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "date": ["2026-01-01", "2026-03-01", "2026-04-01"],
            "team1_id": ["500", "500", "600"],
            "team2_id": ["600", "700", "700"],
        }
    )
    identities = pd.DataFrame(
        [
            {
                "match_id": "m1", "side": 1, "team_id": "500",
                "team_identity_id": "500@m1",
            },
            {
                "match_id": "m1", "side": 2, "team_id": "600",
                "team_identity_id": "600@m1",
            },
            {
                "match_id": "m2", "side": 1, "team_id": "500",
                "team_identity_id": "500@m2",
            },
            {
                "match_id": "m2", "side": 2, "team_id": "700",
                "team_identity_id": "700@m2",
            },
            {
                "match_id": "m3", "side": 1, "team_id": "600",
                "team_identity_id": "600@m1",
            },
            {
                "match_id": "m3", "side": 2, "team_id": "700",
                "team_identity_id": "700@m2",
            },
        ]
    )
    return matches, identities


def _lookup():
    """Build the synthetic page-key lookup from :func:`_identity_tables`.

    Returns:
        The ``page id -> sorted (date, match_id, key) history`` lookup
        from :func:`drivers.identity_keys.build_page_key_lookup`.

    Raises:
        Nothing (the synthetic tables are valid).
    """
    matches, identities = _identity_tables()
    return identity_keys.build_page_key_lookup(matches, identities)


def _actions_with_teams(team_a: str, team_b: str):
    """Build a synthetic veto sequence naming the given teams.

    Args:
        team_a: The team id or feature key substituted for every ``A``
            action team.
        team_b: The team id or feature key substituted for every ``B``
            action team.

    Returns:
        A 7-tuple of :class:`SimulatedVetoAction` records shaped like
        :func:`tests._presentation_fixture_builders._make_actions`.

    Raises:
        Nothing.
    """
    mapping = {"A": team_a, "B": team_b}
    return tuple(
        SimulatedVetoAction(
            action.step_index,
            None if action.team is None else mapping[action.team],
            action.action,
            action.map_name,
        )
        for action in _make_actions()
    )


def _result_naming(team_a: str, team_b: str, *, include_ranked=True):
    """Build a stub result whose actions carry the given team labels.

    Args:
        team_a: The team id or feature key substituted for ``A``.
        team_b: The team id or feature key substituted for ``B``.
        include_ranked: Whether to attach one ranked veto entry whose
            fixed sequence uses the same labels.

    Returns:
        A synthetic :class:`drivers.predict.PredictionResult`.

    Raises:
        Nothing.
    """
    actions = _actions_with_teams(team_a, team_b)
    if not include_ranked:
        return _make_result(predicted_veto=actions)
    ranked = _make_ranked_entry(
        actions, _make_series((0.4, 0.3, 0.2, 0.1), 3)
    )
    return _make_result(predicted_veto=actions, top_vetos=(ranked,))


def _all_fixture_veto_teams(fixture):
    """Collect every non-decider veto team id from one fixture record.

    Args:
        fixture: One reshaped :class:`presentation.contract.Fixture`.

    Returns:
        A list of the ``team`` values of every non-null veto step in the
        greedy sequence and each ranked entry's actions sequence.

    Raises:
        KeyError: If the fixture lacks the expected veto keys.
    """
    sequences = [fixture["overall"]["greedy_veto"]] + [
        entry["actions"] for entry in fixture["top_vetos"]
    ]
    return [
        step["team"]
        for sequence in sequences
        for step in sequence
        if step["team"] is not None
    ]


def _write_identity_export_tables(version_dir):
    """Write tiny export tables where page 100 hosts two identities.

    Args:
        version_dir: The dataset-version directory to write under.

    Returns:
        Nothing.

    Raises:
        OSError: If a parquet file cannot be written.
    """
    version_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "match_id": "m1",
                "event_name": "Other Event",
                "date": "2026-01-01",
                "status": "completed",
                "team1_id": "100",
                "team1_name": "Team 100",
                "team2_id": "400",
                "team2_name": "Team 400",
                "team1_score": 2,
                "team2_score": 1,
                "best_of": "Bo3",
            },
            {
                "match_id": "m2",
                "event_name": "Other Event",
                "date": "2026-02-01",
                "status": "completed",
                "team1_id": "100",
                "team1_name": "Team 100",
                "team2_id": "400",
                "team2_name": "Team 400",
                "team1_score": 2,
                "team2_score": 0,
                "best_of": "Bo3",
            },
        ]
    ).to_parquet(version_dir / "matches.parquet", index=False)
    pd.DataFrame(
        [
            {
                "match_id": "m1",
                "map_index": 0,
                "map_name": "Ascent",
                "winner": "100",
                "team1_score": 13,
                "team2_score": 11,
            }
        ]
    ).to_parquet(version_dir / "maps.parquet", index=False)
    pd.DataFrame(
        [
            {"match_id": "m1", "side": 1, "team_id": "100",
             "team_name": "Team 100", "team_identity_id": "100@m1"},
            {"match_id": "m1", "side": 2, "team_id": "400",
             "team_name": "Team 400", "team_identity_id": "400@x"},
            {"match_id": "m2", "side": 1, "team_id": "100",
             "team_name": "Team 100", "team_identity_id": "100@m2"},
            {"match_id": "m2", "side": 2, "team_id": "400",
             "team_name": "Team 400", "team_identity_id": "400@x"},
        ]
    ).to_parquet(version_dir / "team_identities.parquet", index=False)


def _identity_export_record():
    """Return one future fixture record for the main() remap test.

    Returns:
        A fixture record dict with page 100 against page 400.

    Raises:
        Nothing.
    """
    return {
        "match_id": "9001",
        "event": "VCT 2027: EMEA Kickoff",
        "scheduled_at": "2026-12-20T12:00:00",
        "best_of": "Bo3",
        "team_a_id": "100",
        "team_b_id": "400",
        "team_a_name": "New 100",
        "team_b_name": "New 400",
    }


def _identity_export_argv(tmp_path, fixtures_path):
    """Build the export CLI argv for the main() remap test.

    Args:
        tmp_path: The pytest tmp dir.
        fixtures_path: The fixtures file path.

    Returns:
        The argv list (without the program name and without any
        ``--pre-debut-identities`` flag).

    Raises:
        Nothing.
    """
    return [
        "--output-dir", str(tmp_path),
        "--version", "v1",
        "--fixtures", str(fixtures_path),
        "--as-of-date", "2026-12-01T00:00:00",
        "--tracked-events", str(tmp_path / "no_events.json"),
        "--branding-overrides", str(tmp_path / "no_branding.json"),
        "--logo-root", str(tmp_path / "no_logo_root"),
    ]


def _world_805806_available() -> bool:
    """Report whether the local world snapshot can run the 805806 test.

    Returns:
        ``True`` when ``data/world`` holds the four required parquet
        tables and the five fitted model artifacts, and page 12685
        hosts at least two identities in ``team_identities.parquet``;
        ``False`` otherwise.

    Raises:
        Nothing: unreadable tables make the check return ``False``.
    """
    if not all(
        (_WORLD_DIR / f"{name}.parquet").exists()
        for name in _WORLD_TABLES
    ):
        return False
    if not all(
        (_WORLD_DIR / name).exists() for name in _WORLD_ARTIFACTS
    ):
        return False
    try:
        identities = pd.read_parquet(
            _WORLD_DIR / "team_identities.parquet"
        )
    except (OSError, ValueError):
        return False
    rows = identities[identities["team_id"].astype(str) == "12685"]
    return rows["team_identity_id"].nunique() >= 2


# --------------------------------------------------------------------------
# Tests.
# --------------------------------------------------------------------------


# _fixture_key_to_page maps a multi-identity page's key to its page id.
def test_fixture_key_to_page_maps_multi_identity_key():
    lookup = _lookup()
    spec = _make_spec("f1", team_a_id="500", team_b_id="600")
    out = ep._fixture_key_to_page(
        spec,
        as_of_iso="2026-06-01T00:00:00",
        page_key_lookup=lookup,
        pre_debut_overrides=None,
    )
    assert out == {"500@m2": "500"}


# With page_key_lookup None the legacy pre-debut-only mapping is used.
def test_fixture_key_to_page_legacy_override_mapping():
    spec = _make_spec("f1", team_a_id="500", team_b_id="600")
    assert ep._fixture_key_to_page(
        spec,
        as_of_iso="2026-06-01T00:00:00",
        page_key_lookup=None,
        pre_debut_overrides=None,
    ) == {}
    assert ep._fixture_key_to_page(
        spec,
        as_of_iso="2026-06-01T00:00:00",
        page_key_lookup=None,
        pre_debut_overrides={"500": "500@predebut"},
    ) == {"500@predebut": "500"}


# A pre-debut override is reproduced through the forward lookup path.
def test_fixture_key_to_page_pre_debut_forward_path():
    lookup = _lookup()
    spec = _make_spec("f1", team_a_id="900", team_b_id="500")
    out = ep._fixture_key_to_page(
        spec,
        as_of_iso="2026-06-01T00:00:00",
        page_key_lookup=lookup,
        pre_debut_overrides={"900": "600"},
    )
    assert out == {"600": "900", "500@m2": "500"}


# D3: two sides resolving to the same key raise ValueError; export drops it.
def test_fixture_key_to_page_same_key_guard():
    lookup = _lookup()
    spec = _make_spec("f1", team_a_id="900", team_b_id="700")
    with pytest.raises(ValueError, match="both sides map to"):
        ep._fixture_key_to_page(
            spec,
            as_of_iso="2026-06-01T00:00:00",
            page_key_lookup=lookup,
            pre_debut_overrides={"900": "700"},
        )
    stub = _StubPredictor(
        results=[_result_naming("700", "700", include_ranked=False)]
    )
    fixtures, failures, _present = ep.export_fixtures(
        stub,
        [spec],
        {"900": "Nine", "700": "Seven"},
        as_of_iso="2026-06-01T00:00:00",
        top_n=10,
        page_key_lookup=lookup,
        pre_debut_overrides={"900": "700"},
    )
    assert failures == 1
    assert fixtures == []


# Regression (the live bug): identity keys in veto actions become page ids.
def test_export_fixtures_remaps_identity_keys(caplog):
    lookup = _lookup()
    spec = _make_spec(
        "f1",
        team_a_id="500",
        team_b_id="600",
        scheduled_at="2026-06-05T10:00:00",
    )
    stub = _StubPredictor(results=[_result_naming("500@m2", "600")])
    caplog.set_level(logging.INFO, logger=ep.logger.name)
    fixtures, failures, _present = ep.export_fixtures(
        stub,
        [spec],
        {"500": "Two Ident", "600": "Single"},
        as_of_iso="2026-06-01T00:00:00",
        top_n=10,
        page_key_lookup=lookup,
    )
    assert failures == 0
    assert len(fixtures) == 1
    fixture = fixtures[0]
    assert set(_all_fixture_veto_teams(fixture)) == {"500", "600"}
    for sequence in (
        [fixture["overall"]["greedy_veto"]]
        + [entry["actions"] for entry in fixture["top_vetos"]]
    ):
        for step in sequence:
            if step["team"] == "500":
                assert step["team_name"] == "Two Ident"
            elif step["team"] == "600":
                assert step["team_name"] == "Single"
    assert "@" not in json.dumps(fixture)
    assert (
        "identity key remap: page=500 key=500@m2" in caplog.text
    )
    assert "falling back" not in caplog.text


# Single-identity actions are unchanged with or without a lookup.
def test_export_fixtures_single_identity_unchanged(caplog):
    lookup = _lookup()
    spec = _make_spec(
        "f1",
        team_a_id="600",
        team_b_id="700",
        scheduled_at="2026-06-05T10:00:00",
    )
    names = {"600": "Single", "700": "Other"}
    with_lookup = _StubPredictor(results=[_result_naming("600", "700")])
    caplog.set_level(logging.INFO, logger=ep.logger.name)
    fixtures_with, failures_with, _p = ep.export_fixtures(
        with_lookup,
        [spec],
        names,
        as_of_iso="2026-06-01T00:00:00",
        top_n=10,
        page_key_lookup=lookup,
    )
    log_with = caplog.text
    without = _StubPredictor(results=[_result_naming("600", "700")])
    fixtures_without, failures_without, _p = ep.export_fixtures(
        without,
        [spec],
        names,
        as_of_iso="2026-06-01T00:00:00",
        top_n=10,
    )
    assert failures_with == 0
    assert failures_without == 0
    assert fixtures_with == fixtures_without
    assert "identity key remap" not in log_with


# D4 fallback: an '@' key whose prefix is a side page maps with 1 WARNING.
def test_export_fixtures_at_prefix_fallback_warns_once(caplog):
    spec = _make_spec(
        "f1",
        team_a_id="500",
        team_b_id="600",
        scheduled_at="2026-06-05T10:00:00",
    )
    stub = _StubPredictor(results=[_result_naming("500@m2", "600")])
    caplog.set_level(logging.INFO, logger=ep.logger.name)
    fixtures, failures, _present = ep.export_fixtures(
        stub,
        [spec],
        {"500": "Two Ident", "600": "Single"},
        as_of_iso="2026-06-01T00:00:00",
        top_n=10,
        page_key_lookup=None,
    )
    assert failures == 0
    assert len(fixtures) == 1
    assert set(_all_fixture_veto_teams(fixtures[0])) == {"500", "600"}
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and "falling back to page id 500" in record.getMessage()
    ]
    assert len(warnings) == 1


# D4 is not a blanket catch: an unmatched '@' prefix still fails reshape.
def test_export_fixtures_unmatched_prefix_still_fails(caplog):
    spec = _make_spec(
        "f1",
        team_a_id="500",
        team_b_id="600",
        scheduled_at="2026-06-05T10:00:00",
    )
    stub = _StubPredictor(results=[_result_naming("777@m9", "600")])
    with caplog.at_level(logging.ERROR, logger=ep.logger.name):
        fixtures, failures, _present = ep.export_fixtures(
            stub,
            [spec],
            {"500": "Two Ident", "600": "Single"},
            as_of_iso="2026-06-01T00:00:00",
            top_n=10,
            page_key_lookup=None,
        )
    assert failures == 1
    assert fixtures == []


# main() end to end: the written artifact carries page ids and names.
def test_main_identity_key_remap_end_to_end(
    tmp_path, monkeypatch, caplog
):
    _write_identity_export_tables(tmp_path / "v1")
    fixtures_path = tmp_path / "fixtures.json"
    _write_json(
        fixtures_path, {"fixtures": [_identity_export_record()]}
    )
    stub = _StubPredictor(results=[_result_naming("100@m2", "400")])
    monkeypatch.setattr(ep.predict, "Predictor", stub)
    with caplog.at_level(logging.INFO, logger=ep.logger.name):
        ep.main(_identity_export_argv(tmp_path, fixtures_path))
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "fixture 9001 identity key remap: page=100 key=100@m2" in msg
        for msg in messages
    )
    assert not any("falling back" in msg for msg in messages)
    artifact = json.loads(
        (tmp_path / "v1" / "predictions.json").read_text(
            encoding="utf-8"
        )
    )
    fixture = artifact["fixtures"][0]
    assert fixture["team_a"]["id"] == "100"
    assert "@" not in json.dumps(artifact)
    all_sequences = [fixture["overall"]["greedy_veto"]] + [
        entry["actions"] for entry in fixture["top_vetos"]
    ]
    for sequence in all_sequences:
        for step in sequence:
            if step["team"] == "100":
                assert step["team_name"] == "Team 100"
            elif step["team"] == "400":
                assert step["team_name"] == "Team 400"


# A missing identities table returns None with INFO and no WARNING.
def test_load_page_key_lookup_soft_missing_table_logs_info(
    tmp_path, caplog
):
    matches, _identities = _identity_tables()
    (tmp_path / "v1").mkdir()
    with caplog.at_level(logging.INFO, logger=ep.logger.name):
        result = ep._load_page_key_lookup_soft(
            matches, tmp_path, "v1"
        )
    assert result is None
    info = [
        record
        for record in caplog.records
        if record.levelno == logging.INFO
        and "team_identities.parquet missing" in record.getMessage()
    ]
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(info) == 1
    assert warnings == []


# Slow real-data check: the live-bug fixture 805806 exports cleanly.
@pytest.mark.slow
@pytest.mark.skipif(
    not _world_805806_available(),
    reason="local data/world snapshot lacks required tables/artifacts "
    "or page 12685 does not host two identities",
)
def test_real_world_805806_exports_with_page_ids(caplog):
    predictor = predict.Predictor(_REPO_ROOT / "data", "world")
    spec = ep.parse_fixture_record(_RECORD_805806)
    matches_df = evaluate.load_matches_table(
        _REPO_ROOT / "data", "world"
    )
    team_names = reshape.build_team_name_map(matches_df)
    lookup = ep._load_page_key_lookup_soft(
        matches_df, _REPO_ROOT / "data", "world"
    )
    assert lookup is not None
    with caplog.at_level(logging.INFO, logger=ep.logger.name):
        fixtures, failures, _present = ep.export_fixtures(
            predictor,
            [spec],
            team_names,
            as_of_iso="2026-12-31T12:00:00",
            top_n=10,
            page_key_lookup=lookup,
        )
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "fixture 805806 identity key remap: page=12685 key=12685@"
        in msg
        for msg in messages
    )
    assert not any("falling back" in msg for msg in messages)
    assert failures == 0
    assert len(fixtures) == 1
    fixture = fixtures[0]
    assert fixture["team_a"]["id"] == "12685"
    assert fixture["team_b"]["id"] == "12010"
    assert fixture["team_a"]["name"] == team_names["12685"]
    assert fixture["team_a"]["name"] == "Trace Esports"
    # Names come from the matches table; the local snapshot spells BLG's
    # page-12010 name out in full.
    assert fixture["team_b"]["name"] == team_names["12010"]
    assert "Bilibili Gaming" in fixture["team_b"]["name"]
    assert set(_all_fixture_veto_teams(fixture)) <= {"12685", "12010"}
    assert "@" not in json.dumps(fixture)
