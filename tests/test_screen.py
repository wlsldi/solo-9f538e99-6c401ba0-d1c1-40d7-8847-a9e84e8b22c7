"""Tests for the Dropout-mask sensitivity screening feature.

Covers the operator contract from the brief:

* numbered built-in catalog selection;
* unified runs / allowed-deviations / seed / batch-cap parameters;
* one row per (sample, run); same weights; dropout-off baseline labels;
* per-(seed, sample, run, layer) masks that are invariant to batch grouping;
* deviation counting against the baseline label;
* early stable/unstable verdicts that exactly match the full-run verdict and
  that judged samples leave later batches;
* reported dispatched-batch counts and per-sample completed run counts;
* simulated batch failure accounting (failed batch not counted, prior
  conclusions retained, pending samples incomplete; retry/continue);
* HTTP contract on the /docs-served routes and aliases.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.data import CLASS_NAMES, X_BATCH, Y_BATCH
from app.main import app
from app.model import LAYER_WIDTHS, init_params
from app.screen import (
    CATALOG_SIZE,
    DROPOUT_OPS,
    VERDICT_PENDING,
    VERDICT_STABLE,
    VERDICT_UNSTABLE,
    RunRow,
    ScreeningConfigError,
    ScreeningJob,
    build_batch_masks,
    catalog,
    forward_logits,
    item_mask_digests,
    screen_mask,
)

client = TestClient(app)

SEED = 20261207
# The headline demo configuration used in README/docs and the Swagger default.
DEMO_BODY = {
    "sample_ids": [1, 10, 13, 16, 24, 30],
    "runs": 20,
    "max_deviations": 2,
    "seed": SEED,
    "batch_size": 4,
}
# Exact measured outcome for DEMO_BODY with the pinned NumPy / model code.
DEMO_EXPECTED = {
    "batches_dispatched": 17,
    "verdicts": {
        1: ("stable", 20, 0, 5),
        10: ("stable", 20, 2, 10),
        13: ("unstable", 8, 3, 12),
        16: ("unstable", 4, 4, 13),
        24: ("unstable", 8, 5, 15),
        30: ("unstable", 8, 5, 17),
    },
    "unstable_ids": [13, 16, 24, 30],
    "stable_ids": [1, 10],
}


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
def test_catalog_lists_all_numbered_builtin_samples():
    cat = catalog()
    assert len(cat) == CATALOG_SIZE == 36
    assert [c["sample_id"] for c in cat] == list(range(36))
    assert [c["sample_no"] for c in cat] == list(range(1, 37))
    for c in cat:
        assert len(c["features"]) == 20
        assert c["dataset_label"] == int(Y_BATCH[c["sample_id"]])
        assert c["dataset_label_name"] == CLASS_NAMES[int(Y_BATCH[c["sample_id"]])]

    r = client.get("/screen/samples")
    assert r.status_code == 200
    payload = r.json()
    assert payload["catalog_size"] == 36
    assert len(payload["samples"]) == 36
    assert payload["class_names"] == list(CLASS_NAMES)


def test_samples_endpoint_points_at_screening_catalog():
    body = client.get("/samples?limit=3").json()
    assert body["screening"]["catalog_endpoint"] == "/screen/samples"
    assert body["screening"]["run_endpoint"] == "/screen/run"
    assert body["screening"]["sample_ids"] == list(range(36))


# ---------------------------------------------------------------------------
# Deterministic per-item masks
# ---------------------------------------------------------------------------
def test_screen_mask_is_keyed_and_shaped_per_layer():
    for op in DROPOUT_OPS:
        m = screen_mask(SEED, 3, 7, op)
        assert m.shape == (LAYER_WIDTHS[op],)
        assert set(np.unique(m)).issubset({0.0, 1.0})
        # Same key -> bit-identical mask.
        assert np.array_equal(m, screen_mask(SEED, 3, 7, op))

    # Key-component sensitivity is checked on a wide shape so that a key change
    # cannot collapse to the same sparse all-keep pattern (possible for a 16-wide
    # p=0.05 layer by chance).  The key tuple feeds the SeedSequence for every
    # layer, including the op index itself.
    wide = (512,)
    base = screen_mask(SEED, 3, 7, 2, shape=wide)
    assert not np.array_equal(base, screen_mask(SEED + 1, 3, 7, 2, shape=wide))
    assert not np.array_equal(base, screen_mask(SEED, 4, 7, 2, shape=wide))
    assert not np.array_equal(base, screen_mask(SEED, 3, 8, 2, shape=wide))
    assert not np.array_equal(base, screen_mask(SEED, 3, 7, 5, shape=wide))
    assert np.array_equal(base, screen_mask(SEED, 3, 7, 2, shape=wide))

    # The four dropout layers of one item get distinct keyed masks/digests.
    digests = item_mask_digests(SEED, 3, 7)
    assert set(digests) == {str(op) for op in DROPOUT_OPS}
    assert len(set(digests.values())) == len(DROPOUT_OPS)


def test_batch_masks_are_independent_of_batch_grouping():
    keys = [(0, 0), (0, 1), (1, 0), (2, 3), (7, 2)]
    # One stacked batch containing all keys.
    full_masks, full_digests = build_batch_masks(SEED, keys)
    for j, (sid, run) in enumerate(keys):
        assert full_digests[j] == item_mask_digests(SEED, sid, run)
        for op in DROPOUT_OPS:
            assert np.array_equal(full_masks[op][j], screen_mask(SEED, sid, run, op))

    # Regroup the same keys into different batches of sizes 2 and 3; the
    # per-row masks/digests must be unchanged ("换批也一样").
    groups = [keys[:2], keys[2:5]]
    for group in groups:
        _, digests = build_batch_masks(SEED, group)
        for j, (sid, run) in enumerate(group):
            assert digests[j] == item_mask_digests(SEED, sid, run)

    # Shuffled order changes row placement but not the keyed mask itself.
    shuffled = [keys[4], keys[0], keys[3]]
    _, shuf_digests = build_batch_masks(SEED, shuffled)
    for j, (sid, run) in enumerate(shuffled):
        assert shuf_digests[j] == item_mask_digests(SEED, sid, run)


# ---------------------------------------------------------------------------
# Baseline labels / shared weights
# ---------------------------------------------------------------------------
def test_baseline_labels_are_dropout_off_with_shared_weights():
    ids = [0, 5, 13, 30]
    job = ScreeningJob(sample_ids=ids, runs=1, max_deviations=0, seed=SEED, batch_size=1)
    params = init_params(SEED)
    logits_off = forward_logits(X_BATCH[ids], params, None)
    expected = [int(v) for v in np.argmax(logits_off, axis=1)]
    assert [job.samples[s].baseline_label for s in ids] == expected
    assert [job.samples[s].baseline_label_name for s in ids] == [
        CLASS_NAMES[v] for v in expected
    ]
    # The campaign keeps one weight set; a second job with the same seed has
    # bit-identical weights and therefore identical baseline labels.
    other = ScreeningJob(sample_ids=ids, runs=3, max_deviations=1, seed=SEED, batch_size=2)
    assert [other.samples[s].baseline_label for s in ids] == expected
    for name in ("W0", "W1", "W2", "W3", "W4", "b0", "b1", "b2", "b3", "b4"):
        assert np.array_equal(job.params[name], other.params[name])


def test_dropout_on_prediction_matches_keyed_masks_forward():
    job = ScreeningJob(sample_ids=[16], runs=4, max_deviations=99, seed=SEED, batch_size=2)
    record = job.dispatch_next_batch()
    assert record is not None and record.status == "ok"
    keys = [(16, r) for r in range(2)]
    masks, _ = build_batch_masks(SEED, keys)
    logits = forward_logits(X_BATCH[[16, 16]], job.params, masks)
    preds = [int(v) for v in np.argmax(logits, axis=1)]
    assert [row.predicted_label for row in record.rows] == preds


# ---------------------------------------------------------------------------
# Verdict rule boundaries
# ---------------------------------------------------------------------------
def test_verdict_rules_boundaries():
    job = ScreeningJob(sample_ids=[0], runs=10, max_deviations=2, seed=SEED, batch_size=1)

    st = job.samples[0]
    # 1 completed run, 0 deviations: worst case 0 + 9 = 9 > 2 -> pending.
    st.rows[0] = RunRow(0, 0, 1, 1, deviation=False, completed=True)
    job._update_verdict(st, 1)
    assert st.verdict == VERDICT_PENDING and st.decided_at_batch is None

    # 8 completed, 0 deviations: 0 + 2 == K -> stable exactly at boundary.
    st2 = job.samples[0]
    for r in range(8):
        st2.rows[r] = RunRow(0, r, r + 1, 5, deviation=False, completed=True)
    job._update_verdict(st2, 5)
    assert st2.verdict == VERDICT_STABLE and st2.decided_at_batch == 5
    assert "even if all 2 remaining" in st2.decision_reason

    # 3 deviations with K=2 -> d > K -> unstable immediately.
    job3 = ScreeningJob(sample_ids=[1], runs=10, max_deviations=2, seed=SEED, batch_size=1)
    st3 = job3.samples[1]
    for r, dev in enumerate([True, False, True, True]):
        st3.rows[r] = RunRow(1, r, r + 1, 3, deviation=dev, completed=True)
    job3._update_verdict(st3, 3)
    assert st3.verdict == VERDICT_UNSTABLE and st3.decided_at_batch == 3
    assert "exceed allowed 2" in st3.decision_reason

    # All R runs done with exactly K deviations -> stable (d + 0 <= K).
    job4 = ScreeningJob(sample_ids=[2], runs=4, max_deviations=2, seed=SEED, batch_size=1)
    st4 = job4.samples[2]
    for r, dev in enumerate([True, True, False, False]):
        st4.rows[r] = RunRow(2, r, r + 1, 4, deviation=dev, completed=True)
    job4._update_verdict(st4, 4)
    assert st4.verdict == VERDICT_STABLE

    # Idempotent: a judged sample never changes verdict / decision batch.
    before = (st3.verdict, st3.decided_at_batch, st3.decision_reason)
    st3.rows[9] = RunRow(1, 9, 10, 9, deviation=False, completed=True)
    job3._update_verdict(st3, 9)
    assert (st3.verdict, st3.decided_at_batch, st3.decision_reason) == before


# ---------------------------------------------------------------------------
# Early verdict equivalence with the full run
# ---------------------------------------------------------------------------
CONFIGS = [
    {"sample_ids": [0, 1, 2, 3], "runs": 8, "max_deviations": 1, "seed": 1, "batch_size": 2},
    DEMO_BODY,
    {"sample_ids": [0, 13, 30], "runs": 10, "max_deviations": 10, "seed": SEED, "batch_size": 2},
    {"sample_ids": [1, 16, 30], "runs": 10, "max_deviations": 0, "seed": SEED, "batch_size": 3},
    {"sample_ids": [5], "runs": 12, "max_deviations": 3, "seed": 42, "batch_size": 3},
    {"sample_ids": [0, 6, 12, 18, 24, 30], "runs": 12, "max_deviations": 1, "seed": SEED, "batch_size": 4},
    {"sample_ids": [35], "runs": 5, "max_deviations": 0, "seed": 7, "batch_size": 1},
]


def _full_run_reference(cfg: dict) -> dict[int, tuple[str, dict[tuple[int, int], bool]]]:
    """Independent all-runs-at-once reference: one big stacked forward per
    sample with the same keyed masks; verdict is the full-run verdict."""
    params = init_params(cfg["seed"])
    ids = cfg["sample_ids"]
    base_logits = forward_logits(X_BATCH[ids], params, None)
    base_labels = {s: int(v) for s, v in zip(ids, np.argmax(base_logits, axis=1))}
    reference: dict[int, tuple[str, dict[tuple[int, int], bool]]] = {}
    for s in ids:
        keys = [(s, r) for r in range(cfg["runs"])]
        masks, _ = build_batch_masks(cfg["seed"], keys)
        logits = forward_logits(np.stack([X_BATCH[s] for _ in keys]), params, masks)
        preds = [int(v) for v in np.argmax(logits, axis=1)]
        dev_map = {(s, r): (preds[r] != base_labels[s]) for r in range(cfg["runs"])}
        d = sum(dev_map.values())
        verdict = VERDICT_UNSTABLE if d > cfg["max_deviations"] else VERDICT_STABLE
        reference[s] = (verdict, dev_map)
    return reference


@pytest.mark.parametrize("cfg", CONFIGS, ids=[f"cfg{i}" for i in range(len(CONFIGS))])
def test_early_verdicts_match_full_run(cfg):
    job = ScreeningJob(**cfg)
    report = job.run_to_completion(stop_on_failure=False)
    assert report["campaign_status"] == "completed"
    assert report["summary"]["pending_sample_ids"] == []

    reference = _full_run_reference(cfg)
    for sample in report["samples"]:
        sid = sample["sample_id"]
        full_verdict, dev_map = reference[sid]
        assert sample["verdict"] == full_verdict, (
            f"sample {sid}: early {sample['verdict']} != full {full_verdict} "
            f"({sample['decision_reason']})"
        )
        # Every run actually executed by the early scheduler must carry the
        # same deviation result as the independent full-run reference.
        for entry in sample["run_results"]:
            if entry["state"] == "completed":
                assert entry["deviation"] == dev_map[(sid, entry["run_index"])]
                assert entry["mask_digests"] == item_mask_digests(
                    cfg["seed"], sid, entry["run_index"]
                )

    # One row per (sample, run), always present.
    assert len(report["rows"]) == len(cfg["sample_ids"]) * cfg["runs"]
    assert len({row["entry_id"] for row in report["rows"]}) == len(report["rows"])


def test_judged_samples_leave_queue_and_counts_are_consistent():
    job = ScreeningJob(**DEMO_BODY)
    report = job.run_to_completion()

    bc = report["batch_counts"]
    assert bc["batches_dispatched"] == len(report["batches"]) == DEMO_EXPECTED["batches_dispatched"]
    assert bc["batches_succeeded"] + bc["batches_failed"] == bc["batches_dispatched"]
    assert bc["counted_batches"] == bc["batches_succeeded"] == 17

    # Item/batch accounting ties out.
    assert report["item_counts"]["completed_runs"] == sum(
        s["completed_runs"] for s in report["samples"]
    )
    assert report["item_counts"]["completed_runs"] == sum(
        b["item_count"] for b in report["batches"] if b["status"] == "ok"
    )
    assert report["item_counts"]["total_items"] == 6 * 20
    assert report["item_counts"]["incomplete_runs"] == 120 - report["item_counts"]["completed_runs"]

    # Expected per-sample completed counts / deviations / verdicts (early exit
    # means completed_runs can be < R for judged samples).
    for sid, (verdict, completed, deviations, at_batch) in DEMO_EXPECTED["verdicts"].items():
        s = next(x for x in report["samples"] if x["sample_id"] == sid)
        assert (s["verdict"], s["completed_runs"], s["deviation_count"], s["decided_at_batch"]) == (
            verdict, completed, deviations, at_batch
        )
        assert 0 <= s["completed_runs"] <= 20
        # Once decided, no rows beyond the decision batch were executed.
        assert all(e["batch_ordinal"] <= at_batch
                   for e in s["run_results"] if e["state"] == "completed")

    assert report["summary"]["unstable_sample_ids"] == DEMO_EXPECTED["unstable_ids"]
    assert report["summary"]["stable_sample_ids"] == DEMO_EXPECTED["stable_ids"]
    assert [r["sample_id"] for r in report["trainer_review"]] == DEMO_EXPECTED["unstable_ids"]
    for review in report["trainer_review"]:
        assert len(review["deviating_runs"]) == review["deviation_count"]


def test_masks_for_shared_items_identical_across_batch_sizes():
    """The same (sample, run) item keeps its mask whether packed B=1 or B=4."""
    def digests_by_entry(batch_size: int) -> dict[str, dict[str, str]]:
        job = ScreeningJob(sample_ids=DEMO_BODY["sample_ids"], runs=DEMO_BODY["runs"],
                           max_deviations=DEMO_BODY["max_deviations"], seed=SEED,
                           batch_size=batch_size)
        report = job.run_to_completion()
        out: dict[str, dict[str, str]] = {}
        for row in report["rows"]:
            if row["state"] == "completed":
                out[row["entry_id"]] = row["mask_digests"]
        return out

    b1 = digests_by_entry(1)
    b4 = digests_by_entry(4)
    shared = set(b1) & set(b4)
    assert shared  # early schedules always execute the first runs of each sample
    for entry_id in shared:
        assert b1[entry_id] == b4[entry_id]


# ---------------------------------------------------------------------------
# One-shot HTTP endpoint
# ---------------------------------------------------------------------------
def test_api_run_demo_matches_measured_campaign():
    r = client.post("/screen/run", json=DEMO_BODY)
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["campaign_status"] == "completed"
    assert {k: rep["params"][k] for k in DEMO_BODY} == DEMO_BODY
    assert rep["params"]["fail_batches"] == []
    assert rep["batch_counts"]["batches_dispatched"] == DEMO_EXPECTED["batches_dispatched"]
    assert rep["summary"]["unstable_sample_ids"] == DEMO_EXPECTED["unstable_ids"]
    assert rep["summary"]["stable_sample_ids"] == DEMO_EXPECTED["stable_ids"]
    # JSON-serializable (TestClient already parsed it) and masks present.
    assert json.dumps(rep)
    first_row = next(row for row in rep["rows"] if row["state"] == "completed")
    assert set(first_row["mask_digests"]) == {str(op) for op in DROPOUT_OPS}


def test_api_run_is_deterministic_across_calls():
    a = client.post("/screen/run", json=DEMO_BODY).json()
    b = client.post("/screen/run", json=DEMO_BODY).json()
    for rep in (a, b):
        rep.pop("job_id", None)
        rep.pop("created_at", None)
        for batch in rep["batches"]:
            batch["elapsed_ms"] = 0.0
    assert a == b


def test_api_run_default_body_and_aliases():
    r = client.post("/screen/run", json={})
    assert r.status_code == 200
    assert r.json()["params"]["sample_ids"] == DEMO_BODY["sample_ids"]
    assert r.json()["params"]["seed"] == SEED

    small = {"sample_ids": [1, 16], "runs": 6, "max_deviations": 1, "seed": 7, "batch_size": 2}
    assert client.post("/screen", json=small).status_code == 200
    assert client.post("/screening/run", json=small).status_code == 200
    # The hidden alias namespace still exposes the catalog.
    assert client.get("/screening/samples").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"sample_ids": []},
        {"sample_ids": [99]},
        {"sample_ids": [-1]},
        {"sample_ids": [1, 1]},
        {"sample_ids": [0], "runs": 0},
        {"sample_ids": [0], "runs": 501},
        {"sample_ids": [0], "batch_size": 0},
        {"sample_ids": [0], "batch_size": 257},
        {"sample_ids": [0], "max_deviations": -1},
        {"sample_ids": [0], "seed": -1},
        {"sample_ids": [0], "fail_batches": [0]},
        {"sample_ids": [0], "fail_batches": [-2]},
    ],
)
def test_api_rejects_invalid_parameters(body):
    assert client.post("/screen/run", json=body).status_code == 422


def test_engine_rejects_invalid_config_directly():
    with pytest.raises(ScreeningConfigError):
        ScreeningJob(sample_ids=[], runs=1, max_deviations=0, seed=0, batch_size=1)
    with pytest.raises(ScreeningConfigError):
        ScreeningJob(sample_ids=[0, 0], runs=1, max_deviations=0, seed=0, batch_size=1)
    with pytest.raises(ScreeningConfigError):
        ScreeningJob(sample_ids=[36], runs=1, max_deviations=0, seed=0, batch_size=1)


# ---------------------------------------------------------------------------
# Simulated batch failure (one-shot halt semantics)
# ---------------------------------------------------------------------------
FAILURE_BODY = {
    "sample_ids": [0, 13, 30],
    "runs": 10,
    "max_deviations": 10,   # K == R: the first 2-run batch already makes s0 stable
    "seed": SEED,
    "batch_size": 2,
    "fail_batches": [2],
}


def test_api_simulated_batch_failure_accounting_and_retained_verdicts():
    r = client.post("/screen/run", json=FAILURE_BODY)
    assert r.status_code == 200, r.text
    rep = r.json()

    assert rep["campaign_status"] == "failed_paused"
    assert rep["batch_counts"] == {
        "batches_dispatched": 2,
        "batches_succeeded": 1,
        "batches_failed": 1,
        "counted_batches": 1,
    }
    ok_batch, failed_batch = rep["batches"]
    assert ok_batch["ordinal"] == 1 and ok_batch["status"] == "ok"
    assert [i["sample_id"] for i in ok_batch["items"]] == [0, 0]
    assert failed_batch["ordinal"] == 2 and failed_batch["status"] == "failed"
    assert failed_batch["reason"] == "simulated_batch_failure"
    assert failed_batch["deviations"] == 0 and failed_batch["rows"] == []
    assert [i["sample_id"] for i in failed_batch["items"]] == [13, 13]

    by_id = {s["sample_id"]: s for s in rep["samples"]}
    # Earlier conclusion retained.
    assert by_id[0]["verdict"] == VERDICT_STABLE
    assert by_id[0]["decided_at_batch"] == 1
    assert by_id[0]["completed_runs"] == 2
    # Failed batch's samples stay incomplete / pending.
    assert by_id[13]["verdict"] == VERDICT_PENDING and by_id[13]["completed_runs"] == 0
    assert by_id[30]["verdict"] == VERDICT_PENDING and by_id[30]["completed_runs"] == 0
    assert rep["summary"]["stable_sample_ids"] == [0]
    assert rep["summary"]["pending_sample_ids"] == [13, 30]
    assert rep["trainer_review"] == []

    # The two rows carried by the failed batch are marked failed_batch and
    # carry no prediction/deviation; all ten rows per sample still exist.
    failed_rows = [row for row in rep["rows"] if row["state"] == "failed_batch"]
    assert {(row["sample_id"], row["run_index"]) for row in failed_rows} == {(13, 0), (13, 1)}
    assert all(row["batch_ordinal"] == 2 and row["predicted_label"] is None
               and row["deviation"] is None for row in failed_rows)
    assert rep["failure_injection"] == {
        "requested_ordinals": [2],
        "triggered_ordinals": [2],
        "untriggered_ordinals": [],
    }


def test_failure_ordinal_beyond_early_completion_is_untriggered():
    body = {"sample_ids": [1], "runs": 2, "max_deviations": 5, "seed": SEED,
            "batch_size": 1, "fail_batches": [5]}
    rep = client.post("/screen/run", json=body).json()
    assert rep["campaign_status"] == "completed"
    assert rep["summary"]["stable_sample_ids"] == [1]
    assert rep["failure_injection"]["triggered_ordinals"] == []
    assert rep["failure_injection"]["untriggered_ordinals"] == [5]
    assert rep["batch_counts"]["batches_failed"] == 0


# ---------------------------------------------------------------------------
# Stateful job workflow from /docs
# ---------------------------------------------------------------------------
def test_stateful_job_dispatch_failure_retry_and_run_matches_clean_campaign():
    params = {k: v for k, v in FAILURE_BODY.items() if k != "fail_batches"}
    created = client.post("/screen/jobs", json=params)
    assert created.status_code == 200
    job = created.json()
    job_id = job["job_id"]
    assert job["campaign_status"] == "ready"
    assert client.get(f"/screen/jobs/{job_id}").status_code == 200

    # Force the next batch to fail: nothing is counted, all samples pending.
    failed = client.post(f"/screen/jobs/{job_id}/dispatch", json={"simulate_failure": True}).json()
    assert failed["campaign_status"] == "failed_paused"
    assert failed["batch_counts"]["batches_dispatched"] == 1
    assert failed["batch_counts"]["batches_succeeded"] == 0
    assert failed["batch_counts"]["batches_failed"] == 1
    assert all(s["verdict"] == VERDICT_PENDING for s in failed["samples"])

    # Retry the same front batch without failure: same item keys, now ok.
    retried = client.post(f"/screen/jobs/{job_id}/dispatch", json={}).json()
    assert retried["batches"][-1]["ordinal"] == 2
    assert retried["batches"][-1]["status"] == "ok"
    assert retried["batches"][-1]["items"] == failed["batches"][0]["items"]
    assert retried["batch_counts"]["counted_batches"] == 1

    # Run the rest to completion.
    final = client.post(f"/screen/jobs/{job_id}/run").json()
    assert final["campaign_status"] == "completed"
    assert final["summary"]["pending_sample_ids"] == []
    assert final["batch_counts"]["batches_failed"] == 1
    assert final["batch_counts"]["batches_succeeded"] == final["batch_counts"]["counted_batches"] == 3

    # The failure+retry schedule reaches exactly the same per-sample outcome as
    # a clean one-shot run with the same parameters.
    clean = client.post("/screen/run", json=params).json()
    stateful_outcome = {
        s["sample_id"]: (s["verdict"], s["completed_runs"], s["deviation_count"])
        for s in final["samples"]
    }
    clean_outcome = {
        s["sample_id"]: (s["verdict"], s["completed_runs"], s["deviation_count"])
        for s in clean["samples"]
    }
    assert stateful_outcome == clean_outcome

    # Job listing and deletion.
    listed = client.get("/screen/jobs").json()["jobs"]
    assert any(j["job_id"] == job_id for j in listed)
    assert client.delete(f"/screen/jobs/{job_id}").status_code == 200
    assert client.get(f"/screen/jobs/{job_id}").status_code == 404
    assert client.delete(f"/screen/jobs/{job_id}").status_code == 404
    assert client.get("/screen/jobs/missing").status_code == 404
    assert client.post("/screen/jobs/missing/dispatch", json={}).status_code == 404
    assert client.post("/screen/jobs/missing/run").status_code == 404


def test_stepwise_b1_masks_match_oneshot_b4_for_shared_items():
    """Drive the whole campaign one batch at a time (B=1) through the API and
    compare keyed mask digests with the B=4 one-shot campaign."""
    params = {k: v for k, v in DEMO_BODY.items()}
    job_id = client.post("/screen/jobs", json={**params, "batch_size": 1}).json()["job_id"]
    digests_b1: dict[str, dict[str, str]] = {}
    for _ in range(200):
        rep = client.post(f"/screen/jobs/{job_id}/dispatch", json={}).json()
        if rep["campaign_status"] == "completed":
            break
    else:  # pragma: no cover
        pytest.fail("B=1 stepwise campaign did not finish in 200 dispatches")
    for row in rep["rows"]:
        if row["state"] == "completed":
            digests_b1[row["entry_id"]] = row["mask_digests"]

    oneshot = client.post("/screen/run", json=DEMO_BODY).json()
    digests_b4 = {row["entry_id"]: row["mask_digests"]
                  for row in oneshot["rows"] if row["state"] == "completed"}
    shared = set(digests_b1) & set(digests_b4)
    assert len(shared) >= 20
    for entry_id in shared:
        assert digests_b1[entry_id] == digests_b4[entry_id]


# ---------------------------------------------------------------------------
# Docs / OpenAPI surface
# ---------------------------------------------------------------------------
def test_docs_and_openapi_expose_screen_routes():
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    for path in ("/screen/samples", "/screen/run", "/screen/jobs",
                 "/screen/jobs/{job_id}/dispatch", "/screen/jobs/{job_id}/run"):
        assert path in spec["paths"], path
    run_ops = spec["paths"]["/screen/run"]["post"]
    assert run_ops["tags"] == ["Dropout 掩码敏感筛查 · Dropout-mask screening"]
