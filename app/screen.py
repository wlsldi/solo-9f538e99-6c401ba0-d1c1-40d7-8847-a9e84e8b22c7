"""Dropout-mask sensitivity screening for the built-in vibration samples.

This module implements the pre-launch screen described by the operator brief:

* The selectable built-in catalog is the same 36 numbered samples served by
  ``GET /samples`` (``app.data.X_BATCH``), ids ``0..35``.
* One **work item** is one ``(sample_id, run_index)`` pair: every sampling
  run of every selected sample occupies its own row.
* The weights are ``init_params(seed)`` -- the identical weight set for the
  dropout-off baseline and for every dropout-on run.
* The baseline label is the argmax of a forward with every Dropout layer
  bypassed (evaluation mode).  A run is a *deviation* when its dropout-on
  argmax label differs from that baseline.
* A dropout mask for layer ``op`` is a pure function of
  ``(seed, sample_id, run_index, op)``.  Batch inference stacks the per-item
  masks row by row, so regrouping the same items into different batches
  (different ``batch_size`` or different early-exit scheduling) reproduces
  every mask bit-for-bit.
* After each successfully computed batch the per-sample verdict is updated:

  - ``unstable`` when observed deviations ``d`` exceed the allowed count
    ``K`` (``d > K``);
  - ``stable`` when even if every remaining run deviates the total stays
    within the allowance (``d + (R - c) <= K`` where ``c`` is the number of
    completed runs);
  - otherwise ``pending``.

  Judged samples are purged from the scheduling queue and leave later
  batches.  Both early rules are exact lower/upper bounds on the full-run
  count, so an early verdict is always identical to the verdict obtained by
  running all ``R`` runs.
* A simulated batch failure records a ``failed`` ledger entry but performs no
  inference, counts no runs and changes no sample state; the batch's items
  stay pending and earlier verdicts are retained.

The engine is framework-free (NumPy only) so the same code drives the HTTP
API and the pytest suite.
"""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .data import CLASS_NAMES, X_BATCH, Y_BATCH
from .model import (
    DROPOUT_P,
    LAYER_WIDTHS,
    N_OPS,
    OP_KINDS,
    OP_PARAM_NAMES,
    RESIDUAL_OPS,
    init_params,
)

# ---------------------------------------------------------------------------
# Constants / validation bounds
# ---------------------------------------------------------------------------
CATALOG_SIZE = int(X_BATCH.shape[0])          # 36 numbered built-in samples
FEATURE_DIM = int(X_BATCH.shape[1])
DROPOUT_OPS: tuple[int, ...] = tuple(sorted(DROPOUT_P))  # (2, 5, 7, 12)

MIN_RUNS = 1
MAX_RUNS = 500
MIN_BATCH_SIZE = 1
MAX_BATCH_SIZE = 256
MAX_ALLOWED_DEVIATIONS = 500
MAX_SEED = 2**31 - 1

# Salted into the screening mask SeedSequence so screening masks live in a
# distinct key space from the retention-lab masks (which key on seed+op only).
MASK_KEY_SALT = 0x5C4E

VERDICT_STABLE = "stable"
VERDICT_UNSTABLE = "unstable"
VERDICT_PENDING = "pending"
VALID_VERDICTS = (VERDICT_STABLE, VERDICT_UNSTABLE, VERDICT_PENDING)

CAMPAIGN_READY = "ready"
CAMPAIGN_RUNNING = "running"
CAMPAIGN_COMPLETED = "completed"
CAMPAIGN_FAILED_PAUSED = "failed_paused"

BATCH_OK = "ok"
BATCH_FAILED = "failed"
FAILURE_REASON_SIMULATED = "simulated_batch_failure"


class ScreeningConfigError(ValueError):
    """Raised when a screening request violates the parameter contract."""


# ---------------------------------------------------------------------------
# Deterministic, per-item dropout masks
# ---------------------------------------------------------------------------
def screen_mask(
    seed: int,
    sample_id: int,
    run_index: int,
    op_index: int,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Return the float64 keep-mask for one item/layer.

    The mask is determined solely by ``(seed, sample_id, run_index, op)``;
    it never depends on the batch the item happens to be grouped into.  The
    default shape is the layer width; ``shape`` is exposed for keying tests
    and would not be used by the campaign itself.
    """
    if shape is None:
        shape = (int(LAYER_WIDTHS[op_index]),)
    else:
        shape = tuple(int(dim) for dim in shape)
    ss = np.random.SeedSequence(
        [int(seed), MASK_KEY_SALT, int(sample_id), int(run_index), int(op_index)]
    )
    rng = np.random.default_rng(ss)
    keep = rng.random(shape) >= float(DROPOUT_P[op_index])
    return keep.astype(np.float64)


def digest_array(array: np.ndarray) -> str:
    """SHA-256 of the contiguous float64 bytes of a mask/array."""
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=np.float64).tobytes()
    ).hexdigest()


def item_mask_digests(seed: int, sample_id: int, run_index: int) -> dict[str, str]:
    """Per-layer SHA-256 digests for one ``(sample, run)`` item."""
    return {
        str(op): digest_array(screen_mask(seed, sample_id, run_index, op))
        for op in DROPOUT_OPS
    }


def build_batch_masks(
    seed: int, keys: list[tuple[int, int]]
) -> tuple[dict[int, np.ndarray], list[dict[str, str]]]:
    """Build stacked ``(B, width)`` masks for a batch of item keys.

    Each row is generated from that row's own ``(seed, sample, run, op)`` key
    and rows are stacked -- never generated from one batch-level RNG, which
    would make masks depend on batch composition.  Also returns per-row
    per-layer digests computed from the exact stacked rows used in inference.
    """
    batch_masks: dict[int, np.ndarray] = {}
    for op in DROPOUT_OPS:
        width = int(LAYER_WIDTHS[op])
        rows = np.empty((len(keys), width), dtype=np.float64)
        for j, (sample_id, run_index) in enumerate(keys):
            rows[j] = screen_mask(seed, sample_id, run_index, op)
        batch_masks[op] = rows

    digests = [
        {str(op): digest_array(batch_masks[op][j]) for op in DROPOUT_OPS}
        for j in range(len(keys))
    ]
    return batch_masks, digests


# ---------------------------------------------------------------------------
# Shared-weight forward (dropout off for the baseline, keyed masks on for runs)
# ---------------------------------------------------------------------------
def forward_logits(
    x: np.ndarray,
    params: dict[str, np.ndarray],
    masks: dict[int, np.ndarray] | None,
) -> np.ndarray:
    """Run the residual+dropout MLP and return logits ``(B, 3)``.

    ``masks is None`` selects evaluation mode: dropout layers are identity and
    the baseline labels are therefore deterministic.  When masks are given
    they are the per-row keep masks for the four dropout ops and inverted
    dropout scaling ``1/(1-p)`` is applied exactly as in ``app.model``.
    """
    acts: dict[int, np.ndarray] = {-1: np.asarray(x, dtype=np.float64)}
    for i in range(N_OPS):
        kind = OP_KINDS[i]
        prev = acts[i - 1]
        if kind == "linear":
            wn, bn = OP_PARAM_NAMES[i]
            y = prev @ params[wn] + params[bn]
        elif kind == "relu":
            y = np.maximum(prev, 0.0)
        elif kind == "dropout":
            if masks is None:
                y = prev  # dropout disabled -> identity
            else:
                scale = 1.0 / (1.0 - float(DROPOUT_P[i]))
                y = prev * masks[i] * scale
        elif kind == "add":
            y = prev + acts[RESIDUAL_OPS[i]]
        else:  # pragma: no cover - topology is fixed
            raise ScreeningConfigError(f"unknown op kind {kind!r}")
        acts[i] = y
    return acts[N_OPS - 1]


def catalog() -> list[dict[str, Any]]:
    """The numbered built-in vibration sample catalog (36 entries)."""
    return [
        {
            "sample_id": sid,
            "sample_no": sid + 1,
            "dataset_label": int(Y_BATCH[sid]),
            "dataset_label_name": CLASS_NAMES[int(Y_BATCH[sid])],
            "features": X_BATCH[sid].round(6).tolist(),
        }
        for sid in range(CATALOG_SIZE)
    ]


# ---------------------------------------------------------------------------
# State records
# ---------------------------------------------------------------------------
@dataclass
class RunRow:
    """One (sample, run) entry -- the screen's atomic review row."""

    sample_id: int
    run_index: int
    run_no: int
    batch_ordinal: int | None
    predicted_label: int | None = None
    predicted_label_name: str | None = None
    deviation: bool | None = None
    mask_digests: dict[str, str] = field(default_factory=dict)
    completed: bool = False


@dataclass
class BatchRecord:
    ordinal: int
    status: str
    item_count: int
    items: list[dict[str, int]]
    deviations: int
    reason: str | None
    elapsed_ms: float
    rows: list[RunRow] = field(default_factory=list)


@dataclass
class SampleScreen:
    sample_id: int
    baseline_label: int
    baseline_label_name: str
    dataset_label: int
    dataset_label_name: str
    runs: int
    allowed_deviations: int
    rows: dict[int, RunRow] = field(default_factory=dict)
    verdict: str = VERDICT_PENDING
    decided_at_batch: int | None = None
    decision_reason: str | None = None

    @property
    def completed_runs(self) -> int:
        return len(self.rows)

    @property
    def deviation_count(self) -> int:
        return sum(1 for row in self.rows.values() if row.deviation)


# ---------------------------------------------------------------------------
# Campaign / job
# ---------------------------------------------------------------------------
class ScreeningJob:
    """A single screening campaign with its scheduling state and ledger."""

    def __init__(
        self,
        *,
        sample_ids: Iterable[int],
        runs: int,
        max_deviations: int,
        seed: int,
        batch_size: int,
        fail_batches: Iterable[int] | None = None,
        job_id: str | None = None,
    ) -> None:
        ids = [int(i) for i in sample_ids]
        self._validate_config(ids, runs, max_deviations, seed, batch_size, fail_batches)

        self.job_id = job_id or f"scr-{uuid.uuid4().hex[:12]}"
        self.created_at = time.time()
        self.sample_ids = ids
        self.runs = int(runs)
        self.max_deviations = int(max_deviations)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.fail_batches = {int(n) for n in (fail_batches or [])}

        # One weight set for the whole campaign: baseline + every run.
        self.params = init_params(self.seed)

        # Dropout-off baseline labels for every selected sample in id order.
        selected_x = np.stack([X_BATCH[sid] for sid in ids], axis=0)
        baseline_logits = forward_logits(selected_x, self.params, None)
        baseline_pred = np.argmax(baseline_logits, axis=1)
        self._baseline_logits_by_id: dict[int, list[float]] = {
            sid: [float(v) for v in baseline_logits[j]] for j, sid in enumerate(ids)
        }

        self.samples: dict[int, SampleScreen] = {}
        for j, sid in enumerate(ids):
            base_label = int(baseline_pred[j])
            self.samples[sid] = SampleScreen(
                sample_id=sid,
                baseline_label=base_label,
                baseline_label_name=CLASS_NAMES[base_label],
                dataset_label=int(Y_BATCH[sid]),
                dataset_label_name=CLASS_NAMES[int(Y_BATCH[sid])],
                runs=self.runs,
                allowed_deviations=self.max_deviations,
            )

        # Canonical work queue: sample order as requested, runs 0..R-1.
        self.queue: list[tuple[int, int]] = [
            (sid, r) for sid in ids for r in range(self.runs)
        ]
        self.ledger: list[BatchRecord] = []

    # -- validation ---------------------------------------------------------
    @staticmethod
    def _validate_config(
        ids: list[int],
        runs: int,
        max_deviations: int,
        seed: int,
        batch_size: int,
        fail_batches: Iterable[int] | None,
    ) -> None:
        if not ids:
            raise ScreeningConfigError("sample_ids must select at least one built-in sample")
        if len(set(ids)) != len(ids):
            raise ScreeningConfigError("sample_ids must be unique; each sample is selected once")
        bad = [sid for sid in ids if not (0 <= sid < CATALOG_SIZE)]
        if bad:
            raise ScreeningConfigError(
                f"sample_id values must be in [0, {CATALOG_SIZE - 1}]; got {sorted(set(bad))}"
            )
        if not (MIN_RUNS <= int(runs) <= MAX_RUNS):
            raise ScreeningConfigError(f"runs must be in [{MIN_RUNS}, {MAX_RUNS}]")
        if not (0 <= int(max_deviations) <= MAX_ALLOWED_DEVIATIONS):
            raise ScreeningConfigError(
                f"max_deviations must be in [0, {MAX_ALLOWED_DEVIATIONS}]"
            )
        if not (0 <= int(seed) <= MAX_SEED):
            raise ScreeningConfigError(f"seed must be in [0, {MAX_SEED}]")
        if not (MIN_BATCH_SIZE <= int(batch_size) <= MAX_BATCH_SIZE):
            raise ScreeningConfigError(
                f"batch_size must be in [{MIN_BATCH_SIZE}, {MAX_BATCH_SIZE}]"
            )
        for n in fail_batches or []:
            if int(n) < 1:
                raise ScreeningConfigError("fail_batches ordinals are 1-based and must be >= 1")

    # -- verdict rules ------------------------------------------------------
    def _update_verdict(self, st: SampleScreen, ordinal: int) -> None:
        if st.verdict != VERDICT_PENDING:
            return  # judged samples never re-enter the queue
        c = st.completed_runs
        d = st.deviation_count
        k = st.allowed_deviations
        r_total = st.runs
        if d > k:
            st.verdict = VERDICT_UNSTABLE
            st.decided_at_batch = ordinal
            st.decision_reason = (
                f"deviations {d} exceed allowed {k} after {c}/{r_total} completed "
                f"runs (batch #{ordinal}); sample exits later batches"
            )
        elif d + (r_total - c) <= k:
            st.verdict = VERDICT_STABLE
            st.decided_at_batch = ordinal
            st.decision_reason = (
                f"{d} deviation(s) in {c}/{r_total} completed runs; even if all "
                f"{r_total - c} remaining run(s) deviate the total would be "
                f"{d + (r_total - c)} <= allowed {k}; sample exits later batches"
            )

    # -- scheduling ---------------------------------------------------------
    def _purge_judged(self) -> None:
        """Judged samples leave subsequent batches."""
        self.queue = [
            key for key in self.queue
            if self.samples[key[0]].verdict == VERDICT_PENDING
        ]

    def dispatch_next_batch(
        self, simulate_failure: bool = False
    ) -> BatchRecord | None:
        """Dispatch exactly one sampling batch.

        Returns ``None`` when no pending work remains (campaign finished).
        A simulated failure appends a failed ledger record and changes no
        sample state; the batch's keys stay at the front of the queue so a
        later dispatch retries them with identical per-item masks.
        """
        self._purge_judged()
        if not self.queue:
            return None

        keys = self.queue[: self.batch_size]
        ordinal = len(self.ledger) + 1
        started = time.perf_counter()

        if simulate_failure or ordinal in self.fail_batches:
            record = BatchRecord(
                ordinal=ordinal,
                status=BATCH_FAILED,
                item_count=len(keys),
                items=[
                    {"sample_id": sid, "run_index": r, "run_no": r + 1}
                    for sid, r in keys
                ],
                deviations=0,
                reason=FAILURE_REASON_SIMULATED,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
            self.ledger.append(record)
            return record

        masks, digests = build_batch_masks(self.seed, keys)
        x = np.stack([X_BATCH[sid] for sid, _ in keys], axis=0)
        logits = forward_logits(x, self.params, masks)
        predictions = [int(v) for v in np.argmax(logits, axis=1)]

        record = BatchRecord(
            ordinal=ordinal,
            status=BATCH_OK,
            item_count=len(keys),
            items=[
                {"sample_id": sid, "run_index": r, "run_no": r + 1}
                for sid, r in keys
            ],
            deviations=0,
            reason=None,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

        consumed = set(keys)
        touched: set[int] = set()
        for j, ((sid, run_index), predicted) in enumerate(zip(keys, predictions)):
            st = self.samples[sid]
            deviated = predicted != st.baseline_label
            row = RunRow(
                sample_id=sid,
                run_index=run_index,
                run_no=run_index + 1,
                batch_ordinal=ordinal,
                predicted_label=predicted,
                predicted_label_name=CLASS_NAMES[predicted],
                deviation=deviated,
                mask_digests=digests[j],
                completed=True,
            )
            st.rows[run_index] = row
            record.rows.append(row)
            record.deviations += int(deviated)
            touched.add(sid)

        self.ledger.append(record)
        self.queue = [key for key in self.queue if key not in consumed]

        for sid in touched:
            self._update_verdict(self.samples[sid], ordinal)
        return record

    def run_to_completion(self, stop_on_failure: bool = True) -> dict[str, Any]:
        """Drive dispatches until every sample is judged or work is exhausted.

        With ``stop_on_failure=True`` (the one-shot ``/screen/run`` path with
        ``fail_batches``), the first injected failure halts the campaign and
        the report shows the retained conclusions plus incomplete samples.
        With ``False`` (the stateful ``/jobs/{id}/run`` path, no injections),
        every remaining batch is dispatched.
        """
        while True:
            record = self.dispatch_next_batch()
            if record is None:
                break
            if record.status == BATCH_FAILED and stop_on_failure:
                break
        return self.to_report()

    # -- reporting -----------------------------------------------------------
    def _failed_batch_ordinals(self) -> dict[tuple[int, int], int]:
        mapping: dict[tuple[int, int], int] = {}
        for batch in self.ledger:
            if batch.status == BATCH_FAILED:
                for item in batch.items:
                    mapping[(item["sample_id"], item["run_index"])] = batch.ordinal
        return mapping

    def campaign_status(self) -> str:
        if not self.ledger:
            return CAMPAIGN_READY
        if all(st.verdict != VERDICT_PENDING for st in self.samples.values()):
            return CAMPAIGN_COMPLETED
        if self.ledger[-1].status == BATCH_FAILED:
            return CAMPAIGN_FAILED_PAUSED
        return CAMPAIGN_RUNNING

    def to_report(self) -> dict[str, Any]:
        failed_ordinals = self._failed_batch_ordinals()
        sample_reports: list[dict[str, Any]] = []
        flat_rows: list[dict[str, Any]] = []
        total_completed = 0
        total_deviations = 0

        for sid in self.sample_ids:
            st = self.samples[sid]
            completed = st.completed_runs
            deviations = st.deviation_count
            total_completed += completed
            total_deviations += deviations

            run_entries: list[dict[str, Any]] = []
            for r in range(self.runs):
                row = st.rows.get(r)
                if row is not None:
                    entry = {
                        "entry_id": f"s{sid}-r{r}",
                        "sample_id": sid,
                        "sample_no": sid + 1,
                        "run_index": r,
                        "run_no": r + 1,
                        "state": "completed",
                        "batch_ordinal": row.batch_ordinal,
                        "baseline_label": st.baseline_label,
                        "baseline_label_name": st.baseline_label_name,
                        "predicted_label": row.predicted_label,
                        "predicted_label_name": row.predicted_label_name,
                        "deviation": row.deviation,
                        "mask_digests": row.mask_digests,
                    }
                else:
                    failed_at = failed_ordinals.get((sid, r))
                    entry = {
                        "entry_id": f"s{sid}-r{r}",
                        "sample_id": sid,
                        "sample_no": sid + 1,
                        "run_index": r,
                        "run_no": r + 1,
                        "state": "failed_batch" if failed_at is not None else "not_dispatched",
                        "batch_ordinal": failed_at,
                        "baseline_label": st.baseline_label,
                        "baseline_label_name": st.baseline_label_name,
                        "predicted_label": None,
                        "predicted_label_name": None,
                        "deviation": None,
                        "mask_digests": {},
                    }
                run_entries.append(entry)
                flat_rows.append(entry)

            sample_reports.append(
                {
                    "sample_id": sid,
                    "sample_no": sid + 1,
                    "dataset_label": st.dataset_label,
                    "dataset_label_name": st.dataset_label_name,
                    "baseline_label": st.baseline_label,
                    "baseline_label_name": st.baseline_label_name,
                    "baseline_logits": self._baseline_logits_by_id[sid],
                    "total_runs": self.runs,
                    "completed_runs": completed,
                    "incomplete_runs": self.runs - completed,
                    "deviation_count": deviations,
                    "allowed_deviations": self.max_deviations,
                    "verdict": st.verdict,
                    "verdict_label": {
                        VERDICT_STABLE: "稳定",
                        VERDICT_UNSTABLE: "不稳定",
                        VERDICT_PENDING: "未完成/待判",
                    }[st.verdict],
                    "decided_at_batch": st.decided_at_batch,
                    "decision_reason": st.decision_reason,
                    "run_results": run_entries,
                }
            )

        batch_reports = [
            {
                "ordinal": b.ordinal,
                "status": b.status,
                "item_count": b.item_count,
                "items": b.items,
                "deviations": b.deviations,
                "reason": b.reason,
                "elapsed_ms": round(b.elapsed_ms, 3),
                "rows": [
                    {
                        "sample_id": row.sample_id,
                        "run_index": row.run_index,
                        "run_no": row.run_no,
                        "predicted_label": row.predicted_label,
                        "predicted_label_name": row.predicted_label_name,
                        "deviation": row.deviation,
                        "mask_digests": row.mask_digests,
                    }
                    for row in b.rows
                ],
            }
            for b in self.ledger
        ]

        dispatched = len(self.ledger)
        failed_batches = sum(1 for b in self.ledger if b.status == BATCH_FAILED)
        succeeded_batches = dispatched - failed_batches
        unstable_ids = [s["sample_id"] for s in sample_reports if s["verdict"] == VERDICT_UNSTABLE]
        stable_ids = [s["sample_id"] for s in sample_reports if s["verdict"] == VERDICT_STABLE]
        pending_ids = [s["sample_id"] for s in sample_reports if s["verdict"] == VERDICT_PENDING]
        triggered = sorted(
            b.ordinal for b in self.ledger if b.status == BATCH_FAILED
            and b.reason == FAILURE_REASON_SIMULATED
        )
        untriggered = sorted(n for n in self.fail_batches if n not in set(triggered))

        trainer_review = [
            {
                "sample_id": s["sample_id"],
                "sample_no": s["sample_no"],
                "baseline_label": s["baseline_label_name"],
                "dataset_label": s["dataset_label_name"],
                "deviation_count": s["deviation_count"],
                "allowed_deviations": s["allowed_deviations"],
                "completed_runs": s["completed_runs"],
                "total_runs": s["total_runs"],
                "decided_at_batch": s["decided_at_batch"],
                "decision_reason": s["decision_reason"],
                "deviating_runs": [
                    {
                        "run_index": e["run_index"],
                        "run_no": e["run_no"],
                        "batch_ordinal": e["batch_ordinal"],
                        "predicted_label": e["predicted_label_name"],
                        "mask_digests": e["mask_digests"],
                    }
                    for e in s["run_results"]
                    if e["deviation"] is True
                ],
            }
            for s in sample_reports
            if s["verdict"] == VERDICT_UNSTABLE
        ]

        return {
            "job_id": self.job_id,
            "created_at": self.created_at,
            "campaign_status": self.campaign_status(),
            "params": {
                "sample_ids": list(self.sample_ids),
                "runs": self.runs,
                "max_deviations": self.max_deviations,
                "seed": self.seed,
                "batch_size": self.batch_size,
                "fail_batches": sorted(self.fail_batches),
            },
            "model": {
                "weights": "init_params(seed) — identical weights for baseline and all runs",
                "dropout_p_by_op": {str(op): float(DROPOUT_P[op]) for op in DROPOUT_OPS},
                "mask_key": "SeedSequence([seed, salt, sample_id, run_index, op])",
                "catalog_size": CATALOG_SIZE,
                "feature_dim": FEATURE_DIM,
                "class_names": list(CLASS_NAMES),
            },
            "baseline": [
                {
                    "sample_id": s["sample_id"],
                    "sample_no": s["sample_no"],
                    "baseline_label": s["baseline_label"],
                    "baseline_label_name": s["baseline_label_name"],
                    "dataset_label": s["dataset_label"],
                    "dataset_label_name": s["dataset_label_name"],
                    "logits": s["baseline_logits"],
                }
                for s in sample_reports
            ],
            "batch_counts": {
                # Every dispatch attempt actually sent, including failed ones.
                "batches_dispatched": dispatched,
                # Successful (counted) batches; a failed batch is not counted.
                "batches_succeeded": succeeded_batches,
                "batches_failed": failed_batches,
                "counted_batches": succeeded_batches,
            },
            "item_counts": {
                "total_items": len(self.sample_ids) * self.runs,
                "completed_runs": total_completed,
                "incomplete_runs": len(self.sample_ids) * self.runs - total_completed,
                "total_deviations": total_deviations,
            },
            "batches": batch_reports,
            "rows": flat_rows,
            "samples": sample_reports,
            "summary": {
                "selected_samples": len(self.sample_ids),
                "unstable_sample_ids": unstable_ids,
                "stable_sample_ids": stable_ids,
                "pending_sample_ids": pending_ids,
                "unstable_count": len(unstable_ids),
                "stable_count": len(stable_ids),
                "pending_count": len(pending_ids),
            },
            "trainer_review": trainer_review,
            "failure_injection": {
                "requested_ordinals": sorted(self.fail_batches),
                "triggered_ordinals": triggered,
                "untriggered_ordinals": untriggered,
            },
        }


# ---------------------------------------------------------------------------
# In-process job registry (single API container; ephemeral campaign state)
# ---------------------------------------------------------------------------
JOBS: dict[str, ScreeningJob] = {}
JOBS_LOCK = threading.Lock()


def register_job(job: ScreeningJob) -> ScreeningJob:
    with JOBS_LOCK:
        JOBS[job.job_id] = job
    return job


def get_job(job_id: str) -> ScreeningJob | None:
    with JOBS_LOCK:
        return JOBS.get(job_id)


def list_jobs() -> list[dict[str, Any]]:
    with JOBS_LOCK:
        jobs = list(JOBS.values())
    out = []
    for job in reversed(jobs):  # newest first
        report_status = job.campaign_status()
        out.append(
            {
                "job_id": job.job_id,
                "created_at": job.created_at,
                "sample_ids": list(job.sample_ids),
                "runs": job.runs,
                "max_deviations": job.max_deviations,
                "seed": job.seed,
                "batch_size": job.batch_size,
                "campaign_status": report_status,
                "batches_dispatched": len(job.ledger),
                "samples_verdict": {
                    sid: st.verdict for sid, st in job.samples.items()
                },
            }
        )
    return out
