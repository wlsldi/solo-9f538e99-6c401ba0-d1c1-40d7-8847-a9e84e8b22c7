# Vibration QC Lab — Retention & Dropout Sensitivity

Before fine-tuning a vibration-quality classifier, this service provides two
deterministic workbenches on the same small residual+dropout MLP and the same
synthesised vibration samples:

1. **Activation-retention lab** — tests which activation-retention
   (gradient-checkpointing) schemes can run the backward pass inside a fixed
   byte budget.  Each scheme runs on the **same weights and the same seed** as
   a full-retention baseline, and reports peak resident bytes, extra forward
   layer calls and the maximum gradient difference vs the baseline.
2. **Dropout-mask sensitivity screen** (the pre-launch trainer screen) — picks
   the built-in samples that flip their label under repeated Dropout masks,
   with sequential early stable/unstable verdicts, exact per-`(seed, sample,
   run, layer)` masks that are invariant to batch regrouping, batch accounting
   and simulated batch failures.  Operated from the interactive **`/docs`**
   UI; the full operator runbook is [`docs/SCREENING.md`](docs/SCREENING.md).

A retention scheme that exceeds the budget is stopped at the offending
allocation; every other scheme in the same request still runs.

## Stack

FastAPI + NumPy, no external data (vibration samples are synthesised). Docker
Compose starts the API and, under a profile, the test suite.

```
app/data.py          synthesised 3-class vibration samples + FFT/statistical features
app/model.py         explicit per-op forward/backward ops; residual add + dropout
app/runner.py        retention-plan simulator, exact byte accounting, replay
app/screen.py        Dropout sensitivity engine: keyed masks, batched runs,
                     sequential stable/unstable verdicts, batch/failure ledger
app/screen_routes.py FastAPI router for /screen/* (also mounted at /screening)
app/main.py          FastAPI app (/docs, /topology, /samples, /submit, /screen/*)
tests/               pytest suite: retention checks (28) + screening (37)
docs/SCREENING.md    Chinese operator runbook for the /docs screening workflow
```

## Model

Input: 36 samples × 20 features (log-band energies of the FFT + RMS/crest/
kurtosis of a 500-sample window at 1 kHz). Classes: normal, imbalance,
looseness. The network is a small MLP with two residual skips and dropout:

| op | kind | out width | bytes (float64, batch 36) |
|---:|---|---:|---:|
| -1 | batch input | 20 | 5,760 |
| 0 | Linear 20→32 | 32 | 9,216 |
| 1 | ReLU | 32 | 9,216 |
| 2 | Dropout 0.10 | 32 | 9,216 (+9,216 mask) |
| 3 | Linear 32→32 | 32 | 9,216 |
| 4 | ReLU | 32 | 9,216 |
| 5 | Dropout 0.10 | 32 | 9,216 (+9,216 mask) |
| 6 | Linear 32→32 | 32 | 9,216 |
| 7 | Dropout 0.10 | 32 | 9,216 (+9,216 mask) |
| 8 | **Add** (reads op 2) | 32 | 9,216 |
| 9 | ReLU | 32 | 9,216 |
| 10 | Linear 32→16 | 16 | 4,608 |
| 11 | ReLU | 16 | 4,608 |
| 12 | Dropout 0.05 | 16 | 4,608 (+4,608 mask) |
| 13 | Linear 16→3 | 3 | 864 |

Cross-entropy loss; parameters are a pure function of the seed, and every
dropout mask is `mask(seed, op)`, so replay can recreate the first-pass mask
without storing it.

## API

Interactive docs at **`/docs`** (OpenAPI at `/openapi.json`).

* `GET /healthz` – liveness.
* `GET /topology` – op table, per-layer byte sizes, default budget, and
  `budget_hint.full_retention_peak_bytes`.
* `GET /samples?limit=N` – feature preview from the built-in dataset.
* `POST /submit` – the experiment. Body:

```json
{
  "budget_bytes": 95000,
  "seed": 20261206,
  "schemes": [
    {"name": "sqrt4", "retained_ops": [2, 5, 8, 11]},
    {"name": "root-only", "retained_ops": []}
  ]
}
```

`retained_ops` lists the op indices (table above; `-1` = batch input) whose
activations the scheme keeps from the first forward pass. Ops `-1`, the logits
(13) and the residual source (2) are always resident and are charged even if
not listed; the response reports any such op in
`implicit_residual_retained_ops`.

The response contains the baseline (peak, loss, gradient norm) plus one result
per scheme. An `ok` result has `gradient_check` (max abs/rel diff, `allclose`),
`mask_replay` (which masks were regenerated and whether their SHA-256 digests
match the first pass), and `extra_forward_layer_calls`. A stopped result has
`failure` with `reason`, `phase`, `op_index`, `attempted_bytes`, and
`over_by_bytes`.

## Dropout-mask sensitivity screen (`/docs` → “Dropout 掩码敏感筛查”)

Before release, the service screens the **36 numbered built-in samples**
(`GET /screen/samples`, ids `0..35`, the same `X_BATCH` used above) for label
flips caused by Dropout masks, and hands the unstable ones to trainers.

### Contract

Set once per campaign: `sample_ids` (numbers), `runs` `R` (sampling runs per
sample), `max_deviations` `K` (allowed flips), `seed`, `batch_size` `B` (max
`(sample, run)` entries per batch). Every `(sample_id, run_index)` is one row
(`rows[]`, `entry_id="s<id>-r<run>"`).

1. **Baseline**: the shared weights `init_params(seed)` with every Dropout
   layer bypassed (eval identity) give the deterministic baseline label per
   sample.
2. **Runs**: Dropout-on batched inference over `(sample, run)` items; a row
   is a deviation when its argmax label differs from the baseline.
3. **Mask keying**: layer `op`'s keep-mask is
   `SeedSequence([seed, salt, sample_id, run_index, op])`; per-row masks are
   generated separately and stacked into the batch, so the same item has the
   same mask (and SHA-256 digest) in any batch, with any `B` or scheduling.
4. **Sequential verdicts after each batch**: `d > K` → `unstable`;
   `d + (R - c) <= K` (even all remaining runs deviating stays within `K`) →
   `stable`; else `pending`. Judged samples leave the queue and skip later
   batches. Both rules are exact bounds on the full-run count, so early
   verdicts equal the verdicts from running all `R` runs (asserted by
   `tests/test_screen.py` across seven configurations).
5. **Counts**: `batch_counts.batches_dispatched` is every dispatch actually
   sent (failed attempts included); `batches_succeeded` / `counted_batches`
   exclude failed batches; `samples[].completed_runs` is each sample's actual
   completed run count (can be `< R` after an early verdict).
6. **Batch failure simulation**: `POST /screen/run` accepts `fail_batches`
   (1-based dispatch ordinals); the campaign halts at the first targeted batch —
   it is recorded `failed` with no inference/counts, earlier verdicts are
   retained and the affected rows are `state="failed_batch"` while their
   samples stay `pending`. The stateful job API supports the same flow
   interactively: `POST /screen/jobs` → `POST /screen/jobs/{id}/dispatch`
   (body `{"simulate_failure": true}`) → `GET /screen/jobs/{id}` → dispatch
   again to retry the same front batch → `POST /screen/jobs/{id}/run`.

Endpoints (all documented in `/docs`):

* `GET /screen/samples` – numbered catalog (id, 1-based `sample_no`, dataset
  class, 20 features).
* `POST /screen/run` – one-shot campaign with the unified body; `POST /screen`
  and the hidden `/screening/run` namespace are aliases; an empty body uses the
  verified demo defaults.
* `POST /screen/jobs`, `GET /screen/jobs`, `GET /screen/jobs/{id}`,
  `POST /screen/jobs/{id}/dispatch`, `POST /screen/jobs/{id}/run`,
  `DELETE /screen/jobs/{id}` – in-memory stepwise campaigns.

The report returns the batch ledger (with per-row predictions and mask
digests), the flat per-run `rows`, per-sample verdicts/reasons/counts,
`summary.unstable_sample_ids`, and `trainer_review` (the hand-off list with
each deviating run). A Chinese click-by-click runbook with captured output is
[`docs/SCREENING.md`](docs/SCREENING.md).

### Measured screening results (seed 20261207, pinned deps, real HTTP)

Demo body `sample_ids=[1,10,13,16,24,30], R=20, K=2, B=4`: 120 items, **68 runs
actually completed in 17 dispatched batches** (each 4-item batch ≈ 0.9 ms);
verdicts are **unstable `[13, 16, 24, 30]`** (trainer review) and
**stable `[1, 10]`** (sample 10 ends with exactly 2 deviations = K after all
20 runs). Early decisions: #1 stable at batch 5 (20/20, 0 flips), #10 stable
at batch 10 (20/20, 2), #13 unstable at batch 12 (8 runs, 3 flips), #16 at
batch 13 (4 runs, 4 flips — the first batch flipped all four), #24 at batch 15
(8 runs, 5), #30 at batch 17 (8 runs, 5). With `B=8` the same parameters send
**9 batches** and return identical verdicts.

Failure trial `[0,13,30], R=10, K=10, B=2, fail_batches=[2]`: batch 1 succeeds
and makes sample 0 stable immediately (`0 + 8 ≤ 10`); batch 2 (sample 13's
first two runs) is simulated failed → `failed_paused`, counts
`dispatched=2 / succeeded=1 / failed=1 / counted=1`, sample 0's stable verdict
retained, samples 13/30 `pending` with 0 completed runs and the two failed rows
marked `failed_batch`. In the stateful API, forcing batch 1 to fail then
retrying it and running the rest ends `completed` with
`dispatched=4 / succeeded=3 / failed=1` and per-sample outcomes identical to a
clean failure-free run (covered by tests).

Because the weights are an untrained deterministic function of the seed, these
numbers measure mask sensitivity only — not classification accuracy.

## Byte accounting (the important part)

Shared budget: `POST` applies **one `budget_bytes` to every scheme** (default
`95 000`). Rules, applied identically to schemes and to the baseline:

1. Resident = float64 activation buffers + dropout masks live at the same time.
   Input (5,760), logits (864) and the logits gradient (864) are always charged.
2. A **retained** op keeps its activation from the first pass until its
   backward. Non-retained activations are freed as soon as the next op consumes
   them during the first pass.
3. **Masks are never retained.** A mask needed for a standalone backward is
   regenerated and charged as a temporary for that op only. A mask needed inside
   a recomputed segment is charged for the segment and freed when its op's
   backward is done.
4. **Recomputed activations** (from `checkpoint+1` through `op-1` inclusive) are
   live for the whole segment and charged, because backward through the segment
   consumes them.
5. Parameter gradients are not activations and are not charged.
6. An allocation that *would* exceed the budget is refused; peak is reported as
   the attempted value so the overage is visible.

`extra_forward_layer_calls` counts every layer forward re-executed during
replay. A dropout mask regeneration is a forward-like call but is excluded from
this count (it is reported separately via `mask_replay`).

## Run

```bash
docker compose up --build          # API on http://localhost:8000 (docs at /docs)
docker compose --profile test up --build   # run pytest in a container
```

For the Dropout screen, open **`/docs`**, expand the
**“Dropout 掩码敏感筛查 · Dropout-mask screening”** tag, call
`GET /screen/samples` to pick numbers, then `POST /screen/run` with the unified
parameters (the Swagger body is pre-filled with the verified demo). The full
operator walkthrough and curl transcripts are in [`docs/SCREENING.md`](docs/SCREENING.md).

The API container is read-only and drops privilege escalation. No volumes are
needed; screening jobs live in the API process memory. Both Dockerfiles set
`PYTHONPATH=/app` so the console-script `pytest`/`uvicorn` entry points resolve
the `app` package under `WORKDIR /app`.

## Measured results (seed 20261206, budget 95,000 B)

Baseline (full retention, no replay): peak **122,688 B**, loss 1.420437,
‖g‖ 5.074848. At this budget the full-retention scheme cannot run, which is the
point of the exercise.

| scheme | result | effective retained ops | peak bytes | extra fwd calls | max grad diff |
|---|---|---|---:|---:|---|
| full-retain | stopped | `[-1..13]` | 97,920 | – | first forward, op 9, 2,920 B over |
| root-only | stopped | `[-1, 2, 13]` | 99,648 | – | backward, op 9, 4,648 B over |
| seg8 | ok | `[-1, 2, 8, 13]` | 90,432 | 11 | 0.0 |
| sqrt4 | ok | `[-1, 2, 5, 8, 11, 13]` | 67,392 | 9 | 0.0 |
| no-residual | ok | `[-1, 2, 5, 8, 13]` | 62,784 | 10 | 0.0 |
| even5 | ok | `[-1, 2, 4, 6, 9, 12, 13]` | 76,608 | 8 | 0.0 |

Observations:

* `sqrt4` is the best trade-off among the passing schemes: the lowest peak
  among the four-checkpoint plans with 9 extra calls. `no-residual` is smaller
  only because it retains fewer checkpoints and therefore pays more replay.
* `root-only` (no explicit checkpoints) *fails* at 95,000 B while retaining
  nothing but the mandatory input/logits/residual: replaying the whole network
  in one segment needs more live memory than the budget. This shows that
  "retain the least" is not always the right answer.
* Every passing scheme's mask digests matched the first pass, and its gradient
  matched the baseline exactly (`max_abs_diff == 0.0`).

### Replay / budget checks

* All subsets of up to 8 retained ops (12,911 combinations) reproduce the
  baseline bit-for-bit with matching mask digests.
* A finite-difference check of the baseline gradient against central differences
  agrees to ≤ 2.5e-10, so the analytic backward itself is correct.
* Budget cut-off is exact: the sqrt4 peak is 67,392 B; a 67,392 B budget passes
  and 67,391 B fails with `attempted_bytes == 67,392`.
* Budget sensitivity: at 70,000 B only sqrt4 passes; at 95,000 B sqrt4 and seg8
  pass; at 124,000 B all four sample schemes pass.

## Tests

`pytest` (**65 tests**): the original 28 cover baseline determinism and seed
sensitivity, exact gradient reproduction for every small subset, stateless
mask replay, implicit residual retention, hand-checked peaks for
full-retention and sqrt4, exact budget cut-off, mixed outcomes in one request,
and the API contract (validation, uniqueness, defaults, reproducibility).

The 37 new screening tests (`tests/test_screen.py`) cover the numbered catalog,
keyed-mask determinism and cross-batch invariance, dropout-off baseline / shared
weights, verdict threshold boundaries, early-vs-full verdict equivalence across
seven configurations, accounting ties (batch counts, per-sample completed
runs, one row per run), the exact measured demo campaign, deterministic
re-runs, parameter validation and aliases, one-shot failure accounting with
retained verdicts and `failed_batch` rows, untriggered failure ordinals, the
stateful fail→retry→run workflow with clean-campaign equivalence, B=1 vs B=4
mask digest agreement, and the `/docs`/OpenAPI contract.

## Notes / open items

* **Docker was not available in the agent environment used for this change**
  (`docker` / `docker compose` absent, no `/var/run/docker.sock`; the agent
  itself runs inside a container without a daemon). The Compose YAML was
  parsed and the pinned requirements were installed at their exact pinned
  versions (`numpy==2.4.6`, `fastapi==0.165.2`, …) into Python 3.11; the full
  suite passes with `python3 -m pytest` (65 passed) and with the console
  `pytest` after `PYTHONPATH` is set (the Dockerfiles now set
  `PYTHONPATH=/app`, fixing the console-script import that the archived
  `Dockerfile.test` would have hit). The API was started with the same uvicorn
  command as the image (`uvicorn app.main:app --host 0.0.0.0 --port 8000`) and
  every screening scenario plus the original `/submit` regression was
  exercised over real HTTP. A real `docker compose up --build` /
  `docker compose --profile test up --build` run on a Docker host remains the
  final verification to close out.
* The screening model is the same deliberately small, explicit-op, randomly
  initialized network as the retention lab; its baseline labels are arbitrary
  class argmaxes, so the screen reports **Dropout-mask label sensitivity**,
  not model accuracy. The dataset is synthetic and small (36-sample built-in
  batch used for screening; 60 samples are synthesised by `make_dataset`).
* Reported byte sizes in the retention lab are those of the actual NumPy
  buffers; they do not model allocator rounding, framework overhead or
  checkpoint storage inside autograd. The model is deliberately explicit-op
  (no framework autograd) so that the accounting is exact.
* Gradients are compared with `rtol=1e-11, atol=1e-12`; in practice they are
  bit-identical (max abs diff 0.0) because replay reuses the same float64 ops
  and the same stateless masks.
* Screening jobs are ephemeral in-memory state (single API container); there
  is no persistence or authentication, appropriate for a local trainer
  workbench behind `/docs`. The mask key space for screening
  (`[seed, salt, sample_id, run_index, op]`) is separate from the retention
  lab's `mask(seed, op)` keying, so the two features never share RNG streams.
