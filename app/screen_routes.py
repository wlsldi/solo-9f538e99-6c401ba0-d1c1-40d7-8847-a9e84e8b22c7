"""HTTP surface for the Dropout-mask sensitivity screen.

All endpoints are grouped under the ``/screen`` tag so they appear in the
interactive Swagger UI at ``/docs``.  Two operation styles are provided:

* ``POST /screen/run`` (also ``POST /screen``) -- one-shot campaign: the
  server runs every batch with the unified parameters and returns the full
  ledger, per-sample verdicts, counts and the trainer review list.  Optional
  ``fail_batches`` simulates specified 1-based batch failures; the campaign
  halts at the first one and returns the retained state.
* ``POST /screen/jobs`` + ``GET /screen/jobs/{id}`` +
  ``POST /screen/jobs/{id}/dispatch`` + ``POST /screen/jobs/{id}/run`` --
  stateful stepwise operation for the trainer working from /docs: dispatch one
  batch at a time (optionally forcing that batch to fail), inspect the state,
  retry, then run the rest.

Both styles drive the same :class:`app.screen.ScreeningJob` engine, so their
conclusions are identical.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .data import CLASS_NAMES
from .screen import (
    CATALOG_SIZE,
    MAX_ALLOWED_DEVIATIONS,
    MAX_BATCH_SIZE,
    MAX_RUNS,
    MAX_SEED,
    ScreeningConfigError,
    ScreeningJob,
    catalog,
    get_job,
    list_jobs,
    register_job,
)

TAG = "Dropout 掩码敏感筛查 · Dropout-mask screening"

# Routes are declared relative to the prefix supplied at include time; main.py
# mounts this router at /screen (documented) and at /screening (hidden alias).
router = APIRouter(tags=[TAG])


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class ScreenParams(BaseModel):
    """Unified campaign parameters set once for the whole screen."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sample_ids": [1, 10, 13, 16, 24, 30],
                "runs": 20,
                "max_deviations": 2,
                "seed": 20261207,
                "batch_size": 4,
            }
        }
    )

    sample_ids: list[int] = Field(
        default_factory=lambda: [1, 10, 13, 16, 24, 30],
        min_length=1,
        max_length=CATALOG_SIZE,
        description=(
            "按编号选择的内置振动样本（GET /screen/samples 返回的 sample_id，从 0 开始；"
            "默认 6 个样本跨 normal/imbalance/looseness 三类）。"
            "Built-in sample numbers (0-based, see GET /screen/samples)."
        ),
        json_schema_extra={"example": [1, 10, 13, 16, 24, 30]},
    )
    runs: int = Field(
        20, ge=1, le=MAX_RUNS,
        description="每个样本的统一抽样次数 R；同一样本的每个抽次各占一条记录。",
    )
    max_deviations: int = Field(
        2, ge=0, le=MAX_ALLOWED_DEVIATIONS,
        description=(
            "允许偏离次数 K：某样本已观测偏离数 d > K 即判不稳定；"
            "若 d + 剩余抽次数 <= K（剩余全偏离也不超限）即提前判稳定。"
        ),
    )
    seed: int = Field(
        20261207, ge=0, le=MAX_SEED,
        description="种子：同时决定同一套权重（init_params）与每个 (样本, 抽次, 层) 的 Dropout 掩码。",
    )
    batch_size: int = Field(
        4, ge=1, le=MAX_BATCH_SIZE,
        description="单批上限 B：每批最多打包多少个 (样本, 抽次) 条目；掩码与分批方式无关。",
    )

    @field_validator("sample_ids")
    @classmethod
    def _check_sample_ids(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError("sample_ids must be unique")
        bad = sorted({sid for sid in v if sid < 0 or sid >= CATALOG_SIZE})
        if bad:
            raise ValueError(f"sample_id must be in [0, {CATALOG_SIZE - 1}]; got {bad}")
        return v


class ScreenRunRequest(ScreenParams):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "sample_ids": [1, 10, 13, 16, 24, 30],
                "runs": 20,
                "max_deviations": 2,
                "seed": 20261207,
                "batch_size": 4,
                "fail_batches": [],
            },
            "example_failure": {
                "sample_ids": [0, 13, 30],
                "runs": 10,
                "max_deviations": 10,
                "seed": 20261207,
                "batch_size": 2,
                "fail_batches": [2],
            },
        }
    )

    fail_batches: list[int] = Field(
        default_factory=list,
        max_length=100,
        description=(
            "可选：要模拟失败的批次序号（按实际发出顺序从 1 开始），如 [2]。"
            "指定批次失败时不推理、不计数，已有结论保留，活动在该批处暂停并返回未完成状态。"
        ),
        json_schema_extra={"example": [2]},
    )

    @field_validator("fail_batches")
    @classmethod
    def _check_fail_batches(cls, v: list[int]) -> list[int]:
        bad = [n for n in v if n < 1]
        if bad:
            raise ValueError("fail_batches ordinals are 1-based and must be >= 1")
        return v


class DispatchRequest(BaseModel):
    simulate_failure: bool = Field(
        False,
        description="true 时把下一批模拟为失败：该批不推理、不计数，条目保留为待判，可再次 dispatch 重试。",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_job(req: ScreenParams, fail_batches: list[int] | None = None) -> ScreeningJob:
    try:
        return ScreeningJob(
            sample_ids=req.sample_ids,
            runs=req.runs,
            max_deviations=req.max_deviations,
            seed=req.seed,
            batch_size=req.batch_size,
            fail_batches=fail_batches or [],
        )
    except ScreeningConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
@router.get(
    "/samples",
    summary="列出可按编号选择的内置振动样本（36 个）",
    response_description="编号目录：sample_id 为 API 使用的 0 起编号，sample_no 为人类可读的 1 起序号",
)
def screen_samples() -> dict[str, Any]:
    return {
        "catalog_size": CATALOG_SIZE,
        "numbering": "请求参数 sample_ids 使用 sample_id（0..35）；sample_no = sample_id + 1",
        "feature_dim": 20,
        "class_names": list(CLASS_NAMES),
        "feature_names": [
            "rms", "peak", "crest", "kurtosis"
        ] + [f"log_band_energy_{i}" for i in range(16)],
        "note": "样本由 app/data.py 确定性合成（1 kHz、500 点窗口）；dataset_label 是合成工况标签，"
                "筛查基准标签则是关闭 Dropout 后同一套权重的模型 argmax。",
        "samples": catalog(),
    }


# ---------------------------------------------------------------------------
# One-shot campaign
# ---------------------------------------------------------------------------
@router.post(
    "/run",
    summary="运行完整 Dropout 掩码敏感筛查（统一参数 + 可选批次失败模拟）",
    response_description="完整筛查报告：批次台账、每行抽次记录、样本结论、批数与完成次数、训练员复核清单",
)
def screen_run(
    req: ScreenRunRequest = Body(default_factory=ScreenRunRequest),
) -> dict[str, Any]:
    job = _build_job(req, fail_batches=req.fail_batches)
    register_job(job)
    # A declared failure halts at the first targeted batch so the response
    # shows the exact post-failure state (retained verdicts + incomplete rows).
    return job.run_to_completion(stop_on_failure=bool(req.fail_batches))


# Short alias: POST /screen behaves exactly like POST /screen/run.
@router.post(
    "",
    summary="同 POST /screen/run（短路径别名）",
    include_in_schema=False,
)
def screen_run_short(
    req: ScreenRunRequest = Body(default_factory=ScreenRunRequest),
) -> dict[str, Any]:
    return screen_run(req)


# ---------------------------------------------------------------------------
# Stateful jobs (stepwise operation from /docs)
# ---------------------------------------------------------------------------
@router.post(
    "/jobs",
    summary="创建筛查任务（不执行），返回初始报告与 job_id",
    response_description="任务初始状态（campaign_status=ready）",
)
def create_screen_job(
    req: ScreenParams = Body(default_factory=ScreenParams),
) -> dict[str, Any]:
    job = _build_job(req)
    register_job(job)
    return job.to_report()


@router.get(
    "/jobs",
    summary="列出本进程内的筛查任务（最新在前）",
)
def list_screen_jobs() -> dict[str, Any]:
    return {"jobs": list_jobs()}


@router.get(
    "/jobs/{job_id}",
    summary="查询任务完整状态：批次台账、各样本完成次数与结论",
)
def get_screen_job(job_id: str) -> dict[str, Any]:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown screening job {job_id!r}")
    return job.to_report()


@router.post(
    "/jobs/{job_id}/dispatch",
    summary="发出下一个抽样批（每批至多 batch_size 条；可模拟该批失败）",
    response_description="派发后的完整任务报告；最新批次见 batches 末尾",
)
def dispatch_screen_batch(
    job_id: str,
    body: DispatchRequest = Body(default_factory=DispatchRequest),
) -> dict[str, Any]:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown screening job {job_id!r}")
    job.dispatch_next_batch(simulate_failure=body.simulate_failure)
    return job.to_report()


@router.post(
    "/jobs/{job_id}/run",
    summary="把剩余批次全部跑完（全部成功派发，直到所有样本判定）",
    response_description="最终完整筛查报告",
)
def run_screen_job(job_id: str) -> dict[str, Any]:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown screening job {job_id!r}")
    return job.run_to_completion(stop_on_failure=False)


@router.delete(
    "/jobs/{job_id}",
    summary="删除一个本进程内筛查任务",
)
def delete_screen_job(job_id: str) -> dict[str, Any]:
    from .screen import JOBS_LOCK, JOBS

    with JOBS_LOCK:
        existed = JOBS.pop(job_id, None) is not None
    if not existed:
        raise HTTPException(status_code=404, detail=f"unknown screening job {job_id!r}")
    return {"deleted": job_id}
