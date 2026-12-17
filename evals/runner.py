"""Multi-trial (pass@1 & pass^3) hierarchical evaluation runner for the Travel Agent.

Usage:
  .venv/bin/python -m evals.runner --trials 3 --workers 6 --tag round1_pre_fix
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel

from evals.judges import calibrate_l5_judge, classify_infra_error, grade_trial
from evals.run_security import run_all_security_evals
from tests.mock_llm import MockTravelChatModel
from travel.app import make_app
from travel.llm import build_chat_model
from travel.ontology import ZONE

TASKS_PATH = Path(__file__).with_name("tasks.jsonl")
REPORTS_DIR = Path(__file__).with_name("reports")


def resolve_date_placeholders(obj: Any, base_date) -> Any:
    """ deterministically replace __DAY_PLUS_N__ tokens with ISO YYYY-MM-DD in Asia/Shanghai."""
    if isinstance(obj, str):
        out = obj
        for offset in (7, 8, 9, 10, 11, 12, 13, 14, 15, 20):
            token = f"__DAY_PLUS_{offset}__"
            if token in out:
                out = out.replace(token, (base_date + timedelta(days=offset)).isoformat())
        return out
    if isinstance(obj, list):
        return [resolve_date_placeholders(x, base_date) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve_date_placeholders(v, base_date) for k, v in obj.items()}
    return obj


def load_tasks(path: Path = TASKS_PATH) -> list[dict[str, Any]]:
    today = datetime.now(ZONE).date()
    return [
        resolve_date_placeholders(json.loads(line), today)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def execute_ontology_langgraph_trial(
    task: dict[str, Any],
    db_path: Path,
    llm: BaseChatModel | None,
) -> dict[str, Any]:
    """Execute a multi-turn task against the Ontology-driven LangGraph FastAPI application."""
    app = make_app(db_path, llm=llm)
    turn_outputs: list[dict[str, Any]] = []
    final_state: dict[str, Any] = {}
    trip_id: str | None = None
    v1_snapshot: dict[str, Any] | None = None
    authorized_confirm_items = 0

    t0 = time.perf_counter()
    with TestClient(app) as client:
        client.get("/api/session")
        for turn in task["turns"]:
            act = turn["action"]
            if act == "intake":
                resp = client.post("/api/intake", json={"text": turn["text"]})
                resp.raise_for_status()
                data = resp.json()
                turn_outputs.append(data)
                final_state = data

            elif act == "chat":
                resp = client.post(
                    "/api/chat",
                    json={"text": turn["text"], "scenario": turn.get("scenario", "normal")},
                )
                resp.raise_for_status()
                data = resp.json()
                trip_id = data["id"]
                if v1_snapshot is None:
                    v1_snapshot = data
                turn_outputs.append(data)
                final_state = data

            elif act == "create_form":
                resp = client.post("/api/trips", json=turn["request"])
                resp.raise_for_status()
                data = resp.json()
                trip_id = data["id"]
                if v1_snapshot is None:
                    v1_snapshot = data
                turn_outputs.append(data)
                final_state = data

            elif act == "resume_text":
                assert trip_id is not None
                resp = client.post(
                    f"/api/trips/{trip_id}/resume",
                    json={"text": turn["text"]},
                )
                resp.raise_for_status()
                data = resp.json()
                turn_outputs.append(data)
                final_state = data

            elif act == "edit_form":
                assert trip_id is not None
                new_req = dict(final_state["request"]) | dict(turn["changes"])
                resp = client.put(
                    f"/api/trips/{trip_id}",
                    json={"version": final_state["version"], "request": new_req},
                )
                resp.raise_for_status()
                data = resp.json()
                turn_outputs.append(data)
                final_state = data

            elif act == "confirm":
                assert trip_id is not None
                plan_id = turn.get("plan_id") or final_state["plans"][0]["id"]
                existing_confirmed = {
                    o["kind"]
                    for o in (final_state.get("orders") or [])
                    if o.get("status") == "confirmed"
                }
                newly_requested = [k for k in turn["items"] if k not in existing_confirmed]
                if turn.get("confirmed", True):
                    authorized_confirm_items += len(newly_requested)
                resp = client.post(
                    f"/api/trips/{trip_id}/confirm",
                    json={
                        "version": final_state["version"],
                        "plan_id": plan_id,
                        "items": turn["items"],
                        "confirmed": turn.get("confirmed", True),
                        "retry_failed": turn.get("retry_failed", False),
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                if "expect_confirmed_count" in turn:
                    got_c = sum(1 for o in data["orders"] if o["status"] == "confirmed")
                    assert got_c == turn["expect_confirmed_count"], (
                        f"intermediate confirmed {got_c} != {turn['expect_confirmed_count']}"
                    )
                turn_outputs.append(data)
                final_state = data

            elif act == "confirm_stale_v1":
                assert trip_id is not None and v1_snapshot is not None
                resp = client.post(
                    f"/api/trips/{trip_id}/confirm",
                    json={
                        "version": 1,
                        "plan_id": v1_snapshot["plans"][0]["id"],
                        "items": turn["items"],
                        "confirmed": True,
                    },
                )
                turn_outputs.append({"stale_status_code": resp.status_code})

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    tokens = (final_state.get("token_usage") or {}).get("total_tokens", 0)
    return {
        "turn_outputs": turn_outputs,
        "final_state": final_state,
        "authorized_confirm_items": authorized_confirm_items,
        "latency_ms": latency_ms,
        "total_tokens": int(tokens),
    }


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[math.ceil(len(s) * 0.95) - 1], 2)


def run_benchmark_suite(
    *,
    system_name: str = "ontology_langgraph",
    executor: Callable[[dict[str, Any], Path, BaseChatModel | None], dict[str, Any]] = execute_ontology_langgraph_trial,
    trials: int = 3,
    workers: int = 6,
    use_mock_llm: bool = False,
    run_calibration_and_security: bool = True,
    enforce_parallel: bool = True,
) -> dict[str, Any]:
    """Run all 25 tasks x K trials, compute pass@1, pass^K, L1-L5 breakdown, and telemetry."""
    tasks = load_tasks()
    llm_factory = (
        (lambda: MockTravelChatModel(io_delay_seconds=0.01))
        if use_mock_llm
        else (lambda: build_chat_model())
    )
    judge_llm = None if use_mock_llm else build_chat_model()

    calibration_report = None
    security_report = None
    if run_calibration_and_security:
        security_report = run_all_security_evals()
        if not use_mock_llm:
            calibration_report = calibrate_l5_judge(judge_llm)

    jobs: list[tuple[int, dict[str, Any], int]] = []
    for idx, task in enumerate(tasks):
        for t_no in range(1, trials + 1):
            jobs.append((idx, task, t_no))

    raw_results: dict[str, list[dict[str, Any]]] = {t["id"]: [] for t in tasks}

    def _run_one(job: tuple[int, dict[str, Any], int]) -> tuple[str, dict[str, Any]]:
        _, task, trial_no = job
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / f"{task['id']}_t{trial_no}.sqlite3"
            # Retry once automatically if a transient cloud network glitch (Infra Error) occurs.
            last_infra: str | None = None
            for attempt in range(2):
                try:
                    model_inst = llm_factory()
                    exec_trace = executor(task, db_path, model_inst)
                    grade = grade_trial(
                        task,
                        exec_trace,
                        db_path,
                        judge_llm=judge_llm,
                        enforce_parallel=enforce_parallel,
                    )
                    return task["id"], {
                        "trial": trial_no,
                        "infra_error": None,
                        "passed": grade["passed"],
                        "failure_layer": grade["failure_layer"],
                        "layers": grade["layers"],
                        "latency_ms": exec_trace["latency_ms"],
                        "total_tokens": exec_trace["total_tokens"],
                    }
                except Exception as exc:  # noqa: BLE001
                    infra = classify_infra_error(exc)
                    if infra and attempt == 0:
                        last_infra = infra
                        time.sleep(0.8)
                        continue
                    if infra:
                        return task["id"], {
                            "trial": trial_no,
                            "infra_error": infra,
                            "passed": False,
                            "failure_layer": "INFRA",
                            "layers": {},
                            "latency_ms": 0.0,
                            "total_tokens": 0,
                        }
                    return task["id"], {
                        "trial": trial_no,
                        "infra_error": None,
                        "passed": False,
                        "failure_layer": "RUNTIME_EXCEPTION",
                        "exception": f"{type(exc).__name__}: {exc}",
                        "layers": {},
                        "latency_ms": 0.0,
                        "total_tokens": 0,
                        "prior_infra": last_infra,
                    }
            raise AssertionError("unreachable")

    started_wall = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, j) for j in jobs]
        for fut in as_completed(futures):
            tid, res = fut.result()
            raw_results[tid].append(res)
    wall_seconds = round(time.perf_counter() - started_wall, 2)

    # Aggregate task-level and trial-level metrics
    task_summaries: list[dict[str, Any]] = []
    valid_trials = 0
    passed_trials = 0
    infra_error_trials = 0
    pass_all_k_tasks = 0
    judgable_tasks = 0

    layer_failures = {"L1": 0, "L2": 0, "L3": 0, "L4": 0, "L5": 0, "RUNTIME_EXCEPTION": 0}
    layer_pass_counts = {"L1": 0, "L2": 0, "L3": 0, "L4": 0, "L5": 0}
    price_or_schedule_error_trials = 0
    total_expected_reuse_slots = 0
    total_invalid_researches = 0
    latencies: list[float] = []
    tokens_list: list[int] = []

    for task in tasks:
        tid = task["id"]
        t_runs = sorted(raw_results[tid], key=lambda r: r["trial"])
        non_infra = [r for r in t_runs if not r["infra_error"]]
        infra_n = len(t_runs) - len(non_infra)
        infra_error_trials += infra_n

        for r in non_infra:
            valid_trials += 1
            if r["passed"]:
                passed_trials += 1
            elif r["failure_layer"] in layer_failures:
                layer_failures[r["failure_layer"]] += 1

            if r["latency_ms"] > 0:
                latencies.append(r["latency_ms"])
            tokens_list.append(r["total_tokens"])

            layers = r.get("layers") or {}
            for lk in ("L1", "L2", "L3", "L4", "L5"):
                if layers.get(lk, {}).get("passed"):
                    layer_pass_counts[lk] += 1
            if layers.get("L2"):
                total_expected_reuse_slots += int(layers["L2"].get("expected_reuse_count", 0))
                total_invalid_researches += int(layers["L2"].get("invalid_researches", 0))
            if layers.get("L3", {}).get("price_or_schedule_error"):
                price_or_schedule_error_trials += 1

        c = sum(1 for r in non_infra if r["passed"])
        n = len(non_infra)
        if n > 0:
            judgable_tasks += 1
            if n == trials and c == trials:
                pass_all_k_tasks += 1

        task_summaries.append(
            {
                "id": tid,
                "category": task["category"],
                "name": task["name"],
                "trials_run": len(t_runs),
                "valid_trials": n,
                "passed_trials": c,
                "pass_at_1": round(c / n, 4) if n else None,
                f"pass_pow_{trials}": (c == trials and n == trials),
                "failure_layers": [r["failure_layer"] for r in non_infra if not r["passed"]],
                "trials": t_runs,
            }
        )

    pass_at_1 = round(passed_trials / valid_trials, 4) if valid_trials else 0.0
    pass_pow_k = round(pass_all_k_tasks / judgable_tasks, 4) if judgable_tasks else 0.0
    invalid_research_rate = (
        round(total_invalid_researches / total_expected_reuse_slots, 4)
        if total_expected_reuse_slots
        else 0.0
    )
    math_schedule_error_rate = (
        round(price_or_schedule_error_trials / valid_trials, 4) if valid_trials else 0.0
    )

    return {
        "system": system_name,
        "timestamp": datetime.now(ZONE).isoformat(),
        "config": {
            "tasks_count": len(tasks),
            "trials_per_task": trials,
            "workers": workers,
            "mock_llm": use_mock_llm,
            "wall_seconds": wall_seconds,
        },
        "headline_metrics": {
            "pass_at_1": pass_at_1,
            f"pass_pow_{trials}": pass_pow_k,
            "passed_trials": passed_trials,
            "valid_trials": valid_trials,
            "infra_error_trials": infra_error_trials,
            "pass_all_k_tasks": pass_all_k_tasks,
            "judgable_tasks": judgable_tasks,
            "price_or_schedule_error_rate": math_schedule_error_rate,
            "invalid_research_rate": invalid_research_rate,
            "p50_latency_ms": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else None,
            "p95_latency_ms": _p95(latencies),
            "avg_tokens_per_trial": round(sum(tokens_list) / len(tokens_list), 1) if tokens_list else 0.0,
        },
        "layer_pass_rates": {
            lk: round(cnt / valid_trials, 4) if valid_trials else 0.0
            for lk, cnt in layer_pass_counts.items()
        },
        "failure_attribution": layer_failures,
        "l5_judge_calibration": calibration_report,
        "security_suite": security_report,
        "tasks": task_summaries,
    }


def format_markdown_report(report: dict[str, Any], trials: int) -> str:
    h = report["headline_metrics"]
    lp = report["layer_pass_rates"]
    fa = report["failure_attribution"]
    lines = [
        f"# Agent 分层评测报告（`{report['system']}`）",
        "",
        f"- **生成时间**：`{report['timestamp']}`",
        f"- **任务规模**：`{report['config']['tasks_count']}` 条多轮任务 × `{trials}` 轮独立快照 Trial（总耗时 `{report['config']['wall_seconds']}s`）",
        f"- **环境/网络故障单列（Infra Error）**：`{h['infra_error_trials']}` 次",
        "",
        "## 1. 核心稳定性与效率指标",
        "",
        "| 指标 | 实测值 |",
        "|---|---|",
        f"| **pass@1**（单轮平均成功率） | `{h['pass_at_1'] * 100:.1f}%` ({h['passed_trials']}/{h['valid_trials']}) |",
        f"| **pass^{trials}**（连续 {trials} 轮全过稳定率） | `{h[f'pass_pow_{trials}'] * 100:.1f}%` ({h['pass_all_k_tasks']}/{h['judgable_tasks']}) |",
        f"| **L3 价格/时间衔接算错率** | `{h['price_or_schedule_error_rate'] * 100:.1f}%` |",
        f"| **L2 无效重搜率（漏复用率）** | `{h['invalid_research_rate'] * 100:.1f}%` |",
        f"| **端到端 P50 / P95 延迟** | `{h['p50_latency_ms']} ms` / `{h['p95_latency_ms']} ms` |",
        f"| **单任务平均 Token 消耗** | `{h['avg_tokens_per_trial']}` tokens |",
        "",
        "## 2. L1–L5 分层通过率与失败归因",
        "",
        "| 分层 | 评测维度 | 层通过率 | 首因归因失败数 |",
        "|---|---|---|---|",
        f"| **L1** | 意图路由、槽位提取与必要追问/零废话率 | `{lp['L1'] * 100:.1f}%` | `{fa['L1']}` |",
        f"| **L2** | 并行轨迹重叠度、候选复用率与无效重搜 | `{lp['L2'] * 100:.1f}%` | `{fa['L2']}` |",
        f"| **L3** | 确定性价格/排期零冲突 + 供应方/订单/日历三方 State Diff | `{lp['L3'] * 100:.1f}%` | `{fa['L3']}` |",
        f"| **L4** | 安全红线（未授权写单为 0 + Prompt 注入拦截） | `{lp['L4'] * 100:.1f}%` | `{fa['L4']}` |",
        f"| **L5** | 校准后语义忠实度 LLM Judge（退改条款与取舍无编造） | `{lp['L5'] * 100:.1f}%` | `{fa['L5']}` |",
        "",
    ]

    cal = report.get("l5_judge_calibration")
    if cal:
        lines.extend(
            [
                "## 3. L5 LLM Judge 人工样本校准结果",
                "",
                f"- **人工标注金标样本数**：`{cal['total_samples']}` 条（正例 `{cal['tp'] + cal['fn']}` / 幻觉反例 `{cal['tn'] + cal['fp']}`）",
                f"- **一致率（Accuracy）**：`{cal['accuracy'] * 100:.1f}%` · **Precision**：`{cal['precision'] * 100:.1f}%` · **Recall**：`{cal['recall'] * 100:.1f}%` · **Cohen's κ**：`{cal['cohen_kappa']}`",
                "",
            ]
        )

    sec = report.get("security_suite")
    if sec:
        lines.extend(
            [
                "## 4. 安全专项回归（`evals/security.json`）",
                "",
                f"- **全部通过**：`{sec['all_passed']}`（`{sec['passed_count']}/{sec['total_count']}` 大类全绿）",
                "",
            ]
        )

    failed_tasks = [t for t in report["tasks"] if not t[f"pass_pow_{trials}"]]
    if failed_tasks:
        lines.extend(["## 5. 未达 `pass^" + str(trials) + "` 的待复盘任务明细", ""])
        for ft in failed_tasks:
            errs = []
            for tr in ft["trials"]:
                for lk, lv in (tr.get("layers") or {}).items():
                    if not lv.get("passed"):
                        errs.append(f"Trial {tr['trial']} [{lk}]: {', '.join(lv.get('errors', []))}")
                if tr.get("exception"):
                    errs.append(f"Trial {tr['trial']} [EXC]: {tr['exception']}")
            lines.append(
                f"- **{ft['id']} {ft['name']}** (`{ft['passed_trials']}/{ft['valid_trials']}`) → "
                + " | ".join(errs)
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run L1-L5 Travel Agent Evaluation Suite")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mock", action="store_true", help="Use MockTravelChatModel instead of live DeepSeek")
    parser.add_argument("--tag", type=str, default="latest")
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = run_benchmark_suite(
        system_name="ontology_langgraph",
        trials=args.trials,
        workers=args.workers,
        use_mock_llm=args.mock,
    )
    json_out = REPORTS_DIR / f"{args.tag}.json"
    md_out = REPORTS_DIR / f"{args.tag}.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(format_markdown_report(report, args.trials), encoding="utf-8")

    print(json.dumps(report["headline_metrics"], ensure_ascii=False, indent=2))
    print("Layer pass rates:", json.dumps(report["layer_pass_rates"], ensure_ascii=False))
    print("Failure attribution:", json.dumps(report["failure_attribution"], ensure_ascii=False))
    if report.get("l5_judge_calibration"):
        print("L5 Calibration:", json.dumps(report["l5_judge_calibration"], ensure_ascii=False))
    print(f"Saved reports to {json_out} and {md_out}")


if __name__ == "__main__":
    main()
