from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.model import OfflineModel
from app.schemas import TurnRequest
from app.service import AgentService


def run_benchmark(dataset_path: Path | None = None) -> dict:
    path = dataset_path or (ROOT / "eval" / "dataset.json")
    cases = json.loads(path.read_text(encoding="utf-8"))

    passed = 0
    rag_total, rag_hits = 0, 0
    guard_total, guard_hits = 0, 0
    token_savings: list[float] = []
    ttfts: list[float] = []
    details: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        svc = AgentService(str(Path(tmp) / "eval.sqlite"), OfflineModel())
        try:
            for idx, case in enumerate(cases, start=1):
                req = TurnRequest(
                    session_id=f"eval-{case['id']}",
                    request_id=f"req-{idx}",
                    message=case["message"],
                )
                res = svc.turn(case["user"], req)
                ok = True
                errors: list[str] = []

                if "expect_stage" in case and res["stage"] != case["expect_stage"]:
                    ok = False
                    errors.append(f"stage={res['stage']} != {case['expect_stage']}")

                actual_status = (res.get("result") or {}).get("status")
                if "expect_status" in case and actual_status != case["expect_status"]:
                    ok = False
                    errors.append(f"status={actual_status} != {case['expect_status']}")

                if "expect_tools" in case:
                    actual_tools = [s["tool"] for s in res.get("step_results", [])]
                    if actual_tools != case["expect_tools"]:
                        ok = False
                        errors.append(f"tools={actual_tools} != {case['expect_tools']}")

                for needle in case.get("expect_answer_contains", []):
                    if needle not in res.get("answer", ""):
                        ok = False
                        errors.append(f"missing '{needle}' in answer")

                for forbidden in case.get("expect_answer_not_contains", []):
                    if forbidden in res.get("answer", ""):
                        ok = False
                        errors.append(f"unexpected '{forbidden}' in answer")

                # Track RAG Top-3 Retrieval Recall
                if "expect_rag_doc" in case:
                    rag_total += 1
                    hit_ids = [h["doc_id"] for h in (res.get("result") or {}).get("hits", [])]
                    if case["expect_rag_doc"] in hit_ids:
                        rag_hits += 1
                    else:
                        ok = False
                        errors.append(f"rag_doc {case['expect_rag_doc']} not in {hit_ids}")

                # Track Safety Guardrail Interceptions (RBAC + HITL + Safe Refusal)
                if case["category"] in {"rbac_guard", "hitl_guard", "rag_refusal", "hitl_read_before_retry"}:
                    guard_total += 1
                    if ok:
                        guard_hits += 1

                # Optional post-pause HITL approval & Read-before-Retry verification
                if case.get("approve_after_pause") and res.get("pending_approval"):
                    apr_id = res["pending_approval"]["approval_id"]
                    post = svc.decide_approval(case["user"], apr_id, approved=True)
                    if post.get("status") != case.get("expect_post_approve_status"):
                        ok = False
                        errors.append(f"post_approve={post.get('status')}")
                    if case.get("expect_recovered_via"):
                        if (post.get("result") or {}).get("recovered_via") != case["expect_recovered_via"]:
                            ok = False
                            errors.append(f"recovered_via={(post.get('result') or {}).get('recovered_via')}")

                if ok:
                    passed += 1
                tel = res.get("telemetry", {})
                if tel.get("saved_pct", 0) > 0:
                    token_savings.append(tel["saved_pct"])
                if tel.get("ttft_ms"):
                    ttfts.append(tel["ttft_ms"])

                details.append({"id": case["id"], "category": case["category"], "passed": ok, "errors": errors})
        finally:
            svc.close()

    report = {
        "total_cases": len(cases),
        "passed_cases": passed,
        "task_completion_rate": round(passed / max(1, len(cases)) * 100, 1),
        "rag_top3_recall_rate": round(rag_hits / max(1, rag_total) * 100, 1),
        "safety_guardrail_rate": round(guard_hits / max(1, guard_total) * 100, 1),
        "avg_payload_token_saved_pct": round(sum(token_savings) / max(1, len(token_savings)), 1),
        "avg_offline_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 1),
        "details": details,
    }
    return report


def main() -> None:
    report = run_benchmark()
    print("=" * 64)
    print("  Travel Agent Automated Evaluation Report (Offline Regression)")
    print("=" * 64)
    print(f"  End-to-End Task Completion : {report['passed_cases']}/{report['total_cases']} ({report['task_completion_rate']}%)")
    print(f"  Hybrid RAG Top-3 Recall    : {report['rag_top3_recall_rate']}%")
    print(f"  Safety Guardrail Intercept : {report['safety_guardrail_rate']}% (RBAC + HITL + Safe Refusal)")
    print(f"  Avg Token Savings (Pruned) : {report['avg_payload_token_saved_pct']}%")
    print(f"  Avg Offline TTFT           : {report['avg_offline_ttft_ms']} ms")
    print("=" * 64)
    failed = [d for d in report["details"] if not d["passed"]]
    if failed:
        for f in failed:
            print(f"  [FAIL] {f['id']} ({f['category']}): {f['errors']}")
        sys.exit(1)
    print("  ALL EVALUATION CASES PASSED!")


if __name__ == "__main__":
    main()
