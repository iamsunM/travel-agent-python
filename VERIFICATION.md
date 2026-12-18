# 验证记录

- **测试环境**：Windows / Python 3.10+（GitHub Actions CI 使用 Python 3.12）、SQLite WAL、`MODEL_MODE=offline`
- **单元测试与集成测试**（`python -m pytest -v`）：**22 passed**
  - 多轮需求澄清、增量修改与槽位版本号递增
  - 4 工具多步 Plan-Execute 行程规划（航班 + 酒店 + 优惠券 + RAG 目的地攻略）与强/轻模型路由
  - Hybrid RAG（BM25 + 向量双路召回 → RRF → Rerank + Doc ID 溯源 + 低置信度安全拒答）
  - 服务端 RBAC 跨用户隔离、未授权高危写操作前置拦截
  - Human-in-the-Loop（HITL）人工二次确认挂起、批准执行、拒绝零副作用、跨用户审批拒绝与幂等重放
  - 写超时场景 **Read-before-Retry** 状态反查零重复恢复 + **Transactional Outbox** 原子落库与模拟 MQ 投递
  - 短期三级记忆（4 轮原文滑动窗口 + 超窗摘要 + 槽位）与长期用户画像跨会话持久化
  - MCP JSON-RPC 2.0 协议端点（`tools/list` / `tools/call`）、响应字段裁剪 Token 降本、熔断与参数防篡改
  - FastAPI 交互式 SSE 演示控制台（`/`）、`/turn/events`、`/approvals/{id}`、`/metrics`、`/outbox`、重启后 Checkpoint 恢复
- **自动化离线评测流水线**（`python -m eval.run_eval`）：**20/20 (100%)**
  - End-to-End Task Completion: `100.0%`
  - Hybrid RAG Top-3 Recall: `100.0%`
  - Safety Guardrail Intercept (RBAC + HITL + Safe Refusal): `100.0%`
  - Avg Payload Token Savings (MCP Field Pruning): `> 50%`
