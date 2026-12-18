# Architecture & Engineering Design Decisions

本文档阐述 `travel-agent-python` 的核心架构取舍，便于技术评审与代码走查。

## 1. 为什么区分「动态交易走 MCP」与「静态规则走 RAG」？
- **动态交易数据**（航班实时余票/票价、酒店房态、个人订单、优惠券余额）具有秒级变化和强权限隔离属性，**严禁放入 RAG 向量库**，必须通过标准化 **MCP Tool**（[app/mcp_server.py](../app/mcp_server.py)）实时调用并由服务端校验权限。
- **静态/低频知识**（退改签规则、会员权益手册、优惠券使用条款、目的地静态攻略）结构稳定，适合存入 **Hybrid RAG**（[app/rag.py](../app/rag.py)）：
  - **双路召回**：BM25 保障专有名词/百分比/条文精准匹配，向量通道兜底口语化语义提问；
  - **RRF（k=60）融合 + Rerank 精排**：规避不同检索通道分数量纲差异；
  - **溯源与安全拒答**：所有命中结果必须携带 `doc_id / section / version`；低于置信度阈值直接触发安全拒答，防止模型编造退改费率。

## 2. 为什么将「模型理解」与「程序确定性护栏」彻底隔离？
大模型本质是非确定性的，生产系统绝不能靠 Prompt 劝说模型“不要越权”或“不要算错预算”：
1. **入参强约束与防篡改**：提取与工具参数均过 Pydantic v2 `extra="forbid"` 强校验；单步读查询中若模型建议的工具参数偏离已确认条件，服务端直接 `rejected`。
2. **服务端 RBAC 鉴权**：登录用户身份始终由服务端网关/请求头注入，订单查询/取消/退款严格校验 `order.owner == current_user`，越权写操作在进入 HITL 审批前即被拦截。
3. **Human-in-the-Loop（HITL）**：所有 `risk="high_write"` 工具（`cancel_order` / `refund_order`）默认拒绝直接执行，由状态机生成持久化审批单并挂起；只有经本人显式审批确认后才允许放行。
4. **Read-before-Retry + Transactional Outbox**：高危写操作一旦遇到网络回包超时（结果未知），绝不盲目重试；强制通过 `idempotency_key` 反查下游/Outbox 状态，若已提交则直接幂等返回（`recovered_via="read_before_retry"`），订单状态变更与 Outbox 事件在同一数据库事务内原子提交。

## 3. 多轮记忆治理与 Token 降本设计
- **短期记忆（Session 级）**：拆分近期原文窗口（默认保留最近 4 轮）+ 超窗轻量模型滚动摘要 + 独立结构化槽位 `conditions`，既避免多轮对话上下文爆炸，又保证长对话不丢失关键出行条件。
- **长期记忆（User 级）**：按 `user_id` 隔离保存结构化会员偏好与提炼出的出行习惯，支持 ADD/UPDATE 冲突合并，跨会话复用。
- **响应字段裁剪 + 大小模型路由**：MCP 工具层剥离供应商原始报文中的冗余结算/GDS 元数据；简单查单/政策问答走轻量模型，多步行程规划与写流程走强推理模型。

## 4. 评测与可观测闭环
- [eval/run_eval.py](../eval/run_eval.py) 覆盖 20 条核心与边界回归用例，量化评估 **端到端任务完成率、Hybrid RAG Top-3 召回率、安全护栏拦截率（RBAC/HITL/安全拒答）、Token 节省率与 TTFT**，并在 GitHub Actions 中自动执行回归。
- [app/observability.py](../app/observability.py) 默认将每次请求的 Trace 记录到本地环形缓冲支撑 Web 控制台实时查看，配置 `LANGFUSE_PUBLIC_KEY/SECRET_KEY` 后无缝上报至 Langfuse。
