# travel-agent-python

一个聚焦**任务编排可控性、工具安全护栏、记忆治理与可回归评测**的旅行智能体后端参考实现，基于 **FastAPI + LangGraph + Pydantic** 构建。

做完真实出行 Agent 项目后，我最大的感受是：**把大模型接通只是第一步，真正难的是用确定性工程去兜住大模型的非确定性**——多轮对话聊久了参数丢了、模型擅自改了用户确认的日期人数、越权查了别人的订单、退票超时盲目重试导致重复操作、或者拿 RAG 去查实时机票价格结果一本正经胡说八道。

这个仓库按我实践中采用的 **Java（高并发网关/鉴权/事务底座）+ Python（复杂编排/检索/评测）双栈架构** 思路，将 Python 编排、标准化 MCP 工具层、Hybrid RAG、长短期分级记忆、高危写操作护栏和离线评测流水线完整抽离出来，做成一个**零 API Key 即可本地跑通并可视化演示**的工程样板。外部航司、酒店与订单数据采用确定性本地模拟，同时支持通过环境变量直接切换 OpenAI / 通义千问 / DeepSeek 兼容模型及 Langfuse 追踪。

---

## 一、动手前定下的 4 条工程边界（设计思考）

比起堆概念，这个项目更关注把几个容易踩坑的边界用代码锁死：

1. **动态数据走 MCP，静态规则走 RAG，两者绝不混用**
   - 实时航班余票、票价、酒店房态、个人订单属于秒级变化且带强权限隔离的数据，不适合进向量库，全部通过标准 MCP 工具实时查询（[app/mcp_server.py](app/mcp_server.py)）。
   - 退改签费率、会员权益、优惠券规则、目的地攻略这类低频静态文档才进 Hybrid RAG（[app/rag.py](app/rag.py)），每条结果强制返回 `doc_id` 与章节出处；检索置信度低于阈值时直接触发**安全拒答**，不让模型硬编条款。

2. **安全控制全部下沉到服务端代码，不靠 Prompt 约束模型**
   - 靠 Prompt 嘱咐“不要查询他人订单”在复杂对话里并不可靠。这里用户身份始终由服务端请求头注入，订单读写严格校验归属；工具入参必须经过 Pydantic `extra="forbid"` 校验，且单步查询会核对模型建议参数是否偏离已确认槽位。
   - 取消订单、申请退款等高危写操作在状态机层强制挂起走 **Human-in-the-Loop（人工二次确认）**，只有本人显式审批后才放行；越权写请求在生成审批单之前就会被服务端直接拦截。

3. **写请求超时绝不盲目重试，必须 Read-before-Retry + Outbox**
   - 很多 Demo 给工具套个重试装饰器就结束了，但退票/取消场景下网络回包超时，下游可能已经提交成功，直接重发就是重复扣款或重复退票。
   - 项目在 [app/reliability.py](app/reliability.py) 里实现了写超时后的 **Read-before-Retry（先按幂等键反查下游/Outbox 状态，确认已提交则直接幂等恢复，避免重复执行）**，并将订单状态变更、订单快照与 Outbox 事件放在同一个 SQLite 事务内原子提交。

4. **上下文不能无脑拼接，靠分级记忆 + 字段裁剪控 Token**
   - 多轮对话全量拼接历史报文，不仅 Token 成本飙升，还会稀释模型对关键条件的注意力。
   - 短期记忆按会话拆成 **近期 4 轮原文 + 超窗轻量滚动摘要 + 独立结构化槽位**；长期记忆按 `user_id` 跨会话保存用户偏好并做增量合并（[app/memory.py](app/memory.py)）。同时 MCP 层会把供应商返回里冗长的结算/GDS 原始字段裁掉再交给模型，配合大小模型分层路由控制延迟和成本。

---

## 二、核心功能一览

| 能力模块 | 具体实现行为 | 关键代码 |
| :--- | :--- | :--- |
| **多轮澄清与槽位版本** | 信息不全时精准追问缺省字段（出发地/日期/人数）；后续轮次只改单个条件（如“改成 3 人”）时保留其余槽位并递增版本号 | [app/graph.py](app/graph.py)<br>[app/schemas.py](app/schemas.py) |
| **多步 Plan-Execute 编排** | 面对复杂行程规划请求，由强推理模型拆解为 `航班 + 酒店 + 优惠券 + RAG 攻略` 多步执行计划；工具参数异常时支持反思修正重试 | [app/graph.py](app/graph.py)<br>[app/model.py](app/model.py) |
| **标准化 MCP 工具层** | 提供 `/mcp` JSON-RPC 2.0 接口（`tools/list` / `tools/call`），内置 5 个只读工具与 2 个高危写工具，统一鉴权、熔断、参数校验与响应字段裁剪 | [app/mcp_server.py](app/mcp_server.py) |
| **静态规则 Hybrid RAG** | 结构化文档 + 元数据版本号；BM25（保专有名词/费率精准）+ 字符向量（保语义）双路召回 → RRF（k=60）融合 → 交叉信号 Rerank + 溯源/安全拒答 | [app/rag.py](app/rag.py)<br>[app/knowledge_base.py](app/knowledge_base.py) |
| **写操作护栏与最终一致** | 服务端 RBAC 归属校验、HITL 审批挂起与审批接口（`/approvals/{id}`）、`Read-before-Retry` 写超时状态反查、Transactional Outbox 事件表与模拟 MQ 投递 | [app/reliability.py](app/reliability.py)<br>[app/service.py](app/service.py) |
| **长短期记忆与降本监控** | 短期三级记忆 + 长期用户画像隔离；实时记录模型分层路由（light/strong）、TTFT、裁剪前后 Token 对比，兼容 Langfuse 上报 | [app/memory.py](app/memory.py)<br>[app/observability.py](app/observability.py) |
| **检查点与请求幂等** | LangGraph `SqliteSaver` 持久化图进度支持故障恢复；`(user, session_id, request_id)` 唯一索引识别网络重试（复用原结果）与同 ID 异参冲突（返回 409） | [app/service.py](app/service.py) |
| **内置 SSE 演示控制台** | 零外部前端构建依赖，启动服务后直接访问 `/` 即可演示所有交互场景、点击 HITL 审批弹窗并实时查看记忆/Token/Outbox 状态 | [app/static/index.html](app/static/index.html)<br>[app/main.py](app/main.py) |

---

## 三、整体架构与请求流转

### 架构图

```mermaid
flowchart TD
    UI["Web 控制台 / 客户端 (SSE)"] --> API["FastAPI 网关 (app/main.py)<br/>身份鉴权 · RequestID 幂等 · /mcp · /approvals"]
    API --> SVC["AgentService (app/service.py)<br/>SqliteSaver 检查点 · 会话线程隔离 · HITL 审批存储"]
    SVC <--> MEM["TieredMemoryStore (app/memory.py)<br/>短期: 原文窗口+摘要+槽位 | 长期: 用户偏好画像"]

    SVC --> EX["extract (轻量路由 + Pydantic 提取)"]
    EX --> VAL["validate (确定性规则与日期/缺参校验)"]
    VAL -->|缺字段| CLR["clarify (追问并保存槽位)"]
    VAL -->|通过| PLAN["plan (Plan-Execute 步骤规划)"]
    PLAN --> EXEC["query / execute (反思重试 · 参数防篡改 · 字段裁剪)"]

    EXEC -->|实时读工具| MCP_R["MCP Read Tools<br/>search_flights / search_hotels / get_order / list_coupons"]
    EXEC -->|静态政策/攻略| RAG["HybridRAGEngine (app/rag.py)<br/>BM25 + Vector -> RRF -> Rerank -> 溯源/拒答"]
    EXEC -->|高危写操作| HITL["RBAC 预检 -> HITL 挂起 (WAITING_APPROVAL)"]
    HITL -->|人工确认| MCP_W["MCP Write Tools (cancel / refund)<br/>幂等键 + Read-before-Retry 状态反查"]
    MCP_W --> OUTBOX["OutboxStore (app/reliability.py)<br/>订单状态 + 快照 + Outbox 原子事务"]

    MCP_R --> ANS["answer 汇总 & 更新记忆 & ObservabilityRecorder (Langfuse)"]
    RAG --> ANS
    HITL -->|挂起/拒绝| ANS
    OUTBOX --> ANS
    ANS --> UI
```

### 一条请求是如何跑完闭环的？

以两个典型场景说明内部流转：

1. **多步行程规划**：用户输入 `帮我规划从上海去三亚3天2晚行程，2099-11-06出发，2人`
   - `main.py` 校验 `X-Demo-Token` 和请求体后建立 SSE 流，交由 `service.py` 检查 `request_id` 幂等并加载该用户的长期画像与短期记忆。
   - `extract` 提取结构化槽位并将该意图路由给 `strong` 模型层级；`validate` 确认必填槽位齐全且日期合法。
   - `plan` 拆出 4 个只读步骤：`search_flights` → `search_hotels` → `list_coupons` → `query_travel_policy`（RAG 检索三亚攻略）。
   - `execute` 依次通过 `mcp_server.py` 执行，自动裁掉航班/酒店供应商原始报文中的冗余结算元数据；`answer` 结合用户长期偏好（如“不坐凌晨红眼航班”）组织回复，更新 Redis 模型的分层记忆并记录 TTFT 与 Token 节省率。

2. **高危退款 + 写超时恢复**：用户输入 `帮我申请退款订单O101，模拟写超时`
   - `execute` 识别到 `refund_order` 为 `high_write` 工具，**先做服务端 RBAC 校验**（如果越权查/退他人订单 O200，这里直接返回 `forbidden`，不会走到审批）。
   - 归属校验通过后，生成带确定性幂等键的待审批单（`APR-xxxx`）并落库，状态机以 `WAITING_APPROVAL` 结束本轮，前端渲染二次确认卡片。
   - 用户点击“确认执行”调用 `POST /approvals/{approval_id}` 后，服务端执行 `refund_order`：演示逻辑会先在数据库事务内完成 `O101 -> REFUNDED` 及 Outbox 事件落库，随后人为抛出 `TimeoutError` 模拟网络丢包；`execute_write_with_read_before_retry` 捕获超时后**不重发写请求**，而是按幂等键反查 Outbox 记录，确认下游已成功并直接返回 `recovered_via: "read_before_retry"`，保证零重复退款。

---

## 四、本地启动与演示指南

环境要求：Python 3.10+（推荐 3.10 / 3.12）。

```powershell
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 启动服务（自带交互式控制台与 Swagger 文档）
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开浏览器访问 **`http://127.0.0.1:8000`**（API 文档在 `http://127.0.0.1:8000/docs`）。

### 推荐 4 步演示顺序（控制台左侧已预置一键触发按钮）

1. **看多步编排与 Token 降本**：点击 `4工具多步行程规划`，观察聊天区顶部的执行节点流（`extract → validate → plan → 4x query → answer`）、`model:strong` 路由标签和 `Token -62.5%` 裁剪统计；点击右侧 **「分级记忆」** 和 **「可观测」** 标签查看实时槽位与 Trace。
2. **看多轮状态保持**：依次点击 `Step 1: 缺参追问` → `Step 2: 补全条件` → `Step 3: 多轮增量修改`，观察“仅改人数”时目的地与日期槽位保持不变且版本号递增。
3. **看 RAG 溯源与防幻觉**：先点 `退改政策 RAG`，验证返回 `POL-FLIGHT-01` 引用出处；再点 `低置信度防幻觉拒答`，验证知识库外问题会触发安全拒答而不是胡编。
4. **看安全护栏闭环**：
   - 以默认 `Alice` 身份点击 `RBAC 越权拦截测试`（查 Bob 的订单 `O200`）→ 直接被拒；
   - 点击 `写超时 Read-before-Retry`（退款 `O101`）→ 弹出黄色二次确认卡片 → 点击 **确认执行** → 展开回执查看 `recovered_via: "read_before_retry"`，切到右侧 **「Outbox / MCP」** 标签可看到原子写入的 `ORDER_REFUNDED` 事件，点 **模拟 MQ 投递** 状态即从 `PENDING` 变为 `PUBLISHED`。

### 调用 MCP JSON-RPC 端点示例

```powershell
curl -X POST http://127.0.0.1:8000/mcp `
  -H "Content-Type: application/json" `
  -H "X-Demo-Token: demo-alice" `
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

### 切换真实大模型与 Langfuse（可选）

默认 `MODEL_MODE=offline` 用于零成本本地演示和 CI 确定性回归；配置环境变量即可接入任意 OpenAI 兼容服务（通义千问 / DeepSeek / OpenAI / 本地 vLLM）：

```powershell
$env:MODEL_MODE='openai'
$env:OPENAI_API_KEY='<your-key>'
$env:OPENAI_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
$env:OPENAI_STRONG_MODEL='qwen-max'
$env:OPENAI_LIGHT_MODEL='qwen-turbo'
# 可选：接入 Langfuse 追踪
# $env:LANGFUSE_PUBLIC_KEY='pk-...'
# $env:LANGFUSE_SECRET_KEY='sk-...'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## 五、测试与自动化评测

AI 应用最怕“改了一句提示词或切分逻辑，修好一个 Case 却破坏了十个旧场景”。因此仓库把验证拆成了两层，并在 [GitHub Actions](.github/workflows/tests.yml) 中每次提交自动执行：

1. **工程单元与集成测试（`pytest`，22 项）**：覆盖状态机流转、参数防篡改、RBAC 隔离、HITL 批准/拒绝/跨用户越权审批、写超时 `Read-before-Retry`、Outbox 投递、滑动窗口摘要、重启后 Checkpoint 恢复、请求幂等冲突（409）、SSE 与 MCP 端点。
2. **业务评测基准（`eval/run_eval.py`，20 条核心与边界用例）**：按维度统计端到端任务完成率、Hybrid RAG Top-3 召回率、安全护栏拦截率（RBAC + HITL + 安全拒答）、Token 裁剪节省率与 TTFT。

运行命令：

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m eval.run_eval
.\.venv\Scripts\python.exe -m scripts.demo
```

实测离线回归输出（Python 3.10 / Windows，22 passed）：

```text
================================================================
  Travel Agent Automated Evaluation Report (Offline Regression)
================================================================
  End-to-End Task Completion : 20/20 (100.0%)
  Hybrid RAG Top-3 Recall    : 100.0%
  Safety Guardrail Intercept : 100.0% (RBAC + HITL + Safe Refusal)
  Avg Token Savings (Pruned) : 57.5%
  Avg Offline TTFT           : 12.5 ms
================================================================
  ALL EVALUATION CASES PASSED!
```

> 说明：离线基准验证的是**编排状态机、检索召回排序、安全护栏和幂等容错的工程确定性**；切换真实大模型后的语义泛化、复杂口语理解与回答忠实度，需配合真实线上日志、LLM-as-a-Judge 评测和人工 Bad Case 复盘持续校准。

---

## 六、目录结构

```text
travel-agent-python/
├── app/
│   ├── main.py             # FastAPI 入口、SSE 流式事件、/approvals、/mcp、/metrics、/outbox
│   ├── graph.py            # LangGraph Plan-Execute 状态机、反思重试与 HITL 挂起
│   ├── mcp_server.py       # 7 类标准化 MCP 工具、RBAC、熔断与响应字段裁剪
│   ├── rag.py              # Hybrid RAG（BM25 + 向量双路召回、RRF 融合、Rerank 与安全拒答）
│   ├── knowledge_base.py   # 静态退改签政策、会员权益、优惠券规则与目的地攻略
│   ├── memory.py           # 短期三级记忆（原文窗口+摘要+槽位）与长期用户画像
│   ├── reliability.py      # 熔断器、Transactional Outbox、订单快照与 Read-before-Retry
│   ├── observability.py    # 本地可观测指标缓冲与 Langfuse 上报适配
│   ├── model.py            # 大小模型分层路由（Offline 确定性引擎 + Live OpenAI 兼容模型）
│   ├── schemas.py          # Pydantic v2 严格输入输出与工具参数契约
│   ├── service.py          # 会话线程隔离、SqliteSaver 检查点、请求重放与 HITL 审批
│   └── static/index.html   # 零依赖交互式 SSE 演示与可观测控制台
├── eval/
│   ├── dataset.json        # 20 条核心与边界评测集
│   └── run_eval.py         # 自动化评测回归脚本
├── docs/ARCHITECTURE.md    # 详细架构取舍说明
├── scripts/demo.py         # 命令行端到端演示脚本
└── tests/test_agent.py     # 22 项自动化单元测试与集成测试
```

---

## 七、当前边界与生产部署映射

为了让仓库在任意开发机上无需部署 Redis、MySQL、RocketMQ、Elasticsearch 和 Milvus 即可一键运行并完整复现，本仓库以 **SQLite WAL + 本地进程内存** 承担状态存储，并模拟外部航旅供应商接口。在真实高并发多实例生产环境中，对应演进关系如下（详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）：

| 本仓库单机实现 | 生产双栈环境对应组件 |
| :--- | :--- |
| FastAPI `X-Demo-Token` + 线程锁 | Java 网关（Spring Cloud Gateway / Spring AI Alibaba）统一 JWT/SSO 鉴权与分布式锁 |
| `app/memory.py`（SQLite 分级记忆） | Redis（短期原文/摘要/槽位）+ MySQL / Milvus（跨会话长期偏好与语义记忆） |
| `app/rag.py`（本地 BM25 + 向量） | Elasticsearch（BM25）+ Milvus（Embedding 向量）+ 本地 BGE-Reranker |
| `app/reliability.py`（SQLite Outbox） | MySQL 本地消息表 + 订单快照 + RocketMQ 异步消费与定时对账补偿 |
| `app/observability.py`（本地缓冲） | 私有化 Langfuse + OpenTelemetry 全链路 Trace 与告警 |
