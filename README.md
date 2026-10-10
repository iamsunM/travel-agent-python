# Travel Agent · 旅行任务编排与工具调用

基于 **FastAPI、LangChain、LangGraph 与 Pydantic** 构建的旅行助手，支持多轮需求澄清、航班查询、订单查询和异常处理。项目分别实现模型交互、流程状态与业务校验，提供可复现的执行轨迹和自动化测试。

独立工程实践，使用模拟航班与订单数据。模型层同时提供离线测试模式和真实模型适配模式。

## 功能概览

| 场景 | 系统行为 |
|---|---|
| 需求不完整 | 提取已有条件，追问出发地、日期和人数 |
| 多轮修改 | 更新条件并重新查询，保留其他已确认字段 |
| 航班查询 | 校验参数，执行工具，按交通总预算筛选结果 |
| 订单查询 | 校验服务端演示身份与订单归属，拒绝越权 |
| 工具异常 | 区分超时、空结果和权限拒绝 |
| 重复提交 | 相同请求ID复用已保存结果，不同内容返回冲突 |
| 中断恢复 | 读取SQLite中的会话状态和流程检查点 |
| 过程展示 | 输出状态变化、工具参数、工具结果与最终回答 |

## 交互示例

```text
用户：去三亚
助手：请补充：出发地、明确日期YYYY-MM-DD、人数

用户：从上海出发，2099-11-06，2人，交通总预算3000
助手：演示航班DEMO001，2人交通总价1600元。模拟数据，不可预订。

用户：改成3人
助手：演示航班DEMO001，3人交通总价2400元。模拟数据，不可预订。
```

上述为离线模式的实际演示路径，完整输出见[执行记录](demo-output.json.txt)。固定测试使用2099日期避免随时间过期，不代表真实售票窗口。

## 架构与关键设计

```mermaid
flowchart TD
    API[FastAPI请求入口] --> AUTH[身份与请求校验]
    AUTH --> EXTRACT[提取需求]
    EXTRACT --> VALIDATE[校验并合并条件]
    VALIDATE -->|缺字段| CLARIFY[追问并保存状态]
    VALIDATE -->|条件齐全| SELECT[生成工具调用请求]
    SELECT --> GUARD[工具范围、参数与权限检查]
    GUARD --> TOOL[模拟业务工具]
    TOOL --> ANSWER[组织回答]
    EXTRACT <--> DB[SQLite流程检查点]
    ANSWER --> OUTPUT[JSON结果与SSE事件]
```

### 模型理解与业务执行分离

模型提取需求、提出工具调用并组织回答；程序负责字段校验、订单权限、工具范围和预算过滤。工具参数必须与已校验条件一致，不能由模型私自修改日期、人数或订单。

对应代码：[模型适配](app/model.py)、[执行校验](app/tools.py)、[流程节点](app/graph.py)。

### 显式状态与条件分支

LangGraph组织 `extract → validate → clarify / query → answer` 五类节点。缺参时结束本轮，下一轮读取同一会话的条件继续处理。出行字段独立于聊天文本保存，变化时更新版本；用户身份和会话ID共同决定流程线程。

### 检查点与请求重放

`SqliteSaver`保存流程进度，测试覆盖重启后继续补全条件，以及查询节点开始前故障、重建服务后恢复。失败节点可能重新执行，检查点不替代外部操作的业务幂等。

用户、会话和请求ID组成唯一记录。网络重试复用原请求ID；主动发起新查询使用新ID，即使文字相同也重新处理。同一ID提交不同内容返回冲突。

### 可检查的执行轨迹

`trace`展示节点、条件变化、工具参数和结果，便于区分需求理解、检索/工具与回答环节的问题。SSE发送处理开始、节点轨迹和最终结果；当前轨迹在流程完成后输出，不是模型逐Token流。

## 技术与代码导航

| 模块 | 职责 |
|---|---|
| [main.py](app/main.py) | FastAPI入口、请求校验和SSE |
| [schemas.py](app/schemas.py) | Pydantic字段、类型与约束 |
| [model.py](app/model.py) | LangChain模型集成、结构化输出和工具绑定 |
| [graph.py](app/graph.py) | LangGraph状态、节点与条件分支 |
| [tools.py](app/tools.py) | 模拟航班、订单及服务端校验 |
| [service.py](app/service.py) | SQLite检查点、会话和请求重放 |
| [test_agent.py](tests/test_agent.py) | 流程、接口、权限及恢复测试 |

## 测试结果

本机离线测试：**14 passed**。

- 完整查询、缺参追问与多轮人数修改。
- 非法人数、预算不满足、工具超时和空结果。
- 本人订单、越权拒绝与跨用户会话隔离。
- 请求重放、内容冲突及跨重启结果复用。
- 条件持久化、查询节点中断后的检查点恢复。
- 模型建议参数偏离、FastAPI校验与SSE输出。

[验证记录](VERIFICATION.md)说明测试范围和环境。仓库提供[GitHub Actions配置](.github/workflows/tests.yml)，远程执行结果以Actions页面为准。

## 本地运行

需要Python 3.12。项目根目录下执行，Windows PowerShell示例：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.demo
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/docs`，使用请求头 `X-Demo-Token: demo-alice`。

| 接口 | 用途 |
|---|---|
| `POST /turn` | 一轮消息、结果与轨迹 |
| `POST /turn/events` | SSE处理事件 |
| `GET /sessions/{session_id}` | 保存状态和待执行节点 |
| `POST /sessions/{session_id}/resume` | 中断恢复或读取已完成状态 |

```json
{"session_id":"s1","request_id":"r1","message":"去三亚"}
```

下一轮沿用 `session_id`，更换 `request_id`。异常示例：`去超时`、`去无航班`；订单示例：`查询订单O100`、`查询订单O200`。

### 模型配置

默认离线模式使用确定性规则替身，无需密钥，用于复现测试，仅支持演示句式，不具备通用自然语言理解能力。

真实模式通过 `ChatOpenAI.with_structured_output` 和 `bind_tools`接入支持工具调用的模型：

```powershell
$env:MODEL_MODE='openai'
$env:OPENAI_API_KEY='<本机密钥>'
$env:OPENAI_MODEL='<已开通的模型名称>'
# 可选：OpenAI兼容服务地址
# $env:OPENAI_BASE_URL='https://your-provider.example/v1'
.\.venv\Scripts\python.exe -m scripts.demo
```

读取环境变量，不自动加载 `.env`。真实供应商调用和模型质量尚未纳入本次验证；Pydantic用于结构校验，不保证事实正确。

## 当前范围与演进方向

当前版本聚焦读工具和单进程运行。SQLite与实例锁用于本地状态管理，尚未实现多实例协调；图完成与请求结果写入之间存在故障窗口，不提供交易级exactly-once保证。

演示身份需要替换为正式认证后才能对外部署。后续可扩展会话级并发控制、RAG知识服务、事件重放与真实模型评测。本项目不执行真实订票、支付或退款。
