# 旅行Agent：Python个人实践

独立学习项目，使用**模拟业务数据**，不包含公司源码、生产接口或真实用户信息。对应简历中的Python个人实践，不代表公司项目或线上生产成果。

## 能力与代码位置

| 简历能力 | 实现 | 验证 |
|---|---|---|
| FastAPI接口 | app/main.py | 身份、请求校验、SSE测试 |
| LangGraph状态与分支 | app/graph.py | 缺参追问、完整查询、多轮修改 |
| LangChain模型和工具 | app/model.py、app/tools.py | 工具参数与执行轨迹 |
| Pydantic结构校验 | app/schemas.py | 非法人数、请求字段测试 |
| 持久化与恢复 | SqliteSaver与app/service.py | 重启保存条件、节点中断后恢复 |
| 请求重放 | request_id与数据库唯一约束 | 同一ID重复返回，改内容报冲突 |
| 工具错误 | 模拟超时、无结果、权限拒绝 | 不把失败表达为成功 |
| 可演示、可测试 | scripts/demo.py、tests | 输入、状态、参数、结果完整轨迹 |

## 快速开始

需要Python 3.12。PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.demo
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000/docs 。`/turn`输入如下，Header设置`X-Demo-Token: demo-alice`：

```json
{"session_id":"s1","request_id":"r1","message":"去三亚"}
```

第二轮仍用s1，但使用新请求ID r2：

```json
{"session_id":"s1","request_id":"r2","message":"从上海出发，2099-11-06，2人，交通总预算3000"}
```

第三轮r3：`改成3人`。模拟超时使用`去超时`，模拟空结果使用`去无航班`。订单示例`查询订单O100`；alice查询O200应被拒绝。

离线模式是规则解析的**测试替身，不是语言模型**，仅支持这些明确句式；它不理解所有自然语言。2099日期是避免测试随时间过期的固定样例，不代表真实售票窗口。

## 接真实模型

```powershell
$env:MODEL_MODE='openai'
$env:OPENAI_API_KEY='在本机填入，不提交到GitHub'
$env:OPENAI_MODEL='你已开通且支持工具调用的模型名称'
# 可选：你授权使用的OpenAI兼容服务
# $env:OPENAI_BASE_URL='https://供应商地址/v1'
.\.venv\Scripts\python.exe -m scripts.demo
```

真实模式使用`ChatOpenAI.with_structured_output`提取条件、`bind_tools`提出工具调用。程序检查工具及参数后执行，并生成回答。实际调用会发送输入并产生费用；使用模拟输入。`.env.example`只是变量示例，程序通过环境变量读取，不自动加载.env。

## 流程

```mermaid
flowchart TD
    A[用户请求] --> B[模型提取需求]
    B --> C[程序校验条件]
    C -->|缺字段| D[追问并结束本轮]
    C -->|齐全| E[模型建议工具调用]
    E --> F[服务端参数与权限检查]
    F --> G[执行模拟工具]
    G --> H[生成回答]
```

新一轮读取同一thread的条件，人数变化后重新查询。每轮trace展示节点输入变化、参数和结果。SQLite保存检查点；失败节点可能重新运行，不能承诺所有已执行工具永远不重复。测试模拟的是查询节点开始前异常，再重建服务从checkpoint继续。

## 已知边界（面试时要讲清）

- 不包含Java项目、ES RAG、真实退款、MCP、Outbox或RocketMQ；这些是公司/后端部分，不属于本简历的Python实践覆盖范围。
- 单进程演示使用实例锁串行执行，避免会话更新冲突；不能直接多worker上线。重启后可读取状态，但不是多实例生产调度系统。
- 请求ID重放只保证已保存结果的重用。图完成与请求结果写入之间崩溃仍存在重复执行窗口，不提供交易级exactly-once保证。
- 同一消息的新请求ID会重新查询；内容相同不表示同一业务操作。
- `X-Demo-Token`为公开演示身份，必须替换为真实认证后才可部署。默认绑定本机。
- SSE先发送进度，再输出已完成的节点轨迹和结果，不是模型逐token流，也没有事件断线重放。
- 真实模型结果仍可能错误；Pydantic只校验结构，不能保证事实。成功结果生成后应进一步做质量评测。
- 本项目支持读工具，不执行真实取消、付款和退款。

## GitHub上传

上传app、tests、scripts、README、requirements两个文件和.github工作流；不要上传.venv、data、.env、日志或真实凭据。可以在本目录初始化Git，先检查`git status --short`再提交。项目没有放入你的电话、邮箱或简历PDF。

## 官方参考

- https://docs.langchain.com/oss/python/langgraph/overview
- https://docs.langchain.com/oss/python/langgraph/persistence
- https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel
- https://docs.pydantic.dev/latest/
- https://fastapi.tiangolo.com/
