# 项目讲解顺序

1. app/schemas.py：Pydantic定义提取结构与工具参数，格式合法不等于业务合法。
2. app/model.py：offline为规则测试替身；openai模式通过LangChain接模型、结构化输出与工具绑定。
3. app/graph.py：StateGraph定义五个节点，校验后决定追问、查询或结束；追问结束本轮，下轮沿用已保存条件。
4. app/tools.py：模型只提出调用，服务端限制工具、检查参数与订单归属；接口status与业务order_state分别表达。
5. app/service.py：用户身份与会话一起生成thread_id；SQLite持久化检查点；稳定request_id识别一次提交的重试。
6. app/main.py：同步接口由FastAPI线程池执行；SSE发送进度、节点轨迹及结果，不冒充逐token流。
7. tests/test_agent.py：展示验证过程，尤其检查越权、中断恢复和请求重放。

## 三个工程取舍

- 保留模型理解与程序执行的边界：工具参数必须与校验后的条件一致。
- 从简单单进程开始：实例锁保证本例更新顺序，多进程需要更强协调机制。
- 先测试读操作：不把演示幂等或检查点误说成真实退款的资金安全保证。

## 可用于简历的事实

完成FastAPI、LangChain、LangGraph及Pydantic旅行Agent个人实践；验证需求澄清、工具调用、多轮条件修改、模拟异常与SQLite检查点恢复；提供可运行演示与14项自动化测试。说明这是个人实践，并且真实模型质量尚需接入后验证。

没有ES RAG、MCP、Java服务、真实航班或退款，不要由本项目反推这些能力已经实现。
