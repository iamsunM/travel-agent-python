import sqlite3
import hashlib
import json
import threading
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from app.graph import build_graph
from app.model import build_model

class Conflict(Exception):
    pass

class AgentService:
    def __init__(self, path: str, model=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS requests (user TEXT, session TEXT, request TEXT, digest TEXT, result TEXT, PRIMARY KEY(user,session,request))")
        self.conn.commit()
        self.lock = threading.RLock()
        self.graph = build_graph(model or build_model(), SqliteSaver(self.conn))

    def config(self, user, session):
        thread = hashlib.sha256(f"{user}:{session}".encode()).hexdigest()
        return {"configurable": {"thread_id": thread}, "recursion_limit": 12}

    def turn(self, user, request):
        digest = hashlib.sha256(request.message.encode()).hexdigest()
        # 本地单进程示例：同一服务实例串行执行，防止会话覆盖。
        # 多进程部署需要数据库级请求抢占/会话版本控制，不可仅依赖此锁。
        with self.lock:
            key = (user, request.session_id, request.request_id)
            row = self.conn.execute("SELECT digest,result FROM requests WHERE user=? AND session=? AND request=?", key).fetchone()
            if row:
                if row[0] != digest:
                    raise Conflict("同一request_id不能用于不同消息")
                return {**json.loads(row[1]), "replayed": True}
            state = self.graph.invoke({"user": user, "message": request.message,
                    "result": {}, "answer": "", "missing": [], "trace": []}, self.config(user, request.session_id))
            result = {k: state.get(k) for k in ["stage", "conditions", "version", "answer", "result", "trace"]}
            result.update(session_id=request.session_id, request_id=request.request_id, replayed=False)
            self.conn.execute("INSERT INTO requests VALUES(?,?,?,?,?)", (*key, digest, json.dumps(result, ensure_ascii=False)))
            self.conn.commit()
            return result

    def state(self, user, session):
        with self.lock:
            snapshot = self.graph.get_state(self.config(user, session))
            return {"values": snapshot.values, "next": list(snapshot.next)}

    def resume(self, user, session):
        with self.lock:
            config = self.config(user, session)
            snapshot = self.graph.get_state(config)
            if not snapshot.values:
                raise KeyError("没有保存的会话")
            if snapshot.next:
                return self.graph.invoke(None, config)
            return snapshot.values

    def close(self):
        self.conn.close()
