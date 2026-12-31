import json
import sys

from local_server_query import query

# 由本机控制进程通过 SSH 标准输入调用，不额外开放网络端口。
for line in sys.stdin:
    try:
        reply = query(line.strip())["reply"]
        data = (
            json.loads(reply)
            if reply
            else {"status": 502, "error": "AgentLink 未返回结果"}
        )
    except OSError:
        data = {"status": 503, "error": "靶场 AgentLink 不可用"}
    except (RuntimeError, ValueError, KeyError) as exc:
        print(str(exc)[:600], file=sys.stderr, flush=True)
        data = {"status": 502, "error": "服务端未接受指令"}
    print(json.dumps(data, ensure_ascii=False), flush=True)
