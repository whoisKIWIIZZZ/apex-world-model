"""大逃杀开局前把真人编成三人队，多出的人机移到有空位的队伍。

真客户端加载比人机补位慢，激活时各队往往已满；队伍出现 4 人会让服务端脚本报错并关服。
等待玩家阶段（状态 1）把真人编到一起；选英雄阶段（2）只拆散超员的队伍，之后不再动。

    python br_squads.py <server.sock> <agentlink.token> [真人总数]
"""

import json
import sys
import time

from agentlink import AgentLink

CODE = """
array rows; array<entity> humans; array<entity> bots;
foreach(entity p in GetPlayerArray()) { if (p.IsBot()) bots.append(p); else humans.append(p); };
if (GetGameState()<=2) {
    if (GetGameState()==1) for (int i=0;i<humans.len();i++) {
        int want=humans[i-i%3].GetTeam();
        if (humans[i].GetTeam()!=want) SetTeam(humans[i],want);
    };
    foreach(entity b in bots) {
        int t=b.GetTeam();
        if (GetPlayerArrayOfTeam(t).len()<=3) continue;
        int best=-1; int least=3;
        foreach(entity q in GetPlayerArray()) {
            int c=GetPlayerArrayOfTeam(q.GetTeam()).len();
            if (c<least) { least=c; best=q.GetTeam(); };
        };
        if (best!=-1) SetTeam(b,best);
    };
};
int most=0;
foreach(entity q in GetPlayerArray()) { int c=GetPlayerArrayOfTeam(q.GetTeam()).len(); if (c>most) most=c; };
foreach(entity h in humans) rows.append({name=h.GetPlayerName(),team=h.GetTeam(),alive=IsAlive(h)});
AgentLink_Reply(Agent_Json({rows=rows,bots=bots.len(),largest=most,state=GetGameState(),time=Time()}));
"""


def main():
    query = AgentLink(sys.argv[1], sys.argv[2])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    code, shown = " ".join(CODE.split()), None
    while True:
        try:
            now = json.loads(query(code)["reply"])
        except (OSError, RuntimeError, ConnectionError) as exc:
            # 地图还没载入，或服务端已关闭。
            query.stream = None
            now = dict(rows=[], error=str(exc)[:200])
        key = (now.get("state"), now.get("largest"), str(now["rows"]), now.get("error"))
        if key != shown:
            print(time.strftime("%T"), json.dumps(now, ensure_ascii=False), flush=True)
            shown = key
        if now.get("state", 0) > 2 and len(now["rows"]) >= count:
            return
        time.sleep(0.05 if now["rows"] else 1)


if __name__ == "__main__":
    main()
