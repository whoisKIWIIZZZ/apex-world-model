"""算出 sightlines.json 里各点之间沿导航网格的路程，写到 treks.json。开着一局、没在训练时运行：treks.py <帧目录>"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rcon import Rcon  # noqa: E402

spots, rcon = json.loads((HERE / "sightlines.json").read_text())["spots"], Rcon(str(Path(sys.argv[1]) / "rcon.sock"))
for x, y, z, *_ in spots:
    rcon.script(f"RL_Spot({x:.1f},{y:.1f},{z + 2:.1f})")
table = []
for n in range(len(spots)):
    for _ in range(3):
        rcon.script(f"RL_Treks({n},{n})")
        if line := next((x for x in rcon.lines(1.5) if x.startswith(f"RT{n}|")), None):
            break
    else:
        raise SystemExit(f"第 {n} 个点没有回应")
    table.append([int(v) for v in line.split("|")[1].strip(", \r\n").split(",")])
assert all(len(row) == len(spots) for row in table)
(HERE / "treks.json").write_text(json.dumps(table, separators=(",", ":")))
good = [v for row in table for v in row if v > 0]
print("能走到的比例", round(len(good) / (len(spots) * (len(spots) - 1)), 2), "最远", max(good))
