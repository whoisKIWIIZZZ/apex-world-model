"""听懂文字购物指令："buy lstar"、"买把平行步枪再来个电池" → 该按菜单第几类、第几个。

冻结的多语言 MiniLM（paraphrase-multilingual-MiniLM-L12-v2，在 R5C_TEXT 目录里）把指令和每件商品的说明变成向量，
两个小投影把它们放进同一空间，点积最大的就是要买的。句子里直接出现名字时按名字认，模型只管打错字和没见过的说法。训练：python orders.py fit <输出>；试用：python orders.py ask <存档> "buy lstar" …
"""

import json
import os
import random
import re
import sys
from pathlib import Path

import torch
from torch import nn

MODEL = os.environ.get("R5C_TEXT", "")
SMG, AR, LMG, SHOTGUN, PISTOL, SNIPER, HEAL, NADE = "smg", "assault rifle", "light machine gun", "shotgun", "pistol", "sniper rifle", "healing item", "grenade"
# (菜单第几类, 第几个, 内部名, 价格, 种类, 叫法…)；前 20 项与 shop.GUNS 一一对应
GOODS = [
    (1, 1, "mp_weapon_semipistol", 0, PISTOL, "p2020", "P-2020", "小手枪"), (1, 2, "mp_weapon_autopistol", 350, PISTOL, "re45", "RE-45", "re 45 auto", "自动手枪"), (1, 3, "mp_weapon_wingman", 1000, PISTOL, "wingman", "wing man", "小帮手"),
    (2, 1, "mp_weapon_shotgun_pistol", 400, SHOTGUN, "mozambique", "mozam", "莫桑比克"), (2, 2, "mp_weapon_shotgun", 1500, SHOTGUN, "eva8", "EVA-8", "eva 8 auto", "EVA霰弹枪"), (2, 3, "mp_weapon_mastiff", 1500, SHOTGUN, "mastiff", "獒犬"), (2, 4, "mp_weapon_energy_shotgun", 1500, SHOTGUN, "peacekeeper", "peace keeper", "pk", "和平捍卫者"),
    (3, 1, "mp_weapon_alternator_smg", 1250, SMG, "alternator", "转换者"), (3, 2, "mp_weapon_volt_smg", 1700, SMG, "volt", "电能冲锋枪"), (3, 3, "mp_weapon_r97", 1700, SMG, "r99", "R-99", "r 99", "R99冲锋枪"), (3, 4, "mp_weapon_pdw", 1700, SMG, "prowler", "猎兽"),
    (4, 1, "mp_weapon_energy_ar", 2500, AR, "havoc", "哈沃克"), (4, 2, "mp_weapon_lstar", 2500, AR, "lstar", "L-STAR", "l star", "L-STAR能量机枪"), (4, 3, "mp_weapon_hemlok", 3500, AR, "hemlok", "hemlock", "赫姆洛克"), (4, 4, "mp_weapon_vinson", 4000, AR, "flatline", "flat line", "平行步枪"), (4, 5, "mp_weapon_rspn101", 4000, AR, "r301", "R-301", "r 301 carbine", "R301卡宾枪"),
    (5, 1, "mp_weapon_esaw", 4000, LMG, "devotion", "专注"), (5, 2, "mp_weapon_lmg", 4000, LMG, "spitfire", "spit fire", "喷火", "喷火轻机枪"),
    (6, 1, "mp_weapon_dmr", 5000, SNIPER, "longbow", "long bow", "长弓"), (6, 2, "mp_weapon_defender", 5000, SNIPER, "charge rifle", "chargerifle", "充能步枪"),
    (7, 1, "mp_weapon_frag_grenade", 1000, NADE, "frag", "frag grenade", "破片手雷"), (7, 2, "mp_weapon_grenade_emp", 1000, NADE, "arc star", "arcstar", "电弧星", "电弧星手雷"), (7, 3, "mp_weapon_thermite_grenade", 1000, NADE, "thermite", "thermite grenade", "铝热剂"),
    (7, 5, "health_pickup_combo_large", 1000, HEAL, "shield battery", "battery", "batt", "shield recharge", "电池", "大电", "护盾电池"), (7, 6, "health_pickup_health_large", 1000, HEAL, "med kit", "medkit", "health kit", "health pack", "医疗箱", "大药", "药水", "血包"),
]  # fmt: skip
TITLES = [f"{g[5]}, also called {' or '.join(g[6:]) or g[5]}, a {g[4]}" for g in GOODS]
SAY = ["{}", "buy {}", "buy a {}", "get {}", "get me a {}", "I want the {}", "pick up the {}", "purchase {} now", "grab {}", "please buy {}", "we need a {}", "{} please", "go {}", "buy the {} this round", "买{}", "买一把{}", "给我{}", "来个{}", "我要{}", "去买{}", "请买{}", "拿{}", "这局用{}", "整个{}", "搞个{}", "来点{}", "弄把{}", "帮我拿{}", "想要{}"]
UNSEEN = ["take the {} for this fight", "can you buy {} for me?", "your gun is {}", "next round use {}", "{} is what you should have", "帮我买个{}吧", "下一回合换{}", "能不能买{}", "帮我整个{}", "我想用{}"]  # 只用来检验


CHAT = ["hello there", "nice shot", "push left", "let's go", "wait for me", "what is the score", "good game", "enemy behind you", "reload now", "how are you", "the weather is nice", "stop shooting", "follow me", "I am low", "who won", "turn around", "don't buy anything", "save your money", "今天天气不错", "你好", "打得好", "往左边走", "等等我", "比分多少", "敌人在后面", "快换弹", "跟着我", "谁赢了", "别买东西", "省点钱", "撤退", "我没血了", "一起上", "这局好难", "你在哪"]
CHAT_UNSEEN = ["hi everyone", "go right", "well played", "what time is it", "cover me", "he is on the roof", "大家好", "往右走", "几点了", "掩护我", "他在楼顶", "下一局再来", "今天吃什么", "加油"]
NOTHING = len(GOODS)  # 听不懂，或者不是在说买东西


class Ear(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.ask = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128))
        self.item = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128))

        self.chat = nn.Linear(128, 1)

    def forward(self, asked, goods):
        unit = nn.functional.normalize
        asked = self.ask(asked)
        return torch.cat((20 * unit(asked, dim=-1) @ unit(self.item(goods), dim=-1).T, self.chat(asked)), 1)


class Text:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.words = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.net = AutoModel.from_pretrained(MODEL, local_files_only=True).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, lines):
        x = self.words([t.lower() for t in lines], return_tensors="pt", padding=True)
        mask = x["attention_mask"][..., None]
        return (self.net(**x).last_hidden_state * mask).sum(1) / mask.sum(1)


def typo(name, rng):
    """打错一个字母：漏掉、重复或与后一个交换。"""
    k = rng.randrange(len(name) - 1)
    return rng.choice((name[:k] + name[k + 1 :], name[:k] + name[k] + name[k:], name[:k] + name[k + 1] + name[k] + name[k + 2 :]))


def lines(shapes, rng, slips):
    out = []
    for n, g in enumerate(GOODS):
        for name in g[5:]:
            for shape in shapes:
                out.append((shape.format(name), n))
                out += [(shape.format(typo(name, rng)), n) for _ in range(slips) if len(name) > 4]
    return out


def score(ear, goods, asked, truth):
    with torch.no_grad():
        return (ear(asked, goods).argmax(1) == truth).float().mean().item()


def fit(path):
    torch.manual_seed(0)
    rng, text = random.Random(0), Text()
    goods = text(TITLES)
    sets = {k: lines(s, rng, n) for k, s, n in (("train", SAY, 2), ("new wording", UNSEEN, 0), ("new wording + typo", UNSEEN, 1))}
    sets["new wording + typo"] = [x for x in sets["new wording + typo"] if x not in sets["new wording"]]
    sets["train"] += [(t, NOTHING) for t in CHAT for _ in range(12)] + [(s.format(rng.choice(CHAT)), NOTHING) for s in ("{}!", "ok {}", "{}吧") for _ in range(40)]
    sets["chat (unseen)"] = [(t, NOTHING) for t in CHAT_UNSEEN]
    data = {k: (torch.cat([text([t for t, _ in v[i : i + 256]]) for i in range(0, len(v), 256)]), torch.tensor([n for _, n in v])) for k, v in sets.items()}
    ear = Ear(goods.shape[1])
    tune = torch.optim.AdamW(ear.parameters(), 1e-3, weight_decay=0.05)
    x, y = data["train"]
    for _ in range(1500):
        k = torch.randint(len(x), (256,))
        loss = nn.functional.cross_entropy(ear(x[k], goods), y[k])
        tune.zero_grad()
        loss.backward()
        tune.step()
    ear.eval()
    print({k: (len(v[1]), round(score(ear, goods, *v), 3)) for k, v in data.items()})
    # 实际用法：先认名字，再用模型，把握不到 0.6 的不买
    for k in ("new wording", "new wording + typo", "chat (unseen)"):
        p = ear(data[k][0], goods).softmax(1)
        picks = [named(t) if named(t) is not None else int(q.argmax()) if q.max() >= 0.6 else NOTHING for (t, _), q in zip(sets[k], p)]
        truth = [n for _, n in sets[k]]
        print(k, "对", round(sum(a == b for a, b in zip(picks, truth)) / len(truth), 3), "买错", round(sum(a not in (b, NOTHING) for a, b in zip(picks, truth)) / len(truth), 3))
    torch.save(dict(ear=ear.state_dict(), goods=goods), path)


SPLIT = re.compile(r"\s+(?:and|then|plus)\s+|[,，、;；+&]|再来|然后|还有|以及|和(?!平)|[跟再]")


REFUSE = re.compile(r"别买|不买|不要|别拿|don't|do not|\bno\b", re.I)


# 只说了种类时买哪件
KINDS = {"狙": "longbow", "sniper": "longbow", "冲锋枪": "r99", "smg": "r99", "霰弹枪": "peacekeeper", "喷子": "peacekeeper", "shotgun": "peacekeeper", "机枪": "spitfire", "lmg": "spitfire", "步枪": "r301", "rifle": "r301", "手枪": "wingman", "pistol": "wingman", "雷": "frag", "grenade": "frag", "药": "med kit", "heal": "med kit", "盾": "shield battery", "shield": "shield battery"}
TWO = re.compile(r"[两二2俩]|\btwo\b", re.I)


def named(order):
    """句子里直接出现了哪件商品的名字（取最长的），没有为 None。"""
    order, best = order.lower(), (0, None)
    for n, g in enumerate(GOODS):
        for name in g[5:]:
            edge = (r"(?<![a-z0-9])", r"(?![a-z0-9])") if name.isascii() else ("", "")
            if len(name) > best[0] and re.search(edge[0] + re.escape(name.lower()) + edge[1], order):
                best = (len(name), n)
    if best[1] is None:
        return next((n for word, name in KINDS.items() if word in order for n, g in enumerate(GOODS) if g[5] == name), None)
    return best[1]


class Orders:
    def __init__(self, path):
        saved = torch.load(path, weights_only=True)
        self.goods, self.text = saved["goods"], Text()
        self.ear = Ear(self.goods.shape[1]).eval()
        self.ear.load_state_dict(saved["ear"])

    @torch.no_grad()
    def __call__(self, order):
        """返回 (GOODS 的下标, 把握)。把握低于约 0.5 时不要照办。"""
        if REFUSE.search(order):
            return NOTHING, 1.0
        if (n := named(order)) is not None:
            return n, 1.0
        p = self.ear(self.text([order]), self.goods).softmax(1)[0]
        return int(p.argmax()), float(p.max())

    def each(self, order):
        """一句话买几样：按“和、再来、and、逗号”拆开逐个听。"""
        return [(part.strip(), *self(part.strip())) for part in SPLIT.split(order) if part and part.strip()]

    def goods_for(self, order, sure=0.6):
        """要买的东西 [(类别, 第几个, 内部名, 价格), …]：最多一把枪，药和手雷合计最多五件。没听懂的部分忽略。"""
        got = [GOODS[n][:4] for part, n, p in self.each(order) if n != NOTHING and p >= sure for _ in range(1 + bool(GOODS[n][0] == 7 and TWO.search(part)))]
        return [g for g in got if g[0] < 7][:1] + [g for g in got if g[0] == 7][:5]


if __name__ == "__main__":
    if sys.argv[1] == "tell":  # python orders.py tell <帧目录> <all 或玩家编号> "买把平行步枪再来个电池"
        folder, who, order = sys.argv[2:5]
        path = Path(folder) / "orders.json"
        told = json.loads(path.read_text()) if path.exists() else {}
        told.update({str(n): order for n in (range(1, 7) if who == "all" else [int(who)])})
        path.with_suffix(".new").write_text(json.dumps(told, ensure_ascii=False))
        path.with_suffix(".new").replace(path)
    elif sys.argv[1] == "fit":
        fit(sys.argv[2])
    else:
        hear = Orders(sys.argv[2])
        for order in sys.argv[3:]:
            for part, n, sure in hear.each(order):
                if n == NOTHING:
                    print(f"{part!r} → 不是购物指令（把握 {sure:.2f}）")
                    continue
                print(f"{part!r} → {GOODS[n][5]}（{GOODS[n][3]} 块，菜单 {GOODS[n][0]}-{GOODS[n][1]}，把握 {sure:.2f}）")
