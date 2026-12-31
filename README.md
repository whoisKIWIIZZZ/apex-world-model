# Apex Simulator

[技术报告](https://whoiskiwiizzz.github.io/apex-world-model/) · [Windows 接口](simulator/player.py) · [Python 采样端](simulator/client.py) · [训练接口](simulator/rl/bridge.py) · [PPO](simulator/rl/train.py)

我们把 R5C 的本地单人靶场封装成实时交互环境。Windows 运行游戏客户端、本地服务端和输入采集服务。Linux 可以经 SSH 取得一次决策对应的 JPEG 和状态，返回下一步动作。只读采集可以完全在 Windows 上进行。

## 直接读取实验记录

Python 3.11+，只需标准库。在仓库根目录执行：

```bash
python3 simulator/rl/task.py assets/example.jsonl
```

[两局原始样本](assets/example.jsonl)包含第 192 局和第 398 局的初始状态与动作序列。脚本逐步重算奖励、最高净伤害和终止事件。第 192 局在 8.00 秒时超时，造成 197 点伤害。第 398 局在 2.70 秒时击杀目标，最后一次状态采样比死亡回调晚 0.20 秒。

- [episodes.csv](assets/episodes.csv)：全部 471 局的步数、拾取时间、伤害、击杀标记与用时，时间单位为秒。
- [trials.json](assets/trials.json)：全部回合的俯视轨迹。按 `columns` 解码各行，`time_cs` 和 `end` 以百分之一秒计。坐标取相对玩家起点的 `(-Δx, Δy)`，角度为 `180° − yaw`，`keys_mask` 第 i 位对应 `keys[i]`。目标死亡后其位置为空。
- 历史记录没有逐帧图像。新实验可用 `R5C_RECORD=1` 将 JPEG 和状态一起保存到本机。

## 搭建本地靶场

使用有权限的 R5C S31 本地安装，需包含 `.r5c/python/python.exe`、`.r5c/runtime/relay/local_server_query.py` 和可用的 AgentLink。游戏、服务端、登录凭据、模型权重均由使用者自行准备。仅在私人单人靶场中运行。

1. 在装有 Bash、[uv](https://docs.astral.sh/uv/) 和 `zip` 的开发机上执行 `cd simulator && bash build-player.sh`。脚本按 Windows x64、Python 3.14 安装依赖，生成 `.work/r5c-player-win64.zip`。将它解压到 Windows 当前用户独占的目录，保留 `deps/` 和 `rl/`。游戏自带的 Python 环境保持原样。
2. 在 Windows 启动 R5C，进入单人靶场 `mp_rr_canyonlands_staging_mu1`。参照自己的游戏键位修改解压目录中的 [controls.toml](simulator/controls.toml)。本实验用 `F` 拾取、鼠标左键开火、侧键 4 释放战术技能。
3. 在该目录的 PowerShell 中执行下列命令，将路径换成本机安装目录。保持这个窗口运行，取帧或执行动作时将游戏切回前台。

```powershell
$env:R5C_ROOT = 'C:\Games\R5C-S31'
.\start-player.cmd
```

服务只监听 `127.0.0.1:37139`。启动时核验本地客户端路径、进程创建时间和靶场路由，令牌写入解压目录的 `.work/player.auth`。该文件包含完整的 `Bearer …` 请求头值，仅限本次会话。游戏失去前台时停止按键和取帧。按 **F12** 停用本次会话，按 **Ctrl+C** 关闭服务。重新进入靶场后需重新启动服务。

## 只读采集

在解压目录打开另一终端，使用 Python 3.11+ 或安装内置的 Python。下列命令各采集 100 次，第二条同时保存每次请求得到的游戏画面。启动前可用 `Start-Sleep 3` 留出切回游戏的时间。

```powershell
python client.py --count 100 --interval 0.1
Start-Sleep 3; python client.py --count 100 --interval 0.1 --frames
```

每次采集写入独立的 `.work/captures/` 子目录，`samples.jsonl` 每行对应一次采样，`image` 为相对文件名。间隔是最小请求周期，实际时间以记录为准。脚本只读，不重置角色或发送输入。`state.input` 描述控制服务提交的动作，无法还原手动键鼠操作。

```python
from client import Player

with Player() as player:
    state = player.state()
    meta, jpeg = player.observation()
    print(state['time'], state['origin'], state['velocity'])
    print(meta['frame'], meta['captured_at_ns'], len(jpeg))
```

`state.time` 使用游戏服务端时钟，单位为秒。`query_started_ns`、`received_ns` 和 `captured_at_ns` 使用 Windows 系统时钟，单位为纳秒。先查询状态，再等待窗口新帧。两次读取独立完成，研究动作延迟时需保留各自的时间。

## HTTP API

前缀为 `http://127.0.0.1:37139/player/`。请求携带 `Authorization`，可直接使用 [Player](simulator/client.py) 读取本机令牌。JSON 接口用 `request`，二进制单帧用 `fetch`。HTTP 401 表示令牌失效，409 表示会话或动作条件不满足，422 表示参数错误。

| 方法与路径 | 内容 |
| --- | --- |
| `GET config` | 键位、滑铲时长和取帧参数 |
| `GET state` | 地图、服务端时间、角色句柄、位置 `origin`、眼位 `eye`、视角 `angles`、速度 `velocity`、着地、生命、护盾、前台和动作状态 |
| `GET frame.png` | 原分辨率 PNG，限游戏窗口 |
| `GET frame.jpg` / `GET stream.mjpg` | 单帧 JPEG / 连续 MJPEG，宽度、质量和帧率受配置控制 |
| `GET observation.jpg` | 全视野 384 × 216 JPEG，带帧编号、取帧时间、指令编号和状态 |
| `POST input` | JSON：`keys` 最多 8 个动作名或物理键，`ms` 为 16–5000，`dx`、`dy` 为 ±4096 内的相对鼠标位移，`wheel` 为 ±8 内的滚轮步数 |
| `POST slide` | 按配置连续执行冲刺和下蹲 |
| `POST release` | 取消动作并释放控制服务按下的键 |

```python
from client import Player

with Player() as player:
    command = player.request('input', {'keys': ['forward', 'left'], 'ms': 150, 'dx': 32})
    print(command['id'], command['status'])
```

`input` 在动作开始时返回。后续指令会替换未结束的动作，方向相反的键相互抵消。单帧响应头为 `X-Frame-Id`、`X-Captured-At-Ns`、`X-Width`、`X-Height`。`observation.jpg` 还返回 `X-Input-Id` 与 `X-Input-Status`，反映服务返回画面时的指令状态。

### 查看画面和控制独立 Bot

在仓库的 `simulator/` 安装 `python -m pip install -r requirements.txt`。本地运行 `python viewer.py` 后访问 `http://127.0.0.1:37140/`，可看直播、全屏和保存 PNG。预览服务默认从自身 `.work/player.auth` 读取令牌。如果与解压目录分开部署，可用 `R5C_PLAYER_DIR` 指向玩家服务所在目录。跨主机查看时，用 `python wasd.py --player` 经 SSH 转发玩家端口，并通过自己的私有 SSH 通道把会话文件放到预览端对应位置。令牌更新后重启预览服务。

独立 Bot 走本地服务端 SDK，需配置指向 Windows 的 SSH 别名 `range-windows`，远端登录 shell 为 Git Bash。可用 `R5C_SSH` 和 `R5C_RELAY` 指定别名及 `.r5c/runtime/relay` 的 Git Bash 路径。运行 `python wasd.py` 后，控制端仅监听 `127.0.0.1:37138`：

| 接口 | 行为 |
| --- | --- |
| `POST /bot` / `DELETE /bot` | 创建或移除本进程管理的 Bot |
| `GET /state` | 查询该 Bot 的位置、速度、视角和命令编号 |
| `POST /input` | 例如 `{"keys":["W","D"],"ms":350}`，支持 WASD 和 50–10000 毫秒持续时间 |
| `POST /release` | 提前终止移动 |

`python check_live.py` 会在空闲的本地靶场实际创建、移动和移除 Bot。训练场景要求只有玩家一个实体出现在玩家列表中，进入训练前请移除独立 Bot。

## 连接 Linux 实验端

1. 将本仓库放到 Linux 账户的 `~/apex-world-model`，安装 `netcat-openbsd`。为 Windows 配置专用 SSH 密钥，在 Linux `authorized_keys` 中给该公钥添加前缀 `restrict,command="bash apex-world-model/simulator/rl/connect.sh" `。路径相对于登录目录。Windows Git Bash 中为这个密钥设置独立的 SSH 别名 `range-trainer`，指定 `IdentitiesOnly yes`、`ControlPath none`。核实并保存主机公钥。仓库不需要任何 SSH 密钥文件。
2. 在 Linux 的 `simulator/rl/` 中启动下方采样程序或 PPO。`listen()` 创建私有 Unix socket，在 240 秒内接受一个 Windows 连接。
3. Windows 保持玩家服务运行，在解压目录的 Git Bash 中运行 `export R5C_ROOT='C:/Games/R5C-S31'` 和 `sleep 3; bash sim.sh`，随即切回游戏。可用 `R5C_TRAINER` 更改 SSH 别名。Windows 主动连接训练端，训练端无需访问 Windows 桌面或获得游戏凭据。

### 接入其他策略

在 Linux 的 `simulator/rl/` 运行。此例会重置**真实靶场**，执行一次前进并交互，随后释放输入和清理本局物品。使用单人场景，确保至少有一个空的主武器槽。

```python
from bridge import listen

with listen() as sim:
    initial, before = sim.reset()
    row, after = sim.step([1, 0, 0, 0])
    print(row['state']['time'] - initial['state']['time'])
    print(row['keys'], row['state']['picked'], row['done'])
```

- `preview()` 只请求新画面；`reset()` 和 `step(action)` 返回元数据字典及 JPEG 字节。`row['done']` 为真时需重新 `reset()`。四个整数按 [actions.py](simulator/rl/actions.py) 索引移动、水平鼠标位移、垂直鼠标位移、交互动作。`row['keys']` 为经过拾枪条件过滤后发出的按键。
- [Scene](simulator/scene.py) 负责生成和清理假人及拾取物、读取任务状态、注册死亡回调。任务行的 `state.pos`、`eye`、`angles` 属于玩家，`target`、`alive`、`hp`、`shield` 属于假人。`picked`、`clip` 描述训练武器。`credited` 由攻击者和武器伤害来源共同决定。
- 每步发送 JSON 行并读回 JSON 行及 `size` 字节的 JPEG。`submitted_ns`、`acknowledged_ns` 包围输入请求，`loop_ms` 从上次窗口取帧算到本次输入确认。游戏在通信和推理时继续运行。

### 视觉 PPO

Linux 端使用支持 BF16 的 CUDA GPU 和 Python 3.11，安装 [训练依赖](simulator/rl/requirements.txt)。按 [DINOv3](https://github.com/facebookresearch/dinov3) 的许可获取 ViT-B/16 LVD-1689M 权重，通过 `R5C_DINO` 指定本机 `.pth` 路径。在 `simulator/rl/` 执行：

```bash
python3 -m pip install -r requirements.txt
R5C_RECORD=1 bash launch.sh
```

`R5C_PYTHON` 可指定虚拟环境的解释器，`R5C_RESUME` 可指向自己的 `latest.zip`。视觉投影参数见 [vision.py](simulator/rl/vision.py)，实验使用 16:9 画面、`cl_fovScale=1.66` 和每个鼠标计数 0.0374°。变更游戏参数时需重新标定。

训练端用冻结的 DINOv3 编码当前和上一张画面。策略使用当前特征、特征差和视觉头预测。局间根据角色眼位、视角和假人位置构造视觉监督，更新策略及定位头。控制端根据实际拾取状态屏蔽无效交互。单局上限为 8 秒或 64 步。奖励为耗时的负值，首次拾取加 2，新增最高净伤害每 50 点加 1，击杀加 20，失败扣 8。

结果保存在 `runs/` 下的独立目录。`episodes.jsonl` 包含每局 `initial`、`steps`、`metrics`。`R5C_RECORD=1` 在局间写入初始帧和每步 JPEG，每行的 `image` 字段相对于运行目录。`best.zip` 记录跑出最短成功用时的策略，`latest.zip` 保存最近更新的参数。报告中的 471 局为一次续训的在线记录，未发布该次训练的初始检查点。

### 世界模型的数据接口

从 `simulator/rl/` 调用 [transitions](simulator/rl/task.py)。对启用了图像记录的新回合，可用运行目录和 `before['image']`、`after['image']` 读取真实前后帧。动作存在执行后的采样行，迭代器始终在同一回合内配对。

```python
import json
from pathlib import Path
from task import transitions

with Path('../../assets/example.jsonl').open(encoding='utf-8') as log:
    for line in log:
        for before, action, after, outcome in transitions(json.loads(line)):
            dt = after['state']['time'] - before['state']['time']
            print(before['frame'], action, dt, after['frame'], outcome.reward)
```

这里提供数据和实验接口。动作条件视觉预测尚未训练或评估。

## 使用范围

独立研究项目。Apex Legends 是 Electronic Arts 的商标。本项目与 EA、Respawn Entertainment 无隶属关系。网页使用的 [Source Sans 3](assets/source-sans-3-license.txt) 遵循 SIL Open Font License。
