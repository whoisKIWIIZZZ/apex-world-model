# 项目概述（给接手的 agent）

把 R5C（Apex S31 客户端 + 本地专服）的私人靶场改造成可编程模拟器，用于视觉强化学习和 Game World Model。
接口用法见 [README.md](README.md)，本文说明结构、约束、已知事实和未完成的工作。
若存在 `.work/OPS.md`，其中有主机、路径和运维约定；该文件不入库。

## 边界

- 只在私人本地服务端上运行，不连接官方服务器。
- 不绕过启动器登录、服务端脚本密钥和 `.r5c/manifest.json` 校验。我们的代码放在 R5C 安装目录之外。
- R5C 的运行时源码、游戏文件、令牌、模型权重不进仓库。本仓库是公开的。

## 进程与端口

```
R5CLauncherRust.exe（登录）
└ .r5c/runtime/r5c.py → launcher/session.py（会话锁、票据、校验）
  ├ launcher/client.py → r5apex_dx12.local.exe + s31_bootstrap_probe.dll
  └ relay/coordinator.py
    ├ r5apex_ds.exe            UDP 37132；AgentLink TCP 37019
    └ relay/session_relay.py   UDP 37131，S31 客户端 ↔ S3 服务端协议转换
```

AgentLink 在服务端执行 Squirrel 脚本，是读取状态、生成实体和判定奖励的唯一途径。
每次启动的证据在 `.r5c/logs/<时间>-<id>/`：`client/bootstrap.log`、`coordinator/*receipt.json`、`native-route-state.txt`。

| 我们的代码 | 作用 |
| --- | --- |
| `simulator/player.py` | Windows 服务，127.0.0.1:37139：状态、取帧、输入 |
| `game_window.py` / `frames.py` / `game_input.py` | 会话核验 / WGC 抓窗 / SendInput，要求游戏在前台 |
| `scene.py` | 用 AgentLink 摆放假人和枪、读取任务状态 |
| `arena.py` → `rl/bridge.py` | Windows 主动经 SSH 连到训练端 Unix socket |
| `rl/train.py`、`rl/vision.py` | 冻结 DINOv3 ViT-B/16 + SB3 PPO |
| `second_client.py` | 附加客户端加入同一局（见下） |
| `duel.py`、`duel_scene.py` | 双人对战：两个附加客户端的输入、取帧、出生点与胜负 |
| `rl/duel_train.py`、`rl/duel_task.py` | 双人自博弈训练，网络与 `train.py` 相同 |
| `linux/` | 无显示器取帧的 Vulkan layer 和读取端 |

## 当前训练任务和它的 prior

出生点、朝向固定；喷火轻机枪生成在玩家前方 58 单位；假人在 180 单位外，仅横向偏移 ±18。
动作是 4 个离散头（移动 12 × 水平 9 × 垂直 7 × 触发 4），单局 8 秒 / 64 步。
奖励：−用时，首次拾取 +2，每 50 净伤害 +1，击杀 +20，失败 −8。
此外控制端在拾枪前屏蔽开火、拾枪后屏蔽交互；视觉头的监督使用特权位置。
因此 471 局的结果只说明固定场景可学，不能说明会找枪、会导航或能泛化。

## Linux（Wine）

游戏只有 Windows DX12 版本，Linux 上没有原生替代；Proton 也是 Wine。虚拟机需要整卡直通和 root。

1. **启动崩溃 0xC0000005 / 60 秒 loopback 超时**：同一原因。客户端用分配类型 `0x3004` 调 `VirtualAlloc`，
   Windows 忽略未公开的 0x4，Wine 11 返回 `STATUS_INVALID_PARAMETER`，随后向空指针 memset。
   修复是让 Wine `ntdll.so` 的类型掩码放行 0x4：`41f7c7ffcfc7ff` → `41f7c7fbcfc7ff`，全文件唯一匹配。
2. **无头环境建不了 swapchain（vr -3）**：Weston headless 与 NVIDIA 535 不能呈现。
   `linux/offscreen_layer.c` 用普通图像代替 swapchain，把帧写进共享内存，`linux/frames_shm.py` 读取。
   不需要窗口焦点，也不经过图像编码。
3. 该 layer 不能提供 `GetPhysicalDeviceProcAddr`，否则 loader 1.3.204 + NVIDIA 535 会在 Wine 查询新函数时崩溃，
   表现为 explorer 持锁卡死、游戏停在 `ATTACH`。
4. 32 位 Wine 进程无法加载 64 位 layer，只给 64 位游戏设置它。
5. Wine 11 建的目录联接读不到内容，附加客户端的资源目录用 `linux/link_client.sh`。
6. Wine 子进程新增的环境变量不进 Unix 环境。`OFFSCREEN_FRAMES` 以 `/` 结尾时，layer 按程序目录名区分客户端。

编译：`gcc -O2 -fPIC -shared -fvisibility=hidden -I<Vulkan-Headers>/include -o liboffscreen_layer.so offscreen_layer.c -lpthread`
启用：`VK_LAYER_PATH=<目录> VK_INSTANCE_LAYERS=VK_LAYER_R5C_offscreen OFFSCREEN_FRAMES=/dev/shm/<目录>/`

## 多开：两个客户端进同一局

R5C 默认不支持，原因有三：启动器用互斥锁限制单实例；探针 DLL 把端口写死为 37131；
中转程序只服务一个对端，且 UID 固定为 9900000031。

`second_client.py` 不动第一个客户端。附加客户端使用独立的程序目录，在它自己的进程内存里把端口改为 37141，
再启动一个独立的中转进程，以 UID 9900000032 接入同一个 37132 服务端。中转模块从 R5C 安装目录导入，只在该进程内覆盖路径。

```powershell
# 先用启动器正常登录并进入靶场，再运行：
<游戏目录>\.r5c\python\python.exe -B -X utf8 second_client.py join --game <游戏目录> --name Player2
```

它会打印会话目录。为某个客户端单独启动接口时设置：

| 变量 | 含义 |
| --- | --- |
| `R5C_SESSION` | 该客户端的会话目录；不设则取启动器最新会话 |
| `R5C_PLAYER` | 玩家名；同局多人时第一个客户端必须设置 |
| `R5C_PLAYER_PORT` | 接口端口，默认 37139；令牌文件随端口区分 |
| `R5C_SHARED=1` | 允许 `scene.py` 在多人局运行；两个任务的摆放位置需自行错开 |

附加客户端**不需要在前台**：`second_client.py` 在它自己的进程内存里放宽了 DLL 的命令队列，
`Console(路径).send("+forward", "+attack")` 可执行任意控制台命令（单行 ≤ 63 字符，探针每 20 ms 只读最新一行）。
转视角用服务端 `SnapEyeAngles`；后退是 `+backward`。启动器登录的主客户端没有这个队列，仍只能用前台键鼠。
附加客户端每次启动都会沿用主客户端的设置、装备、靶场设置和外观（`inherit_profile`）。
第二名玩家在场时，第一个客户端的装备保存会暂停，这是原中转程序的行为。

### 两个容易误判的地方

- **realm**：靶场给每支队伍一个独立 realm，同一服务端里不同 realm 的玩家互相看不见。玩家列表里有两个人不等于能见面。
  `second_client.py` 加入后会把新玩家放进第一名玩家的队伍和 realm，并用 `DoesShareRealms` 核对。
- **桌面会话**：从 SSH 终端启动的游戏在 Windows 会话 0，没有显示器，会在 `EnumOutputs`（0x887A0022）后崩溃。
  `second_client.py` 会自动经计划任务转到登录用户的桌面。

### 双人对战训练

主客户端登录并进入靶场，再加入编号 2、3 的附加客户端；训练端运行 `rl/duel.sh`，Windows 登录桌面内运行
`duel.py --leader <主号玩家名> -- <连接训练端的命令>`（需要 `R5C_ROOT` 和取帧依赖）。

- 每回合双方在蓝色集装箱（x −1270…−1040，y 1065…1160）两端出生并交换左右，12 秒或一方被打空为止。
  致命一击在伤害回调里归零并记为失败，不会真的死亡。只有对手造成的伤害有效。
- 奖励：伤害差 / 50；胜 +10，负或平 −10；每回合首次看到对手 +1。定位头训练时使用特权坐标，策略只看画面。
- **友军伤害**只能由队长切换（`UCB_SV_FRSetting_FriendlyFire_Toggle`），状态读不到，每次重开靶场都会复位；
  带参数的 `UCB_SV_FRSetting_FriendlyFire` 会把它关掉。`duel.py` 启动时和每 25 回合用实弹检查。
- `augment_infinite_ammo` 能装上，但实测换弹仍消耗备弹，所以每回合把备弹补到 200。
- 视场角：附加客户端实测 1.869 弧度，焦距 106.4（`R5C_FOCAL`）；`vision.py` 默认的 89.6 对应 1.66，客户端实际会限制到 1.55。
- 友军伤害打开后，客户端把对方当敌人显示，不再有透墙的名字和轮廓。

**推荐在 Linux 上跑**（`linux/duel_env.py` + `rl/duel_local.sh`），不占桌面：

- 决策与服务端 20 Hz 时钟锁步，约 20 步/秒（Windows 经网络约 4 步/秒）；画面 60 fps 走共享内存，键鼠约 60 Hz。
- 服务端查询经 `linux/agentlink.py`，沙箱用 Unix socket 转发 TCP 37019。查询会阻塞到下一个时钟才返回。
- 开局约 0.5 秒用 `Highlight_SetEnemyHighlight` 显示对手红色轮廓；友军伤害打开时 Friendly 版本无效。
- 服务端记录的视角比画面晚 30–60 ms，直接做定位标签会偏。`Hands.view()` 按已发送的鼠标计数推算每帧视角，
  延迟在启动时和每 40 回合自动标定，后坐力造成的漂移用服务端读数校正（实测残差 2° 以内）。
- `R5C_TURN=1/3`：一步从 150 ms 变为 50 ms，每步转角同比缩小。视场角 2.093 弧度，`R5C_FOCAL=83.27`。
- 直播（只看不控制）：查看器的 `/watch`，约 30 fps。首页 `/` 点击画面会接管键鼠，训练时不要用。

### 60 Hz 实时版（当前使用）

`linux/realtime_env.py` + `rl/duel_realtime.py`，用 `rl/duel_realtime.sh` 启动。上面的锁步版保留作对照。

- 每 1/60 秒取双方最新画面、推理一次、发一次键鼠。服务端仍只有 20 Hz，由后台线程读取，伤害计入读到时的那一步。
- 实测每步中位 16.7 ms、95% 为 18.8 ms，画面到出手约 33 ms。一号客户端出帧不足 60，约 15% 的步用到重复帧。
- 要独占一张显卡：编码两幅 768×432，空闲 4090 约 8 ms，与游戏同卡约 16 ms，达不到 60 Hz。
- 输入 768×432（`R5C_SCALE=2`，patch 27×48），是原来的两倍；`R5C_TURN=1/9` 保持角速度不变，
  `R5C_GAIN=0.3` 防止画面延迟造成瞄准过冲。
- 出生点改到箱子北侧空地，相距 180–340，相对而立（`DuelScene.spawns(near=True)`）；头几回合双方几乎一直互相可见，隔箱时约 20%。
- 移动每 6 帧、扳机每 3 帧重选一次，其余帧不计入该头的概率；转动每帧都选。
- `aim_error_deg` 在训练该批数据之前测量，是判断“有没有看准人”的主要指标。

**声音（未接入）**：沙箱里用独立的 PulseAudio 空设备，Wine 程序的声音能录到且左右声道分开。
游戏本身未测：两个客户端启动时没有声音设备，加载的是 winealsa，预计要重启才会换。
接入时每个客户端用一个空设备（启动前设 `PULSE_SERVER` / `PULSE_SINK`），取最近约 0.5 秒的双声道频谱作为额外输入。

### Linux 的 GPU 挂起（已解决）

环境：NVIDIA 535.274、原版 vkd3d-proton 2.13、不设 VKD3D 开关。
游戏用 ExecuteIndirect 画世界几何，vkd3d 把它转成 `VK_NV_device_generated_commands`，该驱动一执行就挂起（Xid 109）。
`linux/offscreen_layer.c` 在录制时从已映射内存读出绘制参数，改发普通绘制。换 vkd3d 2.10、2.12 无效；关掉该扩展会缺地形和建筑。
同一插件在创建管线遇到显存不足（`vr -2`）时等待重试，否则会在 `d3d12core` 内空指针崩溃。
`linux/input_agent.py` 发键前要先 `SwitchDesktop`，否则 Wine 以 WinError 5 拒绝。

Linux 侧多客户端的组成：每个客户端占一个 Wine 虚拟桌面（c1、c2…），各有焦点；`linux/input_agent.py` 在 Wine 内发键鼠，
`linux/clients.py` 是训练端接口，`linux/viewer.py` 提供网页画面。用 jb 运行时必须加 `--no-trace`。

## 验证状态

| 项目 | 状态（2027-01-01） |
| --- | --- |
| Windows 单客户端采集与 PPO | 可用，471 局记录 |
| Wine 启动崩溃修复 | 已验证：进入主循环 |
| 无头出图 | 已验证：标题画面 1280×720，约 53 fps，未登录、未连服务端 |
| 双客户端同时运行并连到各自端口 | 已在 Wine 验证：37131 / 37141 各收到正确的首包 |
| 附加客户端的目录、路径覆盖、端口映射 | 已在真实 Windows 安装上检查（未启动游戏） |
| **两名玩家进入同一局并互相看见** | 已在 Windows 实机验证：同队、同 realm，双方截图中都有对方。重生或换图后是否仍同 realm 未测 |
| Linux 上进入靶场 | 已验证：3D 画面完整，无 Xid |
| Linux 双客户端同局、键鼠效果 | 已验证：同 realm 且互相可见，移动 / 跳跃 / 转视角有效，可分别或同时控制；两分钟随机操作约 59 fps。更长时间、射击与友军伤害、三个以上客户端未测 |
| Windows 双人对战（友军伤害、非前台控制、自博弈训练） | 已真机运行；训练效果待评估 |
| Linux 双人训练（友军伤害、高亮、锁步采样） | 已运行 418 回合（15.6 万步）：**没有学会**，胜负率 13% → 4%，对准率不升。原因判断：隔箱出生、多数时间看不见对手，且 384×216 下 300 单位外的人只有约 17 像素高 |
| Linux 60 Hz 实时训练 | 速度已验证（60 步/秒 × 2 人）；训练效果待评估 |
| `game_window.py` / `player.py` / `arena.py` / `scene.py` 的多开改动 | 仅语法检查，未真机运行 |

已知问题：Wine 下同时启动两个客户端，两次测试中各有一个在 `IDXGISwapChain::Present` 里空指针崩溃，
原因未查明（第一次的资源目录也有问题）。等第一个联网后再启动第二个，两次测试均正常；`second_client.py` 本来就是这个顺序。
Wine 下每个客户端从启动到发出连接包约需 30–60 秒。两个客户端在菜单阶段共占约 1.6 GB 显存。

## 下一批任务

共同前提：状态只用来算奖励和重置，策略只看画面；出生点、朝向、物品、假人都随机化，并保留没见过的位置和枪做测试。

| 任务 | 做法 | 为什么有意思 |
| --- | --- | --- |
| **1. 走到武器架随便拿一把枪** | 随机出生，任一空槽出现武器即成功；用时为负奖励 | 第一个真正的探索任务，判定简单，建议先做 |
| 2. 拿指定的枪 | 给文字或图片目标，拿错扣分 | 目标条件策略，检验看没看懂画面 |
| 3. 拿枪 → 配对弹药 → 换弹 → 击杀 | 按背包和弹匣状态给阶段奖励 | 长时序，可拆成技能再组合 |
| 4. 选枪 | 假人距离随机，枪架上有近战枪和狙击枪 | 奖励只看击杀时间，让策略自己学会取舍 |
| 5. 按顺序打多个靶 | 指定颜色或编号，误伤扣分 | 记忆和注意力 |
| 6. 压枪 | `recoil` 模式，固定距离打满一匣，奖励为命中率 | 短回合、信号密集，适合测延迟和控制频率 |
| 7. 身法 | `movementgym`、`grapplemap`、`mantlejumpmap`、`onlyup`；奖励为进度或高度 | 滑铲跳、抓钩；已试过探路者抓钩，遇到服务端时间不连续，先修计时 |
| 8. 1v1 自博弈 | 两个客户端同局，胜负为零和奖励，旧策略入池 | 依赖多开；可先与服务端 Bot 对打 |
| 9. 捉迷藏 / 护送 | 一方躲藏或移动，一方寻找或跟随 | 双人信息不对称，规则只需位置和视线 |
| 10. 无奖励探索采集 | 以画面新颖度或覆盖面积驱动，记录画面、动作、状态 | 直接为 world model 提供覆盖更广的数据 |

World model 的评估可用：转身一圈后场景是否一致、开枪后弹孔和弹药数是否保持、遮挡后假人是否还在、两个客户端视角是否相互一致。
最后一项是双人同局特有的数据，单机录像得不到。

建议顺序：1 → 10（同一套随机化同时产出数据）→ 3 → 8。

## 开发约定

- 单元测试：`cd simulator && python -m unittest discover -s tests`
- 不要用 AgentLink 遍历 `ePassives` 调 `HasPassive`：疑似因此让专服访问违例崩溃，所有客户端随之退出。
- AgentLink 脚本的**运行时**错误会让专服直接关闭（编译错误不会）；没验证过的函数先在空闲会话里试。
- Squirrel 里 `x<-1` 会被解析成 `<-`，负数比较要加空格。
- Squirrel 代码会被压成一行，语句必须以 `;` 结尾，不要写 `//` 注释。
- 实体句柄在换图后会复用，写操作前同时核对地图、句柄和名字。
- 改动 DLL、relay 或游戏版本后，`second_client.py` 会因特征数量不符而拒绝运行；先重新核对再改常量。
