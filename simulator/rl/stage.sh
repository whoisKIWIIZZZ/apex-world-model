# R5Reloaded 分阶段训练，30 Hz。需要 R5C_FRAMES；显卡不要和游戏共用。R5C_STAGE=<从第几阶段开始>，R5C_RESUME=<存档>。
# R5C_REACH=<reach.json> 接着上次各类枪练到的距离。
# 250 处腰射、600 处高倍镜下，人的半宽都约 12 像素
export R5C_ALIGN="${R5C_ALIGN:-16}" R5C_DRILLS="${R5C_DRILLS:-400}"
# 压枪：开火时准星偏高，每往下拉 1° 奖励多少；开关镜：每次扣多少、多少帧（按 60 Hz 计）才能改一次
export R5C_PULL="${R5C_PULL:-0.05}" R5C_SWITCH="${R5C_SWITCH:-0.1}" R5C_AIM_HOLD="${R5C_AIM_HOLD:-30}"
# R5C_LOGS=<客户端日志目录>：读后坐力，不设则标签里没有后坐力，学不会压枪
# 身法：动作表里加横移蹲、横移跳、滑铲；横移加分、站着扣分；横移中的伤害多给五成。R5C_RELEARN=move 把走位习惯重置一次
export R5C_AGILE="${R5C_AGILE:-1}" R5C_DANCE="${R5C_DANCE:-0.3}" R5C_RUN_GUN="${R5C_RUN_GUN:-0.5}" R5C_MOVE_ENTROPY="${R5C_MOVE_ENTROPY:-0.015}"
# 打偏：开火时每秒最多扣 1 分，与准星偏出身体的距离成正比（150 单位封顶）
export R5C_MISS="${R5C_MISS:-1}"
# 提前量（秒），约等于画面到转动的延迟；R5C_LEAD_AB=1 时每两回合交替开关，用来对比
export R5C_SPIN="${R5C_SPIN:-2}"
export R5C_TALK="${R5C_TALK:-1}"
export R5C_LEAD="${R5C_LEAD:-0.06}"
# 可选：R5C_SHOP、R5C_MEDIC 为商店和打药的存档；R5C_ORDERS、R5C_TEXT 为文字指令的存档和文本模型目录。
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p runs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="..:../linux:../r5r:."
export R5C_EACH=3 R5C_LIFE=150 R5C_CAPACITY="${R5C_CAPACITY:-10000}" R5C_REPLAY="${R5C_REPLAY:-320}"  # 合计约 29 GB 显存
export R5C_HZ="${R5C_HZ:-30}" R5C_TURN="${R5C_TURN:-0.222222}" R5C_SMOOTH="${R5C_SMOOTH:-0.5}"
# 六路画面时显卡约九成占用，个别客户端延迟稳定在 52–56 ms
export R5C_MAX_LATENCY="${R5C_MAX_LATENCY:-0.07}"
# 本作实测：768 宽时腰射焦距 183.5、开镜 233
export R5C_FOCAL="${R5C_FOCAL:-91.75}" R5C_ZOOM_FOCAL="${R5C_ZOOM_FOCAL:-1.27}" R5C_GAIN="${R5C_GAIN:-0.6}" R5C_SCALE="${R5C_SCALE:-2}"
exec "${R5C_PYTHON:-python3}" -B -u stage_train.py
