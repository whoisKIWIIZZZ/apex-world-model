import os
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from timm.models.eva import checkpoint_filter_fn
from torch import nn

from actions import DX, DY, TRIGGERS

# 输入画面宽度：384（默认）或 768。高分辨率下远处的人才有几个 patch 高。
SCALE = int(os.environ.get("R5C_SCALE", 1))
WIDTH, HEIGHT = 384 * SCALE, 216 * SCALE
PAD = -HEIGHT % 16 // 2  # 上下各补几行，凑成 patch 的整数倍
GRID = ((HEIGHT + 2 * PAD) // 16, WIDTH // 16, 768)
GUIDANCE = len(DX) + len(DY) + len(TRIGGERS)
# 该客户端 cl_fovScale=1.66，基准水平 FOV 70°、4:3，按 16:9 画面换算。
# R5C_FOCAL 可按客户端日志 LOCAL_VIEW 的 fov 覆盖：144 / tan(fov / 2)。
FOCAL = SCALE * float(
    os.environ.get("R5C_FOCAL", 144 / np.tan(np.deg2rad(70 * 1.66 / 2)))
)
# 每个鼠标计数对应的角度。步长短于 150 ms 时用 R5C_TURN 缩小，保持角速度不变。
TURN = float(os.environ.get("R5C_TURN", 1))
DEGREES = 0.0374 * TURN
# 开镜后画面放大、每计数转角变小（一倍镜实测：视场角 2.093 → 1.578 弧度）。
# 真人录像的开镜倍率不同，用 R5C_ZOOM_FOCAL 覆盖。
ZOOM_FOCAL = float(os.environ.get("R5C_ZOOM_FOCAL", 142.97 / 83.27))
ZOOM_TURN = 0.0553 / 0.0748
# 每步修正多少瞄准误差。画面延迟超过一步时取小于 1，否则会来回过冲。
GAIN = float(os.environ.get("R5C_GAIN", 1))


class Localization(nn.Module):
    def __init__(self):
        super().__init__()
        h, w, c = GRID
        self.heatmap = nn.Sequential(
            nn.Linear(c, 96), nn.GELU(), nn.Linear(96, 1)
        )
        self.inventory = nn.Sequential(
            nn.Linear(c * 2, 64), nn.GELU(), nn.Linear(64, 3)
        )
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        centers = torch.stack((x + 0.5 - w / 2, y + 0.5 - h / 2), dim=-1)
        self.register_buffer("centers", centers.reshape(-1, 2) * 16)
        self.register_buffer("horizontal", torch.tensor(DX) * DEGREES)
        self.register_buffer("vertical", torch.tensor(DY) * DEGREES)

    def point(self, grid, focal):
        """对手方向（度，右、下为正）、热图置信度、扳机类别。"""
        logits, status = self(grid)
        return *self.refine(logits, focal), status

    def refine(self, logits, focal):
        """热图 → 方向（度，右、下为正）和置信度。"""
        # 在预测峰值附近计算亚 patch 中心。低置信度区域对动作分布影响较小。
        peak = self.centers[logits.argmax(1)]
        distance = (self.centers - peak[:, None]).square().sum(-1)
        weights = (logits - distance / (2 * 24**2)).softmax(-1)
        x, y = (weights @ self.centers).split(1, dim=1)
        confidence = logits.softmax(-1).amax(1, keepdim=True) * 6
        yaw = torch.rad2deg(torch.atan(x / focal))
        pitch = torch.rad2deg(torch.atan(y / torch.sqrt(focal**2 + x.square())))
        return yaw, pitch, confidence.clamp(max=1)

    def forward(self, grid):
        logits = self.heatmap(grid).flatten(1)
        # 屏幕中央的拾取提示、右下角手持武器与弹药栏。
        k = SCALE
        center = grid[:, 5 * k : 9 * k, 9 * k : 16 * k].mean((1, 2))
        hud = grid[:, 9 * k :, 15 * k :].mean((1, 2))
        status = self.inventory(torch.cat((center, hud), dim=1))
        return logits, status

    def loss(self, grid, labels):
        logits, inventory = self(grid)
        delta = self.centers - labels[:, None, :2]
        heat = (-delta.square().sum(-1) / (2 * 8.0**2)).softmax(-1)
        if labels.shape[1] > 4:  # 多人局：第 4 列起每三列是一个敌人的 u、v、看得见；目标平均分给所有看得见的敌人
            foes = labels[:, 4:13].reshape(-1, 3, 3)
            each = (-(self.centers - foes[:, :, None, :2]).square().sum(-1) / (2 * 8.0**2)).softmax(-1)
            count = foes[:, :, 2:].sum(1).clamp(min=1)
            heat = (each * foes[:, :, 2:]).sum(1) / count
        ce = torch.nn.functional.cross_entropy
        spatial = ce(logits, heat, reduction="none")
        return (spatial * labels[:, 2]).mean() + ce(
            inventory, labels[:, 3].long()
        )

    @torch.no_grad()
    def guidance(self, grid, zoom=None, pending=None):
        """zoom 为每幅画面的开镜程度，形状 (N, 1)；没有开镜动作时省略。

        pending 为已发出但画面尚未反映的转动（度，右、下为正），从误差里扣掉，
        否则延迟期间会重复修正同一个误差。
        """
        zoom = grid.new_zeros(len(grid), 1) if zoom is None else zoom
        focal = FOCAL * (1 + (ZOOM_FOCAL - 1) * zoom)
        yaw, pitch, confidence, status = self.point(grid, focal)
        ready = 1 - status.softmax(1)[:, :1]
        trigger = torch.cat(
            (status.log_softmax(1).clamp(min=-6), torch.full_like(yaw, -4)), 1
        )
        return torch.cat(
            (self.steer(yaw, pitch, confidence * ready, zoom, pending), trigger),
            dim=1,
        )

    def steer(self, yaw, pitch, weight, zoom, pending=None):
        """把方向误差换成水平、垂直两个动作头的偏好。"""
        # 与 duel_env.turn_scale 相同；zoom 大于 1 是高倍镜
        turn = torch.where(zoom <= 1, 1 + (ZOOM_TURN - 1) * zoom, ZOOM_TURN * ZOOM_FOCAL / (1 + (ZOOM_FOCAL - 1) * zoom))
        fine = (turn / ZOOM_TURN).clamp(max=1)
        if pending is not None:
            yaw, pitch = yaw - pending[:, :1], pitch - pending[:, 1:]

        def prior(error, bins):
            # 一步转不到位时选最大的一档。
            bins = bins * turn
            limit = bins.abs().amax(1, keepdim=True)
            mean = (GAIN * error * weight).clamp(-limit, limit)
            width = 1.25 * TURN * fine + 0.20 * mean.abs()
            return -((bins - mean) / width).square().clamp(max=7)

        return torch.cat(
            (prior(yaw, self.horizontal), prior(pitch, self.vertical)), dim=1
        )


class Encoder:
    def __init__(self):
        cache = Path(torch.hub.get_dir()) / "checkpoints"
        default = cache / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        weights = Path(os.environ.get("R5C_DINO", default))
        net = timm.create_model(
            "vit_base_patch16_dinov3_qkvb",
            pretrained=False,
            num_classes=0,
            img_size=(GRID[0] * 16, WIDTH),
            dynamic_img_size=False,
        )
        state = torch.load(
            weights, weights_only=True, map_location="cpu", mmap=True
        )
        net.load_state_dict(checkpoint_filter_fn(state, net), strict=True)
        self.net = net.eval().requires_grad_(False).to("cuda", torch.bfloat16)
        cfg = net.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"], device="cuda") * 255
        self.scale = 1 / (torch.tensor(cfg["std"], device="cuda") * 255)
        self.rgb = torch.empty(
            (GRID[0] * 16, WIDTH, 3), device="cuda", dtype=torch.uint8
        )
        self.pair = None
        self.graph = None
        print("DINOv3-B/16", weights, "BF16 grid", GRID, flush=True)

    def features(self):
        x = ((self.rgb - self.mean) * self.scale).to(torch.bfloat16)
        tokens = self.net.forward_features(x.permute(2, 0, 1).unsqueeze(0))
        # 排除 CLS 和四个 register，保留每个 patch 的空间位置。
        return tokens[0, self.net.num_prefix_tokens :].reshape(GRID).float()

    @torch.inference_mode()
    def encode(self, jpeg):
        start = time.perf_counter()
        image = cv2.imdecode(
            np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR_RGB
        )
        if image is None or image.shape != (HEIGHT, WIDTH, 3):
            raise ValueError("画面尺寸与 R5C_SCALE 不符")
        decoded = time.perf_counter()
        grid, elapsed = self.encode_image(image)
        return grid, round((decoded - start) * 1000, 3), elapsed

    @torch.inference_mode()
    def encode_image(self, image):
        """HEIGHT×WIDTH×3 的 RGB 数组 → patch 特征和耗时（毫秒）。"""
        # 补足 patch 倍数，保留 16:9 视野和物体比例。
        image = cv2.copyMakeBorder(
            image, PAD, PAD, 0, 0, cv2.BORDER_REPLICATE
        )
        decoded = time.perf_counter()
        self.rgb.copy_(torch.from_numpy(image))
        if self.graph is None:
            # 用实际预览帧预热，首个计时回合之前完成 CUDA Graph 捕获。
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.features()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.features()
        self.graph.replay()
        grid = self.output.cpu().numpy()
        elapsed = (time.perf_counter() - decoded) * 1000
        return grid, round(elapsed, 3)

    @torch.no_grad()  # inference_mode 下捕获的图会妨碍之后再捕获别的图
    def encode_pair(self, images):
        """几名玩家的画面一次编码，结果留在显存，下次调用会被覆盖。人数固定时最快。"""
        count = len(images)
        if self.pair is None or len(self.pair) != count:
            shape = (count, *self.rgb.shape)
            self.pair = torch.empty(shape, device="cuda", dtype=torch.uint8)
            self.host = torch.empty(shape, dtype=torch.uint8).pin_memory()

            def run():
                x = ((self.pair - self.mean) * self.scale).to(torch.bfloat16)
                tokens = self.net.forward_features(x.permute(0, 3, 1, 2))
                return tokens[:, self.net.num_prefix_tokens :].reshape(
                    count, *GRID
                )

            for _ in range(3):
                run()
            torch.cuda.synchronize()
            self.pair_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.pair_graph):
                self.pair_output = run()
        for i, image in enumerate(images):
            self.host[i, PAD : PAD + HEIGHT] = torch.from_numpy(image)
            if PAD:
                self.host[i, :PAD] = self.host[i, PAD]
                self.host[i, -PAD:] = self.host[i, -PAD - 1]
        self.pair.copy_(self.host, non_blocking=True)
        self.pair_graph.replay()
        return self.pair_output


class MotionGrid(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        h, w, channels = GRID
        super().__init__(observation_space, features_dim=128 + GUIDANCE)
        self.localizer = Localization()
        self.project = nn.Sequential(nn.Linear(channels, 16), nn.GELU())
        self.spatial = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * (h // 2) * (w // 2), 128),
            nn.Tanh(),
        )

    def forward(self, obs, zoom=None, pending=None):
        # 复用上一帧特征，每个动作只运行一次冻结的视觉编码器。
        previous, current = self.project(obs).unbind(1)
        pair = torch.cat((current, current - previous), dim=-1)
        motion = self.spatial(pair.permute(0, 3, 1, 2))
        guidance = self.localizer.guidance(obs[:, 1], zoom, pending)
        return torch.cat((motion, guidance), dim=1)
