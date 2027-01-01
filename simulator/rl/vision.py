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

GRID = (14, 24, 768)
GUIDANCE = len(DX) + len(DY) + len(TRIGGERS)
# 该客户端 cl_fovScale=1.66，基准水平 FOV 70°、4:3，按 16:9 画面换算。
# R5C_FOCAL 可按客户端日志 LOCAL_VIEW 的 fov 覆盖：144 / tan(fov / 2)。
FOCAL = float(
    os.environ.get("R5C_FOCAL", 144 / np.tan(np.deg2rad(70 * 1.66 / 2)))
)
# 每个鼠标计数对应的角度。步长短于 150 ms 时用 R5C_TURN 缩小，保持角速度不变。
DEGREES = 0.0374 * float(os.environ.get("R5C_TURN", 1))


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

    def forward(self, grid):
        logits = self.heatmap(grid).flatten(1)
        # 屏幕中央的拾取提示、右下角手持武器与弹药栏。
        center = grid[:, 5:9, 9:16].mean((1, 2))
        hud = grid[:, 9:, 15:].mean((1, 2))
        status = self.inventory(torch.cat((center, hud), dim=1))
        return logits, status

    def loss(self, grid, labels):
        logits, inventory = self(grid)
        delta = self.centers - labels[:, None, :2]
        heat = (-delta.square().sum(-1) / (2 * 8.0**2)).softmax(-1)
        ce = torch.nn.functional.cross_entropy
        spatial = ce(logits, heat, reduction="none")
        return (spatial * labels[:, 2]).mean() + ce(
            inventory, labels[:, 3].long()
        )

    @torch.no_grad()
    def guidance(self, grid):
        logits, status = self(grid)
        # 在预测峰值附近计算亚 patch 中心。低置信度区域对动作分布影响较小。
        peak = self.centers[logits.argmax(1)]
        distance = (self.centers - peak[:, None]).square().sum(-1)
        weights = (logits - distance / (2 * 24**2)).softmax(-1)
        xy = weights @ self.centers
        confidence = (logits.softmax(-1).amax(1, keepdim=True) * 6).clamp(
            max=1
        )
        x, y = xy.split(1, dim=1)
        yaw = torch.rad2deg(torch.atan(x / FOCAL))
        pitch = torch.rad2deg(
            torch.atan(y / torch.sqrt(FOCAL**2 + x.square()))
        )
        ready = 1 - status.softmax(1)[:, :1]

        def prior(error, bins):
            # 一步转不到位时选最大的一档。
            limit = bins.abs().max()
            mean = (error * confidence * ready).clamp(-limit, limit)
            width = 1.25 + 0.20 * mean.abs()
            return -((bins - mean) / width).square().clamp(max=7)

        trigger = torch.cat(
            (status.log_softmax(1).clamp(min=-6), torch.full_like(x, -4)), 1
        )
        return torch.cat(
            (
                prior(yaw, self.horizontal),
                prior(pitch, self.vertical),
                trigger,
            ),
            dim=1,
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
            img_size=(224, 384),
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
        self.rgb = torch.empty((224, 384, 3), device="cuda", dtype=torch.uint8)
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
        if image is None or image.shape != (216, 384, 3):
            raise ValueError("需要 384×216 的完整靶场画面")
        decoded = time.perf_counter()
        grid, elapsed = self.encode_image(image)
        return grid, round((decoded - start) * 1000, 3), elapsed

    @torch.inference_mode()
    def encode_image(self, image):
        """216×384×3 的 RGB 数组 → patch 特征和耗时（毫秒）。"""
        # 补足 patch 倍数，保留 16:9 视野和物体比例。
        image = cv2.copyMakeBorder(image, 4, 4, 0, 0, cv2.BORDER_REPLICATE)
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

    def forward(self, obs):
        # 复用上一帧特征，每个动作只运行一次冻结的视觉编码器。
        previous, current = self.project(obs).unbind(1)
        pair = torch.cat((current, current - previous), dim=-1)
        motion = self.spatial(pair.permute(0, 3, 1, 2))
        guidance = self.localizer.guidance(obs[:, 1])
        return torch.cat((motion, guidance), dim=1)
