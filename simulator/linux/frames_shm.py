"""读取 offscreen_layer 写出的最新帧。命令行用法：frames_shm.py <共享内存文件> [输出.png]"""

import mmap
import struct
import sys
import time

HEAD = struct.Struct("<8s4IQ")
SLOT = struct.Struct("<3Q4I")
BGR = {44, 50}  # VK_FORMAT_B8G8R8A8_UNORM / _SRGB；其余为 RGBA


class Frames:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        head = HEAD.unpack_from(self.map)
        if head[0] != b"OFFSCRN1":
            raise ValueError("共享内存尚未初始化")
        _, self.slots, self.slot_bytes, self.offset, self.pid, _ = head

    @property
    def latest(self) -> int:
        return HEAD.unpack_from(self.map)[5]

    def stamp(self) -> int:
        """最新一帧的单调时钟（纳秒）。"""
        return SLOT.unpack_from(self.map, HEAD.size + SLOT.size * (self.latest % self.slots))[2]

    def read(self, after: int = 0, timeout: float = 2.0, size=None, raw=False):
        """返回 (序号, 单调时钟纳秒, H×W×3 RGB)；只接受序号大于 after 的完整帧。

        size=(宽, 高) 时先缩放再换通道顺序，比处理整幅画面快；多路同时取时先 cv2.setNumThreads(1)，否则线程互相抢。
        raw=True 时第三项为 (宽, 高, 像素格式名, 原始字节)，不做任何转换，供视频编码用。
        """
        import numpy as np

        plain = raw
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            n = self.latest
            if n <= after:
                time.sleep(0.002)
                continue
            at = HEAD.size + SLOT.size * (n % self.slots)
            begin, end, stamp, w, h, stride, fmt = SLOT.unpack_from(self.map, at)
            if begin == end == n:
                start = self.offset + (n % self.slots) * self.slot_bytes
                if size and not plain:
                    # 直接从共享内存缩放，不先拷贝整幅；cv2 计算时不占 Python 的全局锁
                    import cv2

                    image = np.frombuffer(self.map, np.uint8, stride * h, start).reshape(h, stride // 4, 4)[:, :w]
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                    if SLOT.unpack_from(self.map, at)[:2] != (n, n):
                        continue
                    return n, stamp, cv2.cvtColor(image, cv2.COLOR_BGRA2RGB if fmt in BGR else cv2.COLOR_RGBA2RGB)
                raw = self.map[start : start + stride * h]
                # 拷贝期间槽位可能被新帧覆盖，核对后才能使用。
                if SLOT.unpack_from(self.map, at)[:2] == (n, n):
                    if plain:
                        if stride != w * 4:
                            raw = b"".join(raw[k * stride : k * stride + w * 4] for k in range(h))
                        return n, stamp, (w, h, "bgra" if fmt in BGR else "rgba", raw)
                    image = np.frombuffer(raw, np.uint8).reshape(h, w, 4)
                    order = [2, 1, 0] if fmt in BGR else [0, 1, 2]
                    return n, stamp, image[..., order]
        raise TimeoutError("限时内没有新帧")


if __name__ == "__main__":
    frames = Frames(sys.argv[1])
    first, t0, image = frames.read()
    time.sleep(1)
    last, t1, image = frames.read(first)
    print(
        f"seq={last} size={image.shape[1]}x{image.shape[0]} "
        f"fps={(last - first) / (t1 - t0) * 1e9:.1f} "
        f"mean={image.mean():.1f} std={image.std():.1f}"
    )
    if len(sys.argv) > 2:
        from PIL import Image

        Image.fromarray(image).save(sys.argv[2])
