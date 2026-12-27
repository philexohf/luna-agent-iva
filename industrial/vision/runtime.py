"""Runtime options for local training. No machine paths or downloads."""
import os
from pathlib import Path

from ..util import file_sha256


def training_device(torch):
    device = os.getenv("LUNA_TRAIN_DEVICE", "auto").strip().lower() or "auto"
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        return device
    if device == "cuda" or (device.startswith("cuda:") and device[5:].isdigit()):
        if torch.cuda.is_available() and (device == "cuda" or int(device[5:]) < torch.cuda.device_count()):
            return device
        raise ValueError(f"训练设备不可用: {device}")
    raise ValueError("LUNA_TRAIN_DEVICE 应为 auto、cpu、cuda 或 cuda:N")


def checkpoint_path(torch, weights):
    directory = os.getenv("LUNA_CHECKPOINT_DIR", "").strip()
    base = Path(directory).expanduser() if directory else Path(torch.hub.get_dir()) / "checkpoints"
    filename = weights.url.rsplit("/", 1)[-1]
    path = base / filename
    if not path.is_file():
        raise ValueError(f"缺少 {filename}，请放入 Torch Hub 缓存或设置 LUNA_CHECKPOINT_DIR")
    if not file_sha256(path).startswith(Path(filename).stem.split("-")[-1]):
        raise ValueError(f"预训练权重校验失败: {filename}")
    return path
