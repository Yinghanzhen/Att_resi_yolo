"""直接修改下面的路径和参数，然后运行本文件即可开始训练。

不需要命令行参数。所有可用字段见同目录 ``trainer.py`` 的 ``TrainConfig``，
这里只列出了最常用的参数，其余保持默认值。
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC_DIR = _HERE.parents[1] / "src"
for _path in (_HERE, _SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from trainer import TrainConfig, run_training  # noqa: E402


# ============================ 在这里修改 ============================
ROOT = _SRC_DIR.parent
TRAIN_CONFIG = TrainConfig(
    # 原图目录和人工参考图目录（目录结构一致、文件名相同）
    train_raw=ROOT / "data/origin",
    train_ref=ROOT / "data/reference",  # 独立精修图，不能使用 BAR 自己的输出
    # 验证集目录可选；不填则从训练对中自动划分 val_ratio
    # val_raw=ROOT / "data/val_origin",
    # val_ref=ROOT / "data/val_reference",
    val_ratio=0.1,
    # 输出目录（包含 best.pt、last.pt、metrics.csv、BAR 底图缓存）
    out_dir=ROOT / "runs/pgr_net",
    # 训练参数
    epochs=100,
    batch_size=4,
    patch_size=256,
    crops_per_image=4,    # 每张图每轮随机采样 4 次
    base_width=16,        # 可改成 8 或 32 做消融
    residual_limit=0.25,  # 每通道最大改变量，设 0 可切换到原版无界残差结构
    charb_weight=1.0,
    ssim_weight=0.2,
    grad_weight=0.1,      # 多尺度亮度梯度
    color_weight=0.1,     # 局部色差
    lr=2e-4,
    device="auto",
    # amp=True,                       # CUDA 上可开启混合精度
    # num_workers=4,                  # Windows 建议先用 0
    # 想调整 BAR 底座时取消下面注释
    # bar_kappa=0.5,
    # bar_target_brightness=0.35,
)
# ====================================================================


if __name__ == "__main__":
    raise SystemExit(run_training(TRAIN_CONFIG))
