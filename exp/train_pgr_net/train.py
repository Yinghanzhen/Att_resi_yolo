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
    # 三张图按相对路径和文件主名配对，扩展名可不同。
    train_raw=ROOT / "data/origin",             # 原图，提供细节
    train_base=ROOT / "data/enhance",           # 第一轮增强图，直接读取，不重复执行 BAR
    train_ref=ROOT / "data/enhance_refined",    # 最终增强目标
    group_by_video=True,                       # 同一视频的 _f帧号 放在同一集合
    val_ratio=0.1,
    # 输出目录（best.pt、last.pt、metrics.csv、config.json）
    out_dir=ROOT / "runs/pgr_net_runs",
    # 训练参数
    epochs=100,
    batch_size=2,
    patch_size=256,
    crops_per_image=4,    # 每张图每轮随机采样 4 次
    base_width=16,        # 可改成 8 或 32 做消融
    residual_limit=0.50,  # 相对第一轮增强图的每通道最大改变量（归一化到 0~1）
    charb_weight=1.0,
    ssim_weight=0.2,
    grad_weight=0.1,      # 多尺度亮度梯度
    color_weight=0.1,     # 局部色差
    lr=2e-4,
    device="auto",
)
# ====================================================================


if __name__ == "__main__":
    raise SystemExit(run_training(TRAIN_CONFIG))
