"""直接修改下面的路径，然后运行本文件即可做 BAR + PGR-Net 推理。

推理流程：原图 -> BAR 底图 -> PGR-Net 残差 -> 最终增强图。
``INPUT_PATH`` 和 ``OUTPUT_PATH`` 可以是单张图片或文件夹。
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC_DIR = _HERE.parent
for _path in (_HERE, _SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bar import process_path  # noqa: E402
from pgr_net.pipeline import PGRPipeline  # noqa: E402


# ============================ 在这里修改 ============================
ROOT = _SRC_DIR.parent
CHECKPOINT_PATH = ROOT / "runs/pgr_net_runs/best.pt"
INPUT_PATH = ROOT / "data/origin"          # 单张图片或文件夹
OUTPUT_PATH = ROOT / "data/enhance_pgr"         # 单张输出图片或输出文件夹
DEVICE = "auto"                               # "auto" / "cpu" / "cuda" / "cuda:0"
# ====================================================================


def run_infer(
    checkpoint_path=CHECKPOINT_PATH,
    input_path=INPUT_PATH,
    output_path=OUTPUT_PATH,
    device=DEVICE,
):
    """Run BAR + PGR-Net inference with the paths and settings above."""

    pipeline = PGRPipeline.from_checkpoint(checkpoint_path, device=device)
    return process_path(
        pipeline,
        input_path,
        output_path,
        suffix="_pgr",
        verbose=True,
    )


if __name__ == "__main__":
    run_infer()
