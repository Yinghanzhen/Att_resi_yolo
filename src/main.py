"""直接运行本文件。auto 在有训练权重时使用 BAR + PGR-Net，否则只运行 BAR。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
ROOT = _SRC_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bar import BARConfig, BAREnhancer, process_path  # noqa: E402


# 单张图片、文件夹均可。两个阶段都从原图开始，不要把 enhance 作为输入。
MODE = "auto"  # auto / bar / pgr（要求有权重）
BAR_INPUT = ROOT / r"D:\Project\Att_resi_yolo\data\origin"
BAR_OUTPUT = ROOT / "data/enhance"
PGR_OUTPUT = ROOT / "data/enhance_pgr"
PGR_CHECKPOINT = ROOT / "runs/pgr_net_runs/best.pt"
DEVICE = "auto"  # auto / cpu / cuda:0
TILE_SIZE = 512  # 0 为整图推理TILE_OVERLAP = 64

# 单独运行 BAR 时使用。二次增强会读取 PGR 权重中保存的 BAR 参数。
BAR_CONFIG = BARConfig(
    kappa=0.5,                          # 0~1，越大白平衡越强
    target_background_luminance=0.35,   # 背景亮度目标下限
    blend_strength=1.0,                 # 0=原图，1=完全使用 BAR 结果
)


def run_bar(input_path=BAR_INPUT, output_path=BAR_OUTPUT, config=BAR_CONFIG):
    return process_path(BAREnhancer(config), input_path, output_path, suffix="_bar", verbose=True)


def run_pgr(input_path=BAR_INPUT, output_path=PGR_OUTPUT, checkpoint=PGR_CHECKPOINT, device=DEVICE):
    """仅保存二次增强结果。BAR 底图在内存中计算一次，避免 JPEG 二次压缩。"""
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"缺少 PGR-Net 权重 {checkpoint}，请先运行 exp/train_pgr_net/train.py")
    from pgr_net.pipeline import PGRPipeline

    pipeline = PGRPipeline.from_checkpoint(
        checkpoint, device=device, tile_size=TILE_SIZE
    )
    print(f"BAR + PGR-Net | {pipeline.device} | {checkpoint} | epoch={pipeline.checkpoint_epoch}")
    return process_path(pipeline, input_path, output_path, suffix="_pgr", verbose=True)


def main(
    mode=MODE,
    input_path=BAR_INPUT,
    bar_output=BAR_OUTPUT,
    pgr_output=PGR_OUTPUT,
    checkpoint=PGR_CHECKPOINT,
    device=DEVICE,
):
    if mode not in {"auto", "bar", "pgr"}:
        raise ValueError("MODE 必须是 auto、bar 或 pgr")
    if mode == "auto" and not Path(checkpoint).exists():
        print(f"未找到 PGR-Net 权重 {checkpoint}，本次仅执行 BAR，不生成二次增强图。")
        mode = "bar"
    if mode == "bar":
        return run_bar(input_path, bar_output)
    if Path(pgr_output).resolve() == Path(bar_output).resolve():
        raise ValueError("PGR_OUTPUT 和 BAR_OUTPUT 需要使用不同路径")
    return run_pgr(input_path, pgr_output, checkpoint, device)


if __name__ == "__main__":
    main()
