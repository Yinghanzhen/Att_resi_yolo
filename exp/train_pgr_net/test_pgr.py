"""CPU regression checks. Run with python exp/train_pgr_net/test_pgr.py."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from trainer import TrainConfig, run_training
from pgr_net.losses import PGRLoss
from main import main
from pgr_net import PGRConfig, PGRNet, PGRPipeline
from pgr_net.pipeline import reconstruct_tiled


class PGRTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        torch.set_num_threads(2)

    def test_residual(self):
        net = PGRNet(PGRConfig(base_width=8))
        raw = torch.rand(1, 3, 41, 53)
        base = torch.rand_like(raw)
        pred = net.reconstruct(raw, base)
        self.assertTrue(torch.equal(pred, base))
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
        for step in range(2):
            optimizer.zero_grad()
            loss = PGRLoss()(net.reconstruct(raw, base), raw)
            loss.backward()
            grad = net.head.weight.grad if step == 0 else net.stem.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
            optimizer.step()
        self.assertLessEqual(net(raw, base).abs().max().item(), 0.25)

    def test_tiles(self):
        net = PGRNet(PGRConfig(base_width=8)).eval()
        with torch.no_grad():
            net.head.bias.fill_(0.3)
        for shape in ((43, 65), (17, 65), (32, 32)):
            x = torch.rand(1, 3, *shape)
            direct = reconstruct_tiled(net, x, x, 0)
            tiled = reconstruct_tiled(net, x, x, 32, 8)
            torch.testing.assert_close(direct, tiled)

    def test_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "old.pt"
            net = PGRNet(PGRConfig(base_width=8, residual_limit=0))
            torch.save(dict(format="pgr_net_v1", model_config=dict(base_width=8),
                            model_state=net.state_dict()), file)
            loaded = PGRPipeline.from_checkpoint(file, device="cpu")
            self.assertFalse(loaded.model.gated)

    def test_independent_training_and_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, ref, out = root / "raw", root / "reference", root / "run"
            raw.mkdir()
            ref.mkdir()
            for i in range(3):
                image = np.random.default_rng(i).integers(0, 210, (65, 79, 3), dtype=np.uint8)
                Image.fromarray(image).save(raw / f"{i}.png")
                Image.fromarray(image + 30).save(ref / f"{i}.png")
            ckpt = out / "best.pt"
            bar_path, pgr_path = root / "bar", root / "pgr"
            with self.assertRaises(FileNotFoundError):
                main("pgr", raw, bar_path, pgr_path, ckpt, "cpu")
            main("auto", raw / "0.png", bar_path, pgr_path, ckpt, "cpu")
            self.assertFalse(pgr_path.exists())
            before = (bar_path / "0_bar.png").read_bytes()
            config = TrainConfig(train_raw=raw, train_ref=ref, out_dir=out, epochs=2,
                                 patch_size=32, batch_size=1, crops_per_image=2,
                                 base_width=8, device="cpu")
            self.assertEqual(run_training(config), 0)
            with (out / "metrics.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(float(rows[0]["psnr"]) - float(rows[0]["bar_psnr"]),
                                   float(rows[0]["delta_psnr"]), places=5)
            self.assertEqual(len(main("auto", raw, bar_path, pgr_path, ckpt, "cpu")), 3)
            self.assertEqual((bar_path / "0_bar.png").read_bytes(), before)
            pipeline = PGRPipeline.from_checkpoint(ckpt, device="cpu")
            self.assertTrue(pipeline.model.gated)
            with Image.open(raw / "0.png") as image:
                expected = pipeline.enhance(np.array(image))
            with Image.open(pgr_path / "0.png") as image:
                np.testing.assert_array_equal(expected, np.asarray(image))


if __name__ == "__main__":
    unittest.main()
