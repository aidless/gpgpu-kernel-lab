"""Exercise the exact tile selector used by the GPU benchmark on CPU."""
import importlib.util
import pathlib

import pytest

pytest.importorskip("torch")

_PATH = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "mlp_tiles.py"
_spec = importlib.util.spec_from_file_location("mlp_tiles", _PATH)
tfm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tfm)


def test_small_m_uses_half_height_tile():
    # M=64 只够一个半块：32 行一档少切一半浪费（扫出来 0.90→1.08×）
    assert tfm.pick_config(64, 32, 48, tfm.torch.float32) == (32, 64, 32, 4, 3)


def test_large_square_uses_wide_tile_and_dtype_decides_width():
    # 2048² 这一档要更宽的 tile 才喂得满张量核
    assert tfm.pick_config(2048, 2048, 2048, tfm.torch.float32) == (128, 128, 32, 8, 3)
    assert tfm.pick_config(2048, 2048, 2048, tfm.torch.float16) == (64, 128, 32, 4, 3)


@pytest.mark.parametrize("shape", [(512, 512, 512), (1024, 512, 1024)])
def test_mid_shapes_use_the_stable_tile(shape):
    m, k, n = shape
    assert tfm.pick_config(m, k, n, tfm.torch.float16) == (64, 64, 32, 4, 3)
    assert tfm.pick_config(m, k, n, tfm.torch.float32) == (64, 64, 32, 4, 3)


def test_threshold_is_inclusive_of_the_boundary():
    """`M*N >= 4e6` 的边界：4,000,000 本身就该进大 tile 档。"""
    assert tfm.pick_config(2000, 8, 2000, tfm.torch.float16) == (64, 128, 32, 4, 3)
    assert tfm.pick_config(1999, 8, 2000, tfm.torch.float16) == (64, 64, 32, 4, 3)
