from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.data.split_data import assert_zero_leakage
from src.data.validate_data import validate_single_image


def test_validate_single_image_accepts_valid_rgb(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (128, 128), color=(30, 140, 60)).save(img_path)

    ok, payload = validate_single_image(
        {"filepath": str(img_path), "label": "Recycle"},
        allowed_exts={".jpg", ".jpeg", ".png"},
        min_w=64,
        min_h=64,
    )
    assert ok is True
    assert payload["width"] == 128
    assert payload["height"] == 128


def test_validate_single_image_rejects_corrupt_and_zero_byte(tmp_path: Path) -> None:
    zero_path = tmp_path / "empty.jpg"
    zero_path.write_bytes(b"")

    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not-a-real-jpeg-stream")

    ok_zero, res_zero = validate_single_image(
        {"filepath": str(zero_path), "label": "Compost"},
        allowed_exts={".jpg"},
        min_w=64,
        min_h=64,
    )
    ok_corrupt, res_corrupt = validate_single_image(
        {"filepath": str(corrupt_path), "label": "Landfill"},
        allowed_exts={".jpg"},
        min_w=64,
        min_h=64,
    )

    assert ok_zero is False
    assert res_zero["reason"] == "zero_byte_file"
    assert ok_corrupt is False
    assert res_corrupt["reason"].startswith("corrupt_image")


def test_assert_zero_leakage_passes_clean_splits() -> None:
    df = pd.DataFrame(
        [
            {"filepath": "a.jpg", "md5": "m1", "cluster_id": 1, "split": "train"},
            {"filepath": "b.jpg", "md5": "m2", "cluster_id": 2, "split": "val"},
            {"filepath": "c.jpg", "md5": "m3", "cluster_id": 3, "split": "test"},
        ]
    )
    assert_zero_leakage(df)


def test_assert_zero_leakage_catches_cluster_overlap() -> None:
    df = pd.DataFrame(
        [
            {"filepath": "a.jpg", "md5": "m1", "cluster_id": 10, "split": "train"},
            {"filepath": "b.jpg", "md5": "m2", "cluster_id": 10, "split": "test"},
        ]
    )
    with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
        assert_zero_leakage(df)