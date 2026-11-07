import numpy as np
import pytest

pytest.importorskip("onnxruntime")
Image = pytest.importorskip("PIL.Image")

from liveclaim.vision import SIZE, pixels, product_text


def test_promotions_in_brackets_leave_the_name():
    assert product_text("( MUA 1 TANG 6 ) SERUM BỌC NANG [H18] Trắng Da") == "serum bọc nang trắng da"


def test_a_name_that_is_all_brackets_is_kept():
    assert product_text("[COMBO 2]") == "[combo 2]"


def test_pixels_are_square_channels_first_in_minus_one_to_one():
    x = pixels(Image.new("RGB", (640, 360), (255, 0, 0)))
    assert x.shape == (3, SIZE, SIZE) and x.dtype == np.float32
    assert x[0].min() == pytest.approx(1.0) and x[1].max() == pytest.approx(-1.0)
