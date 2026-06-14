import base64
import io
from types import SimpleNamespace

from PIL import Image

from florence_2_runner.pipeline import (
    load_image,
)


def test_load_image_pads_rectangular_inputs_to_square_canvas(tmp_path):
    image = Image.new("RGB", (6, 2), color=(255, 0, 0))
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(image_bytes.getvalue()).decode("ascii")

    loaded, facts = load_image(
        data_url,
        SimpleNamespace(max_image_mb=20, request_timeout_seconds=20, model_cache_dir=tmp_path),
    )

    assert loaded.width == loaded.height == 6
    assert facts["width"] == 6
    assert facts["height"] == 6
    assert facts["source"] == "data_url"
