import io

import pytest
from PIL import Image

from irap_evaluation_server.image_previews import make_image_preview


@pytest.mark.parametrize("size, expected_size", [
    ((2000, 1000), (960, 480)),
    ((600, 1200), (480, 960)),
    ((320, 200), (320, 200)),  # A smaller image is not enlarged.
])
def test_make_image_preview(tmp_path, size, expected_size):
    path = tmp_path / "frame.png"
    Image.new("RGBA", size, (10, 20, 30, 255)).save(path)
    with Image.open(io.BytesIO(make_image_preview(path))) as preview:
        assert (preview.format, preview.mode, preview.size) == ("JPEG", "RGB", expected_size)
