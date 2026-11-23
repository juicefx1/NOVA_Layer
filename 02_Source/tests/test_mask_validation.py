import pytest
from PIL import Image

from nova_layer.adapters.persistence.mask_validation import MaskValidationError, validate_mask_png
from nova_layer.adapters.persistence.safe_paths import UnsafePackagePathError


def test_valid_mask_check_preserves_file(tmp_path):
    path = tmp_path / "mask.png"
    Image.new("L", (12, 8), 127).save(path)
    before = path.read_bytes()
    validate_mask_png(tmp_path, "mask.png", width=12, height=8)
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", ["corrupt", "truncated", "wrong_size", "not_png", "rgb"])
def test_invalid_mask_is_rejected(tmp_path, case):
    path = tmp_path / "mask.png"
    Image.new("L", (12, 8), 127).save(path)
    if case == "corrupt":
        path.write_bytes(b"not an image")
    elif case == "truncated":
        path.write_bytes(path.read_bytes()[:40])
    elif case == "not_png":
        Image.new("L", (12, 8), 127).save(path, format="JPEG")
    elif case == "rgb":
        Image.new("RGB", (12, 8), (127, 127, 127)).save(path)
    with pytest.raises(MaskValidationError):
        validate_mask_png(tmp_path, "mask.png", width=13 if case == "wrong_size" else 12, height=8)


def test_unsafe_path_rejected(tmp_path):
    with pytest.raises(UnsafePackagePathError):
        validate_mask_png(tmp_path, "../mask.png", width=12, height=8)
