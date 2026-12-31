"""Tests for downloading and checking the reference scene."""

import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from mlp_sentinel.download_scene import BANDS, build_request, download_scene
from mlp_sentinel.verify_scene import verify_scene


def _reference():
    pixels = np.array([[0.1, 0.2], [0.3, 0.4]], dtype="<f4")
    mask = np.array([[0, 255], [0, 255]], dtype=np.uint8)
    return {
        "date": "2026-12-28", "bbox_wgs84": [0.0, 0.0, 2.0, 2.0],
        "width": 2, "height": 2,
        "mask_pixel_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        "band_pixel_sha256": {
            b: hashlib.sha256(pixels.tobytes()).hexdigest()
            for b in ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
        },
    }, pixels, mask


def test_verify_scene_detects_wrong_pixels_and_grid(tmp_path):
    reference, pixels, mask = _reference()
    Image.fromarray(mask).save(tmp_path / "mask.png")
    # Write valid GeoTIFF grid tags (pixel scale, tiepoint, and EPSG:4326 key)
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[33550] = (1.0, 1.0, 0.0)
    tags[33922] = (0.0, 0.0, 0.0, 0.0, 2.0, 0.0)
    tags[34735] = (1, 1, 0, 1, 2048, 0, 1, 4326)
    for band in BANDS:
        Image.fromarray(pixels).save(tmp_path / f"test_{band}_(Raw).tiff", tiffinfo=tags)

    assert verify_scene(tmp_path, reference) == []
    Image.fromarray(pixels + 1).save(tmp_path / "test_B02_(Raw).tiff")
    errors = verify_scene(tmp_path, reference)
    assert any("B2: pixel values differ" in error for error in errors)
    assert any("B2: GeoTIFF grid or CRS differs" in error for error in errors)

    Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(tmp_path / "mask.png")
    assert "Mask pixels differ from the original mask." in verify_scene(tmp_path, reference)


def test_download_request_and_existing_files(tmp_path, monkeypatch):
    reference, _, _ = _reference()
    payload = build_request("B02", reference)
    assert payload["input"]["bounds"]["bbox"] == reference["bbox_wgs84"]
    assert payload["output"]["width"] == 2 and payload["output"]["height"] == 2
    assert "FLOAT32" in payload["evalscript"] and "s.B02" in payload["evalscript"]
    with pytest.raises(ValueError, match="Unknown band"):
        build_request("B01", reference)

    requests = []
    image = io.BytesIO()
    Image.fromarray(np.zeros((2, 2), dtype=np.float32)).save(image, format="TIFF")
    tiff_bytes = image.getvalue()

    # Mock Copernicus OAuth token endpoint and Process API TIFF responses
    def fake_open(request, timeout):
        requests.append(request)
        if "openid-connect" in request.full_url:
            return io.BytesIO(json.dumps({"access_token": "test-token"}).encode())
        assert request.get_header("Authorization") == "Bearer test-token"
        return io.BytesIO(tiff_bytes)

    monkeypatch.setattr("mlp_sentinel.download_scene.urlopen", fake_open)
    download_scene(tmp_path, reference, "client", "secret")
    assert len(requests) == 11
    assert len(list(tmp_path.glob("*.tiff"))) == 10
    download_scene(tmp_path, reference, "client", "secret")
    assert len(requests) == 12
    assert all(path.read_bytes() == tiff_bytes for path in tmp_path.glob("*.tiff"))
    (tmp_path / "duplicate_B02_(Raw).tiff").write_bytes(tiff_bytes)
    with pytest.raises(FileExistsError, match="multiple band files"):
        download_scene(tmp_path, reference, "client", "secret")


def test_download_rejects_wrong_image(tmp_path, monkeypatch):
    reference, _, _ = _reference()
    image = io.BytesIO()
    Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(image, format="TIFF")

    # Return an invalid uint8 TIFF instead of float32 to verify strict format rejection
    def fake_open(request, timeout):
        if "openid-connect" in request.full_url:
            return io.BytesIO(b'{"access_token": "test-token"}')
        return io.BytesIO(image.getvalue())

    monkeypatch.setattr("mlp_sentinel.download_scene.urlopen", fake_open)
    with pytest.raises(ValueError, match="unexpected image format or size"):
        download_scene(tmp_path, reference, "client", "secret")
    assert not list(tmp_path.glob("*.tiff"))
