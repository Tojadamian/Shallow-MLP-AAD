"""Check the real scene against the original grid and pixel values."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from .data_real import ALMERIA_DIR, find_almeria_band_paths


def verify_scene(folder: Path, reference: Dict[str, object]) -> List[str]:
    """Return all differences from the recorded mask and band pixels."""
    paths = find_almeria_band_paths(folder)
    width, height = int(reference["width"]), int(reference["height"])
    west, south, east, north = reference["bbox_wgs84"]
    expected_scale = ((east - west) / width, (north - south) / height)
    errors: List[str] = []

    with Image.open(folder / "mask.png") as mask:
        if mask.mode != "L" or mask.size != (width, height):
            errors.append("Mask must be a single-channel image on the original grid.")
        else:
            digest = hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()
            if digest != reference["mask_pixel_sha256"]:
                errors.append("Mask pixels differ from the original mask.")

    for band, path in paths.items():
        with Image.open(path) as image:
            if image.mode != "F" or image.size != (width, height):
                errors.append(f"{band}: expected a {width} x {height} float32 TIFF.")
                continue
            tie = image.tag_v2.get(33922)
            scale = image.tag_v2.get(33550)
            keys = image.tag_v2.get(34735, ())
            entries = [keys[i:i + 4] for i in range(4, len(keys), 4)]
            crs_ok = (2048, 0, 1, 4326) in entries
            if (not tie or not scale or not crs_ok
                    or not np.allclose(tie[:6], (0, 0, 0, west, north, 0), rtol=0, atol=1e-9)
                    or not np.allclose(scale[:2], expected_scale, rtol=0, atol=1e-12)):
                errors.append(f"{band}: GeoTIFF grid or CRS differs from the original.")
            pixels = np.asarray(image, dtype="<f4")
            digest = hashlib.sha256(pixels.tobytes(order="C")).hexdigest()
            if digest != reference["band_pixel_sha256"][band]:
                errors.append(f"{band}: pixel values differ from the original.")
    return errors


def main() -> None:
    reference = json.loads((ALMERIA_DIR / "scene_reference.json").read_text(encoding="utf-8"))
    errors = verify_scene(ALMERIA_DIR, reference)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        raise SystemExit("Scene verification failed. Do not compare it as the original scene.")
    print("The mask, grid, and all ten bands match the recorded reference.")


if __name__ == "__main__":
    main()
