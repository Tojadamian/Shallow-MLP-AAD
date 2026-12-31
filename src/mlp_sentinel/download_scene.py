"""Download the reference grid from Copernicus Data Space."""

import getpass
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

from .data_real import ALMERIA_DIR

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")


def build_request(band: str, reference: dict) -> dict:
    """Build one single-band reflectance request on the reference grid."""
    if band not in BANDS:
        raise ValueError(f"Unknown band: {band}")
    # Build a single-band float32 reflectance evalscript for the Sentinel Hub Process API
    date = reference["date"]
    script = (
        '//VERSION=3\nfunction setup() { return {'
        f'input: [{{bands: ["{band}"], units: "REFLECTANCE"}}], '
        'output: {bands: 1, sampleType: "FLOAT32"}}; }\n'
        f'function evaluatePixel(s) {{ return [s.{band}]; }}'
    )
    return {
        "input": {
            "bounds": {
                "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
                "bbox": reference["bbox_wgs84"],
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {"timeRange": {
                    "from": f"{date}T00:00:00Z", "to": f"{date}T23:59:59Z",
                }},
            }],
        },
        "output": {
            "width": reference["width"], "height": reference["height"],
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": script,
    }


def download_scene(folder: Path, reference: dict, client_id: str, client_secret: str) -> None:
    """Download missing bands without replacing any existing files."""
    # Exchange OAuth client credentials for a short-lived bearer token
    form = urlencode({
        "grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret,
    }).encode("utf-8")
    request = Request(TOKEN_URL, data=form, headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urlopen(request, timeout=60) as response:
        token = json.load(response)["access_token"]

    # Request each missing band and verify its format, dtype, and grid dimensions before saving
    date = reference["date"]
    for band in BANDS:
        matches = list(folder.glob(f"*_{band}_(Raw).tiff"))
        if len(matches) > 1:
            raise FileExistsError(f"{band}: multiple band files found in {folder}.")
        if matches:
            print(f"{band}: existing file found; not replaced.", flush=True)
            continue
        path = folder / f"{date}-00_00_{date}-23_59_Sentinel-2_L2A_{band}_(Raw).tiff"
        request = Request(
            PROCESS_URL, data=json.dumps(build_request(band, reference)).encode("utf-8"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                     "Accept": "image/tiff"},
        )
        with urlopen(request, timeout=300) as response:
            content = response.read()
        # Validate that the service returned a float32 GeoTIFF matching the reference grid
        with Image.open(io.BytesIO(content)) as image:
            if (image.format != "TIFF" or image.mode != "F"
                    or image.size != (reference["width"], reference["height"])):
                raise ValueError(f"{band}: service returned an unexpected image format or size.")
        with path.open("xb") as target:
            target.write(content)
        print(f"{band}: saved {path.name}", flush=True)
    print("Run the scene verification command before running the experiments.")


def main() -> None:
    """Prompt for Copernicus OAuth credentials and download missing Almeria bands."""
    reference = json.loads((ALMERIA_DIR / "scene_reference.json").read_text(encoding="utf-8"))
    client_id = input("Copernicus OAuth client ID: ").strip()
    client_secret = getpass.getpass("Copernicus OAuth client secret: ")
    if not client_id or not client_secret:
        raise ValueError("Both the OAuth client ID and secret are required.")
    download_scene(ALMERIA_DIR, reference, client_id, client_secret)


if __name__ == "__main__":
    main()
