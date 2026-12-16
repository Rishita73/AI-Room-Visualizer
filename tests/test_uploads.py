"""Room photos: bad ones get a plain explanation, and a real one is measured and tiled."""

import base64
import io
import json
import time

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT


def picture(width, height, kind="JPEG", mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (width, height), 160).save(buffer, kind)
    return buffer.getvalue()


def cut_off_photo() -> bytes:
    """A real photo whose second half never arrived."""
    noise = np.random.default_rng(1).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(noise).save(buffer, "JPEG")
    return buffer.getvalue()[: buffer.tell() // 2]


BAD_PHOTOS = {
    "empty file": (b"", "The photo is empty. Please choose it again."),
    "not a picture": (b"%PDF-1.7 a document, not a photo",
                      "This photo couldn't be opened. Please use a JPG, PNG or WebP picture."),
    "damaged": (cut_off_photo(), "This photo seems to be damaged. Please try another one."),
    "too small": (picture(150, 120), "This photo is too small. Please use one at least 200 pixels on each side."),
    "long and narrow": (picture(1800, 300),
                        "This photo is too long and narrow. Please use a normal photo of the room."),
    "too many pixels": (picture(8000, 7000, "PNG", "1"),
                        "This photo is too large (8000 × 7000 pixels). Please use a smaller one."),
}


@pytest.mark.parametrize("name", BAD_PHOTOS)
def test_bad_photos_are_explained(client, name):
    data, message = BAD_PHOTOS[name]
    response = client.post("/api/segment", files={"file": ("room.jpg", data, "image/jpeg")})
    assert response.status_code == 400
    assert response.json() == {"detail": message}


def test_oversized_uploads_are_stopped(client):
    data = b"0" * (26 * 1024 * 1024)
    response = client.post("/api/segment", files={"file": ("room.jpg", data, "image/jpeg")})
    assert response.status_code == 413
    assert response.json() == {"detail": "That upload is too large. The limit is 25 MB."}


def test_bad_tile_settings_are_explained(client):
    response = client.post("/api/visualize", files={"room": ("room.jpg", picture(640, 480), "image/jpeg")},
                           data={"floor_tile_wmm": "-5"})
    assert response.status_code == 422
    assert "floor_tile_wmm" in response.json()["detail"]


def test_errors_never_show_internal_details(client, server, monkeypatch):
    def broken(*args):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(server, "_draw_room", broken)
    with type(client)(server.app, raise_server_exceptions=False) as plain_client:
        response = plain_client.post("/api/visualize", files={"room": ("room.jpg", picture(640, 480), "image/jpeg")})
    assert response.status_code == 500
    assert response.json() == {"detail": "Something went wrong on our side. Please try again."}


def data_url_bytes(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


@pytest.mark.slow
def test_room_photo_is_measured_and_tiled(client, server):
    if not server.MODEL_AVAILABLE:
        pytest.skip("The AI models aren't installed on this computer.")
    photo = (ROOT / "images_templates" / "images_bathroom" / "images (1).jpg").read_bytes()
    tile = (ROOT / "assets" / "tile_1.png").read_bytes()

    response = client.post("/api/segment", files={"file": ("room.jpg", photo, "image/jpeg")})
    assert response.status_code == 200
    room = response.json()
    assert room["is_mock"] is False
    size = room["room_metrics"]
    assert 3 < size["width_ft"] < 60 and 3 < size["length_ft"] < 60
    assert 6 < size["height_ft"] < 16

    # The same photo again comes from memory instead of being analysed again
    started = time.monotonic()
    again = client.post("/api/segment", files={"file": ("room.jpg", photo, "image/jpeg")})
    assert again.content == response.content
    assert time.monotonic() - started < 1.5

    floor_mask = data_url_bytes(room["floor_mask"])
    drawn = client.post(
        "/api/visualize",
        files={
            "room": ("room.jpg", photo, "image/jpeg"),
            "floor_tile": ("tile.png", tile, "image/png"),
            "floor_mask": ("floor.png", floor_mask, "image/png"),
            "floor_fg_mask": ("fg.png", data_url_bytes(room["floor_fg_mask"]), "image/png"),
        },
        data={"room_geometry": json.dumps(room["room_geometry"]), "floor_tile_wmm": "600", "floor_tile_hmm": "600"},
    )
    assert drawn.status_code == 200
    result = Image.open(io.BytesIO(data_url_bytes(drawn.json()["image"])))
    assert result.size == (room["width"], room["height"])

    # The floor changed, and the top of the photo (ceiling and walls) did not
    before = np.asarray(Image.open(io.BytesIO(photo)).convert("RGB").resize(result.size), dtype=np.int16)
    after = np.asarray(result.convert("RGB"), dtype=np.int16)
    on_floor = np.asarray(Image.open(io.BytesIO(floor_mask)).getchannel("A")) > 0
    assert np.abs(after - before)[on_floor].mean() > 10
    assert np.abs(after - before)[: result.size[1] // 10].mean() < 6
