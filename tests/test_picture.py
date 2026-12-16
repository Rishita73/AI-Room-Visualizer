"""How new tiles are drawn: the old floor's pattern and darkness stay out, walls are tiled whole,
and the skirting board runs straight. Each test uses a small made-up room, so no AI model is needed."""

import cv2
import numpy as np

from pipeline.labels import WALL
from pipeline.lighting_engine import LightingEngine
from pipeline.room_geometry import fallback_geometry
from pipeline.wall_engine import WallEngine

H, W = 480, 640


def grey_photo(lightness):
    """A grey photo with the given lightness (0 to 1) at each spot."""
    return np.repeat((np.clip(lightness, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)


def lower_half():
    floor = np.zeros((H, W), dtype=bool)
    floor[H // 2:] = True
    return floor


def test_old_floor_pattern_does_not_show_through():
    # A black and white chequered floor, lit more brightly on the right
    ys, xs = np.mgrid[0:H, 0:W]
    squares = np.where(((xs // 24) + (ys // 24)) % 2 == 0, 0.25, 0.85)
    light = 0.6 + 0.4 * xs / W
    floor = lower_half()

    shading = LightingEngine().compute_advanced_floor_shadows(grey_photo(squares * light), floor)

    inside = shading[H // 2 + 40:H - 40, 40:W - 40]
    # The squares are gone: along any one column (same light), the shading hardly changes
    assert float(inside.std(axis=0).max()) < 0.03
    # But the light is kept: brighter on the right than on the left
    assert float(inside[:, -20:].mean() - inside[:, :20].mean()) > 0.15


def test_dark_old_floor_does_not_darken_the_new_tiles():
    # Dark tiles with light grout lines between them, evenly lit
    ys, xs = np.mgrid[0:H, 0:W]
    grout = (xs % 24 < 3) | (ys % 24 < 3)
    floor = lower_half()
    photo = grey_photo(np.where(grout, 0.8, 0.12))

    shading = LightingEngine().compute_advanced_floor_shadows(photo, floor)

    assert float(shading[floor].mean()) > 0.9


def make_wall_with_white_patch():
    """A beige wall with a white patch in the middle: a whiteboard, or just a pale bit of wall."""
    photo = np.zeros((H, W, 3), dtype=np.uint8)
    photo[:] = (150, 200, 230)  # beige, in OpenCV's blue-green-red order
    patch = np.zeros((H, W), dtype=bool)
    patch[150:250, 250:400] = True
    photo[patch] = (245, 245, 245)
    seg = np.full((H, W), WALL, dtype=np.int32)
    return photo, seg, patch


def test_pale_bits_of_plain_wall_get_tiled():
    photo, seg, patch = make_wall_with_white_patch()
    model_unsure = np.zeros((H, W), dtype=np.float32)  # the model is sure it is all wall

    wall = WallEngine().extract_wall_mask(seg, image_bgr=photo, object_chance=model_unsure)

    assert wall[patch].all()


def test_things_hung_on_the_wall_are_left_alone():
    photo, seg, patch = make_wall_with_white_patch()
    model_unsure = np.where(patch, 0.6, 0.0).astype(np.float32)  # the model thinks it may be a thing

    wall = WallEngine().extract_wall_mask(seg, image_bgr=photo, object_chance=model_unsure)

    assert not wall[patch].any()
    assert wall[~patch].mean() > 0.95


def wavy_room():
    """Wall above, floor below, meeting along a wavy, blocky line, as the room model finds it."""
    xs = np.arange(W)
    edge = (300 + 6 * np.sign(np.sin(xs / 9.0))).astype(int)
    floor = np.arange(H)[:, None] >= edge[None, :]
    photo = np.full((H, W, 3), 180, dtype=np.uint8)
    return photo, floor, ~floor


def test_skirting_runs_straight_along_a_wavy_edge():
    photo, floor, wall = wavy_room()

    _, board = WallEngine().generate_skirting_strip(
        photo, floor_mask=floor, wall_mask=wall, geometry=fallback_geometry(floor), has_floor=True)

    cols = np.flatnonzero(board.any(axis=0))
    assert len(cols) > 0.8 * W
    top = np.array([np.flatnonzero(board[:, c])[0] for c in cols])
    bottom = np.array([np.flatnonzero(board[:, c])[-1] for c in cols])
    # The edge jumps 12 pixels up and down; the board's edges stay within a couple of pixels
    assert np.ptp(top[20:-20]) <= 3
    assert np.ptp(bottom[20:-20]) <= 3


def test_skirting_leaves_an_untiled_floor_exactly_as_it_was():
    photo, floor, wall = wavy_room()
    photo[floor] = (90, 120, 150)

    drawn, _ = WallEngine().generate_skirting_strip(
        photo, floor_mask=floor, wall_mask=wall, geometry=fallback_geometry(floor), has_floor=False)

    assert np.array_equal(drawn[floor], photo[floor])
