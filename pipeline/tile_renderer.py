"""
Draws tiles at their real size.

For every pixel of a floor or wall we know where it lies in the room, in metres (see
room_geometry.py). The layout then says which tile covers that spot and which part of the
tile is visible there. Nothing is stretched to fit, so a 200x1200 plank always looks like a
200x1200 plank, and turning the layout turns the joints as well as the picture.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SAMPLES_X, SAMPLES_Y = 2, 3   # looks per pixel; more vertically because floors recede vertically
TEXTURE_PX = 768              # long side of one tile in the sharpest texture
MIN_JOINT_MM = 2.0            # laid patterns need a visible joint to read as a pattern
LAID_PATTERNS = ("herringbone", "chevron", "basketweave", "windmill")

_WORKERS = ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1), thread_name_prefix="tiles")


class TilePhoto:
    """
    Cuts single tiles out of a catalogue photo.

    crop:    the part of the photo that is tile, as fractions (left, top, right, bottom)
    tiles:   how many tiles that part shows (across, down)
    checker: the tiles shown alternate like a chessboard
    fixed:   the tile carries a pattern that must line up, so never turn or flip it
    uneven:  a patterned photo that is clearly brighter on one side (plain tiles are always evened out)
    """
    # Unknown photos: skip the strip where suppliers usually print the name
    DEFAULT = {"crop": (0.03, 0.085, 0.97, 0.975), "tiles": (1, 1), "checker": False, "fixed": False, "uneven": False}

    def __init__(self, photo_bgr, length_m, width_m, guide=None):
        guide = {**self.DEFAULT, **(guide or {})}
        H, W = photo_bgr.shape[:2]
        x0, y0, x1, y1 = guide["crop"]
        x0, x1 = int(round(x0 * W)), int(round(x1 * W))
        y0, y1 = int(round(y0 * H)), int(round(y1 * H))
        shown = photo_bgr[y0:max(y1, y0 + 8), x0:max(x1, x0 + 8)]
        across, down = (max(1, int(n)) for n in guide["tiles"])
        self.checker, self.fixed = bool(guide["checker"]), bool(guide["fixed"])
        self.block = (across, down)
        self.length, self.width = length_m, width_m

        pieces = []
        ch, cw = shown.shape[0] / down, shown.shape[1] / across
        for j in range(down):
            for i in range(across):
                tile = shown[int(j * ch):int((j + 1) * ch), int(i * cw):int((i + 1) * cw)]
                if guide["uneven"] or not self.fixed:
                    tile = self._even_light(tile, self.fixed)
                pieces += self._to_proportion(tile, length_m / width_m)
        self.per_tile = len(pieces) // (across * down)

        # Sharp to blurry versions of every piece, stacked on top of each other
        tw = TEXTURE_PX
        th = max(8, int(round(tw * width_m / length_m)))
        self.levels = []
        while True:
            sized = [cv2.resize(p, (tw, th), interpolation=cv2.INTER_AREA if p.shape[1] >= tw else cv2.INTER_CUBIC) for p in pieces]
            self.levels.append((tw, th, np.vstack(sized)))
            if th <= 4 or tw <= 4:
                break
            tw, th = max(2, tw // 2), max(2, th // 2)
        self.pieces = len(pieces)

    @staticmethod
    def _even_light(tile, patterned):
        """Catalogue photos are brighter on one side; repeated across a floor that shows as patches."""
        small = cv2.resize(tile, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        y, x = np.mgrid[-1:1:48j, -1:1:48j]
        if patterned:  # only a left-right or top-bottom drift, so the design itself is left alone
            small = np.repeat(small.mean(axis=2, keepdims=True), 3, axis=2)
            smooth = np.stack([np.ones_like(x), x, y], axis=-1).reshape(48 * 48, -1)
        else:
            smooth = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1).reshape(48 * 48, -1)
        light = np.log(small + 8.0).reshape(-1, 3)
        curve = smooth @ np.linalg.lstsq(smooth, light, rcond=None)[0]
        gain = np.clip(np.exp(light.mean(axis=0) - curve), 0.7, 1.4).astype(np.float32).reshape(48, 48, 3)
        gain = cv2.resize(gain, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip(tile * gain, 0, 255).astype(np.uint8)

    @staticmethod
    def _to_proportion(tile, wanted):
        """Tiles are cut out of the photo at their real proportions, never squashed to fit."""
        h, w = tile.shape[:2]
        if wanted > 1.2 and h > w * 1.2:
            tile = cv2.rotate(tile, cv2.ROTATE_90_CLOCKWISE)
            h, w = w, h
        have = w / h
        if have > wanted * 1.25:      # photo is wider: several tiles side by side
            size, count = h * wanted, int(have / wanted + 0.1)
            starts = np.linspace(0, w - size, max(1, count))
            return [tile[:, int(s):int(s + size)] for s in starts]
        if wanted > have * 1.25:      # photo is taller: several planks above each other
            size, count = w / wanted, int(wanted / have + 0.1)
            starts = np.linspace(0, h - size, max(1, count))
            return [tile[int(s):int(s + size)] for s in starts]
        return [tile]

    def sample(self, along, across, col, row, texel_m):
        """Colour at a spot on a tile. along/across are metres from the tile's corner."""
        noise = _hash(col, row)
        bx, by = self.block
        if self.checker:
            shown = np.mod(col + row, bx * by)
        else:
            shown = np.mod(row, by) * bx + np.mod(col, bx)
        piece = (shown * self.per_tile + np.mod(noise, self.per_tile)).astype(np.int32)
        if not self.fixed:
            along = np.where((noise >> 5) & 1, self.length - along, along)
            across = np.where((noise >> 6) & 1, self.width - across, across)

        finest = self.length / self.levels[0][0]
        level = np.clip(np.round(np.log2(np.maximum(texel_m / finest, 1.0))), 0, len(self.levels) - 1).astype(np.int8)
        out = np.empty((len(along), 3), dtype=np.float32)
        for k in np.unique(level):
            tw, th, atlas = self.levels[k]
            pick = np.flatnonzero(level == k)
            x = np.clip(along[pick] / self.length * tw - 0.5, 0, tw - 1).astype(np.float32)
            y = np.clip(across[pick] / self.width * th - 0.5, 0, th - 1).astype(np.float32) + (piece[pick] * th).astype(np.float32)
            out[pick] = _remap(atlas, x, y)
        if not self.fixed:
            out *= (0.98 + 0.04 * ((noise >> 8) & 255).astype(np.float32) / 255.0)[:, None]
        return out


def _remap(image, x, y):
    """cv2.remap for a plain list of points (it only accepts images up to 32767 wide)."""
    n = len(x)
    side = 4096
    rows = int(np.ceil(n / side))
    pad = rows * side - n
    mx = np.pad(x, (0, pad)).reshape(rows, side)
    my = np.pad(y, (0, pad)).reshape(rows, side)
    done = []
    for start in range(0, rows, 4096):
        done.append(cv2.remap(image, mx[start:start + 4096], my[start:start + 4096], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3))
    return np.concatenate(done)[:n]


def _hash(col, row):
    """A repeatable random number per tile, so neighbouring tiles don't look cloned."""
    h = (col.astype(np.uint32) * np.uint32(73856093)) ^ (row.astype(np.uint32) * np.uint32(19349663))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return ((h ^ (h >> np.uint32(16))) & np.uint32(0x7FFFFFFF)).astype(np.int32)


class Layout:
    """Where each tile goes. Turns a spot on the floor (u, v in metres) into a tile and a spot on it."""

    def __init__(self, pattern, length_m, width_m):
        self.pattern = pattern or "grid"
        L, S = length_m, width_m
        square = L / S < 1.4
        # Square tiles are cut into strips for patterns that need strips
        if self.pattern in ("herringbone", "chevron"):
            S = L / 3.0 if square else L / max(2, round(L / S))
        elif self.pattern == "basketweave":
            S = L / 2.0 if square else L / max(2, round(L / S))
        elif self.pattern == "windmill":
            if square:
                S = L / 2.0
            else:
                L = 2.0 * S
        self.L, self.S = L, S

    def locate(self, u, v):
        """Returns tile column, tile row, position along and across the tile, and its size there."""
        L, S, p = self.L, self.S, self.pattern
        if p in ("diagonal", "diagonal_brick", "herringbone"):
            c = np.float32(np.sqrt(0.5))
            u, v = (u + v) * c, (v - u) * c
            if p == "herringbone":  # points run into the room, like chevron
                v = -v

        if p == "herringbone":
            k = int(round(L / S))
            i, j = np.floor(u / S), np.floor(v / S)
            r = np.mod(i + j, 2 * k)
            lying = r < k
            first_i, first_j = i - r, j - (r - k)
            along = np.where(lying, u - first_i * S, v - first_j * S)
            across = np.where(lying, v - j * S, u - i * S)
            col = np.where(lying, first_i, i + 100003)
            row = np.where(lying, j, first_j)
            return col, row, along, across, L, S

        if p == "chevron":
            c = L * np.float32(np.sqrt(0.5))
            rise = S * np.float32(np.sqrt(2.0))
            col = np.floor(u / c)
            x = u - col * c
            odd = np.mod(col, 2) == 1
            slid = v + np.where(odd, c - x, x)
            row = np.floor(slid / rise)
            along = np.where(odd, c - x, x) * np.float32(np.sqrt(2.0))
            return col, row, along, (slid - row * rise) * np.float32(np.sqrt(0.5)), L, S

        if p == "basketweave":
            n = int(round(L / S))
            bi, bj = np.floor(u / L), np.floor(v / L)
            x, y = u - bi * L, v - bj * L
            lying = np.mod(bi + bj, 2) == 0
            along, over = np.where(lying, x, y), np.where(lying, y, x)
            strip = np.minimum(np.floor(over / S), n - 1)
            return bi, bj * n + strip, along, over - strip * S, L, S

        if p == "windmill":
            B = L + S
            bi, bj = np.floor(u / B), np.floor(v / B)
            x, y = u - bi * B, v - bj * B
            top, right = (x < L) & (y < S), (x >= L) & (y < L)
            bottom, left = (x >= S) & (y >= L), (x < S) & (y >= S)
            arms = [top, right, bottom, left]
            along = np.select(arms, [x, y, x - S, y - S], x - S)
            across = np.select(arms, [y, x - L, y - L, x], y - S)
            arm = np.select(arms, [0, 1, 2, 3], 4)
            middle = arm == 4
            return bi * 5 + arm, bj, along, across, np.where(middle, L - S, L), np.where(middle, L - S, S)

        if p == "vertical":  # tiles stand upright, neighbouring columns are staggered
            u, v = v, u
        row = np.floor(v / S)
        if p in ("brick", "diagonal_brick", "vertical"):
            u = u - np.mod(row, 2) * (L / 2.0)
        elif p == "brick_third":
            u = u - np.mod(row, 3) * (L / 3.0)
        col = np.floor(u / L)
        return col, row, u - col * L, v - row * S, L, S


class TileRenderer:
    def render(self, plane, mask, tile_bgr, size_mm=(600.0, 600.0), scale=1.0, pattern="grid", rotation=0.0,
               joint_mm=0.0, joint_bgr=(210, 210, 210), brightness=1.0, slab=False, guide=None):
        """
        plane: function giving the real-world (u, v), in metres, of a list of pixels
        mask:  which pixels to draw
        Returns an image with the surface drawn inside the mask (plus a small margin for soft edges).
        """
        H, W = mask.shape
        out = np.zeros((H, W, 3), dtype=np.uint8)
        grown = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
        ys, xs = (c.astype(np.float32) for c in np.nonzero(grown))
        if len(xs) == 0:
            return out

        length_m = max(size_mm) / 1000.0 * scale
        width_m = min(size_mm) / 1000.0 * scale
        if slab or pattern == "slab":
            # One continuous stone: big sheets, each the mirror image of its neighbours
            length_m = width_m = max(1.6, max(size_mm) / 1000.0) * scale
            pattern, joint_mm, mirrored = "grid", 0.0, True
        else:
            mirrored = False
        layout = Layout(pattern, length_m, width_m)
        photo = TilePhoto(tile_bgr, length_m, width_m, guide)
        if pattern in LAID_PATTERNS:
            joint_mm = max(joint_mm, MIN_JOINT_MM)
        joint = joint_mm / 1000.0
        joint_colour = np.array(joint_bgr, dtype=np.float32) * 0.9

        angle = np.radians(rotation)
        ca, sa = np.float32(np.cos(angle)), np.float32(np.sin(angle))

        def spot(dx, dy):
            u, v = plane(xs + dx, ys + dy)
            return u * ca + v * sa, v * ca - u * sa

        # How many metres one look covers decides how sharp the texture may be
        u0, v0 = spot(0.0, 0.0)
        ux, vx = spot(1.0, 0.0)
        uy, vy = spot(0.0, 1.0)
        texel = np.maximum(np.hypot(ux - u0, vx - v0) / SAMPLES_X, np.hypot(uy - u0, vy - v0) / SAMPLES_Y)
        pixel = np.sqrt(np.abs((ux - u0) * (vy - v0) - (uy - u0) * (vx - v0)))

        def look(offset):
            """The colour seen at one point inside every pixel."""
            u, v = spot(*offset)
            col, row, along, across, size_l, size_s = layout.locate(u, v)
            if mirrored:
                along = np.where(np.mod(col, 2) == 1, size_l - along, along)
                across = np.where(np.mod(row, 2) == 1, size_s - across, across)
                col = row = np.zeros(len(along), dtype=np.int32)
            colour = photo.sample(along, across, col.astype(np.int32), row.astype(np.int32), texel)
            if joint > 0:
                edge = np.minimum(np.minimum(along, size_l - along), np.minimum(across, size_s - across))
                # A joint thinner than a pixel is drawn fainter rather than flickering in and out
                half = np.maximum(joint / 2.0, pixel * 0.25)
                strength = np.minimum(1.0, (joint / 2.0) / half) ** 0.6
                colour += (joint_colour - colour) * ((edge < half) * strength)[:, None]
            return colour

        offsets = [((sx + 0.5) / SAMPLES_X - 0.5, (sy + 0.5) / SAMPLES_Y - 0.5)
                   for sy in range(SAMPLES_Y) for sx in range(SAMPLES_X)]
        total = np.zeros((len(xs), 3), dtype=np.float32)
        for colour in _WORKERS.map(look, offsets):
            total += colour
        total *= brightness / (SAMPLES_X * SAMPLES_Y)
        out[grown > 0] = np.clip(total, 0, 255).astype(np.uint8)
        return out


class RoomPlanes:
    """Real-world coordinates on the floor and the three visible walls, from a measured room."""

    def __init__(self, geometry):
        self.g = geometry
        self.R = np.array(geometry["R"], dtype=np.float32).reshape(3, 3)

    def rays(self, x, y):
        f = np.float32(self.g["f"])
        a = (np.asarray(x, dtype=np.float32) - np.float32(self.g["cx"])) / f
        b = (np.asarray(y, dtype=np.float32) - np.float32(self.g["cy"])) / f
        R = self.R
        return (a * R[0, 0] + b * R[1, 0] + R[2, 0],
                a * R[0, 1] + b * R[1, 1] + R[2, 1],
                a * R[0, 2] + b * R[1, 2] + R[2, 2])

    def floor(self, x, y):
        """u runs left to right from the left wall, v from the back wall towards the camera."""
        right, down, into = self.rays(x, y)
        t = self.g["h"] / np.maximum(down, 0.012)
        return (right * t - self.g["left"]).astype(np.float32), (self.g["far"] - into * t).astype(np.float32)

    def wall(self, index):
        """0 back, 1 left, 2 right. u runs left to right as you face the wall, v down from the top tile."""
        g = self.g

        def back(x, y):
            right, down, into = self.rays(x, y)
            t = g["far"] / np.maximum(into, 0.02)
            return (right * t - g["left"]).astype(np.float32), (down * t - g["h"]).astype(np.float32)

        def left(x, y):
            right, down, into = self.rays(x, y)
            t = g["left"] / np.minimum(right, -0.01)
            return (into * t - g["far"]).astype(np.float32), (down * t - g["h"]).astype(np.float32)

        def right_side(x, y):
            right, down, into = self.rays(x, y)
            t = g["right"] / np.maximum(right, 0.01)
            return (g["far"] - into * t).astype(np.float32), (down * t - g["h"]).astype(np.float32)

        return (back, left, right_side)[index]


def checked_guide(raw):
    """A catalogue photo's guide as sent by the browser (see TilePhoto); None if it makes no sense."""
    try:
        x0, y0, x1, y1 = (float(v) for v in raw["crop"])
        across, down = (int(n) for n in raw.get("tiles", (1, 1)))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and 1 <= across <= 8 and 1 <= down <= 8):
        return None
    return {"crop": (x0, y0, x1, y1), "tiles": (across, down),
            **{k: bool(raw.get(k, False)) for k in ("checker", "fixed", "uneven")}}
