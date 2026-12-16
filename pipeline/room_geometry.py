"""
Real-world room geometry from a single photo.

1. Camera:  lens, tilt and turn are recovered from the straight lines in the photo and
            from the AI depth map, assuming walls are vertical and meet at right angles.
2. Scale:   metres come from things whose size is known (ceiling, doors, worktops, sofas...).
3. Room:    floor and walls are measured on their own planes, so far-away floor counts for
            more than the few pixels it covers.

The depth model returns INVERSE depth: 1 / distance, times an unknown factor, plus an
unknown offset. The bigger the number, the closer the surface.

Room axes: x = right, y = down, z = into the room, with the camera at (0, 0, 0).
"""

import cv2
import numpy as np

# ADE20K ids
FLOOR, CEILING, RUG, MIRROR = 3, 5, 28, 27
WINDOWS_AND_DOORS = (8, 14, 58)
MOVABLE = (7, 15, 17, 19, 23, 30, 31, 33, 36, 39, 57, 64, 66, 75, 97, 110, 125, 132, 135, 142)

# id: (name, usual height in metres, how much it varies as a log-ratio)
HEIGHT_REFERENCES = {
    5: ("ceiling", 2.75, 0.11),
    14: ("door", 2.08, 0.08),
    50: ("fridge", 1.78, 0.09),
    70: ("worktop", 0.90, 0.06),
    73: ("kitchen island", 0.91, 0.06),
    71: ("stove", 0.90, 0.08),
    47: ("sink", 0.88, 0.11),
    19: ("chair", 0.85, 0.11),
    30: ("armchair", 0.85, 0.16),
    23: ("sofa", 0.82, 0.14),
    15: ("table", 0.75, 0.12),
    33: ("desk", 0.75, 0.10),
    37: ("bathtub", 0.58, 0.12),
    64: ("coffee table", 0.42, 0.24),
    65: ("toilet", 0.55, 0.35),
    7: ("bed", 0.80, 0.30),
}
CAMERA_HEIGHT = (1.35, 0.22)  # only decides the scale when nothing better is visible
MIN_DOWNWARD = 0.035          # floor must sit at least ~2 degrees below the horizon
MAX_ROOM_M = 15.0
USUAL_CEILING = 2.75
SQFT_PER_M2, FT_PER_M = 10.7639, 3.28084
DOORWAY_M = 0.9               # skirting skips one doorway


def _rotation(pitch, roll, yaw):
    """Camera-from-room rotations, one per row of angles. Columns are room x, down and z."""
    p, r, y = (np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in (pitch, roll, yaw))
    cp, sp, cr, sr, cy, sy = np.cos(p), np.sin(p), np.cos(r), np.sin(r), np.cos(y), np.sin(y)
    R = np.empty((len(p), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = cr * cy - sr * sp * sy, -sr * cp, cr * sy + sr * sp * cy
    R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = sr * cy + cr * sp * sy, cr * cp, sr * sy - cr * sp * cy
    R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = -cp * sy, sp, cp * cy
    return R


def _sample(mask, count, rng):
    ys, xs = np.where(mask)
    if len(ys) > count:
        pick = rng.choice(len(ys), count, replace=False)
        ys, xs = ys[pick], xs[pick]
    return xs, ys


def _fit_plane(xs, ys, inv_depth, tolerance, rng, tries=250):
    """A flat surface is a straight ramp in inverse depth: value = a*x + b*y + c."""
    A = np.column_stack([xs, ys, np.ones(len(xs))]).astype(np.float64)
    best = np.zeros(len(xs), dtype=bool)
    for _ in range(tries):
        pick = rng.choice(len(xs), 3, replace=False)
        try:
            ramp = np.linalg.solve(A[pick], inv_depth[pick])
        except np.linalg.LinAlgError:
            continue
        inliers = np.abs(A @ ramp - inv_depth) < tolerance
        if np.count_nonzero(inliers) > np.count_nonzero(best):
            best = inliers
    if np.count_nonzero(best) < 10:
        return None, best
    for _ in range(3):
        ramp = np.linalg.lstsq(A[best], inv_depth[best], rcond=None)[0]
        refined = np.abs(A @ ramp - inv_depth) < tolerance
        if np.count_nonzero(refined) < 10:
            break
        best = refined
    return ramp, best


class RoomGeometryEngine:
    """Measures a room from one photo. Returns None when there is not enough floor to work with."""

    def measure(self, image_bgr, seg_map, inverse_depth, floor_mask, wall_mask, focal_px=None):
        if inverse_depth is None or floor_mask is None or np.count_nonzero(floor_mask) < 300:
            return None
        depth = inverse_depth.astype(np.float64)
        spread = float(np.ptp(np.percentile(depth, [1, 99])))
        if spread <= 1e-6:
            return None
        camera = self._solve_camera(image_bgr, seg_map, depth, spread, floor_mask, wall_mask, focal_px)
        if camera is None:
            return None
        height, references, scale_error = self._solve_scale(camera, seg_map, depth, spread)
        camera["h"] = height
        room = self._measure_room(camera, seg_map, depth, spread, floor_mask, wall_mask)
        fit = camera["line_score"] + camera["depth_score"]
        room["confidence"] = "good" if fit > 1.1 and references else "rough"
        room["scale_references"] = references
        room["scale_error"] = scale_error
        return room

    # ------------------------------------------------------------------ camera
    def _line_segments(self, image_bgr, seg_map):
        H, W = image_bgr.shape[:2]
        size = max(H, W)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        zoom = max(1.0, 900.0 / size)
        if zoom > 1.0:
            gray = cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        found = cv2.createLineSegmentDetector().detect(gray)[0]
        if found is None:
            return np.zeros((0, 4)), np.zeros(0)
        lines = found.reshape(-1, 4).astype(np.float64) / zoom
        length = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
        keep = length > size * 0.035
        lines, length = lines[keep], length[keep]
        mid = ((lines[:, :2] + lines[:, 2:]) / 2).astype(int)
        label = seg_map[np.clip(mid[:, 1], 0, H - 1), np.clip(mid[:, 0], 0, W - 1)]
        weight = np.minimum(length / size, 0.25)
        weight = np.where(np.isin(label, MOVABLE), weight * 0.35, weight)  # furniture may stand at an angle
        weight = np.where(np.isin(label, (FLOOR, RUG)), weight * 0.7, weight)  # so may herringbone or rugs
        order = np.argsort(-weight)[:170]
        return lines[order], weight[order]

    @staticmethod
    def _wall_patches(wall_mask, depth, spread):
        """Small flat patches of wall: centre x, y and the ramp (a, b, value at the centre)."""
        H, W = depth.shape
        b = max(8, max(H, W) // 32)
        rows, cols = H // b, W // b
        if wall_mask is None or rows == 0 or cols == 0:
            return np.zeros((0, 5))

        def blocks(image):
            return image[:rows * b, :cols * b].reshape(rows, b, cols, b).transpose(0, 2, 1, 3).reshape(-1, b * b)

        gy, gx = np.mgrid[0:b, 0:b] - (b - 1) / 2.0
        A = np.column_stack([gx.ravel(), gy.ravel(), np.ones(b * b)])
        value = blocks(depth)
        ramp = value @ np.linalg.pinv(A).T
        bumpy = np.sqrt(np.mean((value - ramp @ A.T) ** 2, axis=1))
        keep = (blocks(wall_mask).mean(axis=1) > 0.9) & (bumpy < 0.01 * spread)
        cy, cx = np.mgrid[0:rows, 0:cols] * b + (b - 1) / 2.0
        return np.column_stack([cx.ravel(), cy.ravel(), ramp])[keep]

    @staticmethod
    def _patch_facing(patches, f, cx, cy, offset, R):
        """How much each patch faces along room x, down and z (0 to 1), for each camera direction."""
        offset = np.atleast_1d(offset)
        n = np.empty((len(offset), len(patches), 3))
        a, b = patches[:, 2], patches[:, 3]
        n[:, :, 0], n[:, :, 1] = a * f, b * f
        n[:, :, 2] = a * (cx - patches[:, 0]) + b * (cy - patches[:, 1]) + patches[:, 4] - offset[:, None]
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-12
        return np.clip(np.abs(n @ R), 0.0, 1.0)

    def _solve_camera(self, image_bgr, seg_map, depth, spread, floor_mask, wall_mask, focal_px):
        H, W = depth.shape
        size, cx = float(max(H, W)), W / 2.0
        rng = np.random.default_rng(1)

        lines, line_weight = self._line_segments(image_bgr, seg_map)
        fx, fy = _sample(floor_mask, 1500, rng)
        floor_all = np.column_stack([fx[:500], fy[:500]]).astype(np.float64)
        _, inliers = _fit_plane(fx, fy, depth[fy, fx], 0.02 * spread, rng)
        if np.count_nonzero(inliers) < 50:
            return None
        fx, fy = fx[inliers], fy[inliers]
        floor_xy, floor_value = np.column_stack([fx, fy]).astype(np.float64), depth[fy, fx]
        patches = self._wall_patches(wall_mask, depth, spread)
        if len(patches) > 150:
            patches = patches[rng.choice(len(patches), 150, replace=False)]
        farthest = np.percentile(depth, [0.5, 2, 5, 10])

        line_len = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
        line_tol = (0.012 + 0.6 / np.maximum(line_len, 1.0))[:, None]
        line_share = line_weight / max(line_weight.sum(), 1e-6)

        # Spread of the floor sample, worked out once in pixels
        floor_mean, value_mean = floor_xy.mean(axis=0), floor_value.mean()
        floor_cov = np.cov(floor_xy.T, bias=True)
        value_cov = (floor_xy - floor_mean).T @ (floor_value - value_mean) / len(floor_xy)
        value_var = floor_value.var()

        def rays(points, f, cy):
            return np.column_stack([(points[:, 0] - cx) / f, (points[:, 1] - cy) / f, np.ones(len(points))])

        def score(f, shift, pitch, roll, yaw, coarse=False):
            """Scores many camera directions at once for one lens (f) and horizon shift."""
            few = slice(80 if coarse else None)  # the longest lines are enough to find the neighbourhood
            ends, tolerance, share = lines[few], line_tol[few], line_share[few]
            wall = patches[::3] if coarse and len(patches) > 60 else patches
            cy = H * (0.5 + shift)
            R = _rotation(pitch, roll, yaw)
            down = R[:, :, 1]

            # Straight lines should point along one of the three room directions
            line_score = np.full(len(R), 0.4)
            if len(ends):
                normal = np.cross(rays(ends[:, :2], f, cy), rays(ends[:, 2:], f, cy))
                normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
                off = ((normal / tolerance) @ R.transpose(1, 0, 2).reshape(3, -1)).reshape(len(ends), -1, 3)
                off = np.abs(off)
                off = np.minimum(np.minimum(off[..., 0], off[..., 1]), off[..., 2])
                line_score = share @ np.exp(-0.5 * np.minimum(off * off, 40.0)) / max(share.sum(), 1e-6)

            # Floor: inverse depth must grow in step with how far a pixel is below the horizon
            lean_xy = down[:, :2] / f
            var_q = np.einsum('ni,ij,nj->n', lean_xy, floor_cov, lean_xy)
            cov_q = lean_xy @ value_cov
            gain = cov_q / np.maximum(var_q, 1e-12)
            offset = value_mean - gain * (lean_xy @ (floor_mean - (cx, cy)) + down[:, 2])
            residual = np.sqrt(np.maximum(value_var - gain * cov_q, 0.0)) / spread

            # Walls: must come out vertical and square to the room
            wall_score = np.full(len(R), 0.4)
            if len(wall) >= 6:
                facing = self._patch_facing(wall, f, cx, cy, offset, R)
                lean = facing[:, :, 1]                                              # = sin(lean angle)
                turn = 1.0 - np.maximum(facing[:, :, 0], facing[:, :, 2]) ** 2      # = sin(turn angle) squared
                wall_score = np.mean(0.6 * np.exp(-0.5 * (lean / 0.139) ** 2) + 0.4 * np.exp(-0.5 * turn / 0.174 ** 2), axis=1)
            depth_score = np.where(gain > 0, wall_score - 0.5 * np.minimum(1.0, residual / 0.03), -1.0)

            # Impossible: floor above the horizon, or anything further away than infinity
            above_horizon = np.mean(rays(floor_all, f, cy) @ down.T < MIN_DOWNWARD, axis=0)
            beyond = np.mean(farthest[:, None] < offset + 0.01 * spread, axis=0)

            # Mild preference for ordinary lenses and a roughly level camera
            usual = -0.05 * (np.log(f / size / 0.75) / 0.33) ** 2 if focal_px is None else 0.0
            usual = usual - 0.015 * (np.degrees(roll) / 2.0) ** 2
            if shift:
                usual = usual - 0.03 - 0.03 * (shift / 0.25) ** 2 - 0.03 * (np.degrees(pitch) / 8.0) ** 2
            else:
                usual = usual - 0.03 * ((np.degrees(pitch) - 6.0) / 12.0) ** 2
            total = line_score + 1.1 * depth_score + usual - 4.0 * above_horizon - 0.5 * beyond
            return total, line_score, depth_score, gain, offset

        # Coarse search. Either the camera is simply tilted, or the photo was also cropped / taken
        # with a shift lens, which moves the horizon off-centre (common in interior shots).
        lenses = [focal_px / size] if focal_px else [0.45, 0.56, 0.68, 0.83, 1.0, 1.25]
        rolls, yaws = np.radians([-2.0, 0.0, 2.0]), np.radians(np.arange(-45.0, 45.0, 3.0))
        shifts = [0.0] + [s for s in np.arange(-0.6, 0.21, 0.05) if abs(s) > 0.01]
        found = []
        for lens in lenses:
            for shift in shifts:
                pitches = np.radians(np.arange(-12.0, 40.0, 3.0)) if shift == 0.0 else np.radians([0.0, 8.0])
                P, Q, Y = (g.ravel() for g in np.meshgrid(pitches, rolls, yaws, indexing='ij'))
                total = score(lens * size, shift, P, Q, Y, coarse=True)[0]
                for i in np.argsort(-total)[:6]:
                    found.append((total[i], np.log(lens), shift, P[i], Q[i], Y[i]))
        found.sort(key=lambda c: -c[0])

        # Polish a varied set of candidates briefly, then finish only the most promising ones
        starts = []
        for cand in found:
            x = np.array(cand[1:])
            if all(np.any(np.abs(x - s) > (0.25, 0.08, 0.08, 1.0, 0.12)) for s in starts):
                starts.append(x)
            if len(starts) == 16:
                break

        # Each round tries small turns of the camera together with a small change of lens or horizon
        nudges = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])

        def polish(x, step, rounds):
            current = -np.inf
            for _ in range(rounds):
                best_total, best_x = current, x
                for lens, shift in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                    if (lens and not step[0]) or (shift and not step[1]):
                        continue
                    trial = np.tile(x, (len(nudges), 1))
                    trial[:, 0] += lens * step[0]
                    trial[:, 1] += shift * step[1]
                    trial[:, 2:] += nudges * step[2:]
                    total = score(np.exp(trial[0, 0]) * size, trial[0, 1], *trial[:, 2:].T)[0]
                    k = int(np.argmax(total))
                    if total[k] > best_total + 1e-5:
                        best_total, best_x = total[k], trial[k]
                if best_x is x:
                    step = step * 0.5
                    if step.max() < 1e-3:
                        break
                current, x = best_total, best_x
            return current, x, step

        polished = []
        for x in starts:
            step = np.array([0.0 if focal_px else 0.07, 0.02 if x[1] else 0.0,
                             np.radians(1.0), np.radians(0.7), np.radians(1.2)])
            polished.append(polish(x, step, 5))
        polished.sort(key=lambda c: -c[0])
        _, best_x, _ = max((polish(x, step, 20) for _, x, step in polished[:3]), key=lambda c: c[0])
        best = score(np.exp(best_x[0]) * size, best_x[1], *best_x[2:])

        total, line_score, depth_score, gain, offset = (float(v[0]) for v in best)
        if gain <= 0:
            return None
        return {
            "f": float(np.exp(best_x[0]) * size), "cx": cx, "cy": float(H * (0.5 + best_x[1])),
            "R": _rotation(*best_x[2:])[0], "gain": gain, "offset": offset,
            "line_score": line_score, "depth_score": depth_score,
        }

    # ------------------------------------------------------------------- scale
    @staticmethod
    def _pixel_rays(camera, H, W):
        """Viewing direction of every pixel in room axes: (right, down, into the room)."""
        xx, yy = np.meshgrid((np.arange(W) - camera["cx"]) / camera["f"], (np.arange(H) - camera["cy"]) / camera["f"])
        return np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ camera["R"]

    def _solve_scale(self, camera, seg_map, depth, spread):
        """Camera height in metres, from how tall familiar things look relative to it."""
        H, W = depth.shape
        rays = self._pixel_rays(camera, H, W)
        distance = camera["gain"] / np.maximum(depth - camera["offset"], 1e-3 * spread)  # in camera heights
        height = 1.0 - rays[..., 1] * distance                                           # above the floor
        guesses = [("", np.log(CAMERA_HEIGHT[0]), CAMERA_HEIGHT[1])]
        for label, (name, usual, variation) in HEIGHT_REFERENCES.items():
            count, parts, stats, _ = cv2.connectedComponentsWithStats((seg_map == label).astype(np.uint8))
            tallest = 0.0
            for k in range(1, count):
                if stats[k, cv2.CC_STAT_AREA] < max(60, 0.004 * H * W):
                    continue
                if label != CEILING and stats[k, cv2.CC_STAT_TOP] <= 2:
                    continue  # its top is outside the photo
                inside = cv2.erode((parts == k).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if np.count_nonzero(inside) < 30:
                    continue
                top = np.median(height[inside]) if label == CEILING else np.percentile(height[inside], 96)
                tallest = max(tallest, float(top))
            if tallest > 0.05:
                guesses.append((name, np.log(usual / tallest), variation))

        value = np.array([g[1] for g in guesses])
        sigma = np.array([g[2] for g in guesses])
        estimate = np.average(value, weights=1 / sigma ** 2)
        for _ in range(12):  # references that disagree with the rest lose their say
            weight = 1 / sigma ** 2 / (1 + ((value - estimate) / (1.5 * sigma)) ** 2)
            estimate = np.average(value, weights=weight)
        agree = [g[0] for g in guesses[1:] if abs(g[1] - estimate) < 2.0 * g[2]]
        return float(np.exp(estimate)), agree, float(np.sqrt(1 / weight.sum()))

    # -------------------------------------------------------------------- room
    def _measure_room(self, camera, seg_map, depth, spread, floor_mask, wall_mask):
        H, W = depth.shape
        h = camera["h"]
        rays = self._pixel_rays(camera, H, W)
        distance = h * camera["gain"] / np.maximum(depth - camera["offset"], 1e-3 * spread)
        X, Z = rays[..., 0] * distance, rays[..., 2] * distance
        indoors = np.isfinite(X) & (np.abs(X) < MAX_ROOM_M) & (Z < MAX_ROOM_M) & (Z > 0)

        # Which way does each patch of wall face, and how far away is it?
        patches = self._wall_patches(wall_mask, depth, spread)
        side, back = np.zeros(0), np.zeros(0)
        if len(patches):
            facing = self._patch_facing(patches, camera["f"], camera["cx"], camera["cy"], camera["offset"], camera["R"])[0]
            px, py = patches[:, 0].astype(int), patches[:, 1].astype(int)
            near = indoors[py, px]
            side = X[py, px][near & (facing[:, 0] > 0.9)]
            back = Z[py, px][near & (facing[:, 2] > 0.9)]

        grid = np.zeros((H, W), dtype=bool)
        grid[::2, ::2] = True
        walls = wall_mask if wall_mask is not None else np.zeros((H, W), dtype=bool)
        content = grid & indoors & (floor_mask | walls | np.isin(seg_map, MOVABLE))
        floor = grid & indoors & floor_mask
        if np.count_nonzero(floor) < 30:
            floor = content
        xs, zs, fx, fz = X[content], Z[content], X[floor], Z[floor]
        far = self._wall_position(back, np.percentile(fz, 97), np.percentile(zs, 98))
        right = self._wall_position(side, np.percentile(fx, 98), np.percentile(xs, 98))
        left = -self._wall_position(-side, -np.percentile(fx, 2), -np.percentile(xs, 2))
        # The photographer is standing inside the room
        left, right, far = min(left, -0.3), max(right, 0.3), max(far, 1.0)

        ceiling = seg_map == CEILING
        up = h - rays[..., 1] * distance
        ceiling_seen = np.count_nonzero(ceiling) > 0.005 * H * W
        room_height = float(np.median(up[ceiling])) if ceiling_seen else USUAL_CEILING
        room_height = float(np.clip(room_height, 2.1, 6.0))

        geometry = {
            "f": camera["f"], "cx": camera["cx"], "cy": camera["cy"],
            "R": [float(v) for v in camera["R"].ravel()], "h": h,
            "left": float(left), "right": float(right), "far": float(far), "height": room_height,
        }
        room = self._quantities(geometry, seg_map, floor_mask, wall_mask, rays)
        room["geometry"] = geometry
        # A measurement the customer corrects can only fix the scale if the photo really shows it
        seen = {w["name"] for w in room["walls"]}
        room["height_seen"] = bool(ceiling_seen)
        room["width_seen"] = {"left wall", "right wall"} <= seen
        return room

    @staticmethod
    def _wall_position(distances, floor_reach, fallback):
        """Where most wall patches line up. Nearer ones (pillars, niches, islands) can't be the
        room's wall if the floor carries on behind them."""
        distances = np.asarray([d for d in distances if d > 0.9 * floor_reach])
        if len(distances) < 4:
            return float(max(floor_reach, fallback))
        near = np.abs(distances[:, None] - distances) < 0.06 * distances[:, None] + 0.05
        return float(np.median(distances[near[int(np.argmax(near.sum(axis=1)))]]))

    def _quantities(self, g, seg_map, floor_mask, wall_mask, rays):
        width, length, height = g["right"] - g["left"], g["far"], g["height"]
        H, W = floor_mask.shape

        # Visible floor, measured on the floor itself
        down = rays[..., 1]
        z_floor = g["h"] / np.maximum(down, 1e-6)      # distance along the lens axis
        shown = floor_mask & (down > MIN_DOWNWARD) & (rays[..., 2] * z_floor < g["far"] * 1.1)
        visible_floor = float(np.sum(z_floor[shown] ** 3) / (g["f"] ** 2 * g["h"]))

        plane = wall_partition(g, W, H, rays)
        walls, openings = [], 0.0
        wall_like = wall_mask if wall_mask is not None else np.zeros((H, W), dtype=bool)
        is_opening = np.isin(seg_map, WINDOWS_AND_DOORS)
        for index, (name, offset, axis, span) in enumerate(wall_list(g)):
            on_wall = plane == index
            shown_px = np.count_nonzero(on_wall & wall_like)
            if shown_px < 0.01 * H * W:
                continue
            # Area of each pixel on this wall, then how much of it is windows and doors
            reach = np.abs(offset) / np.maximum(np.abs(rays[..., axis]), 1e-6)
            per_pixel = reach ** 3 / (g["f"] ** 2 * abs(offset))
            opening = float(np.sum(per_pixel[on_wall & is_opening]))
            opening = min(opening, 0.6 * span * height)
            openings += opening
            walls.append({"name": name, "runs_along": "width" if axis == 2 else "length",
                          "length_m": span, "openings_m2": opening})

        floor_area = width * length
        gross_wall = sum(w["length_m"] for w in walls) * height
        return {
            "width_m": width, "length_m": length, "height_m": height,
            "floor_area_m2": floor_area, "visible_floor_m2": min(visible_floor, floor_area),
            "walls": walls, "gross_wall_m2": gross_wall, "wall_openings_m2": openings,
            "wall_area_m2": max(0.0, gross_wall - openings),
            "perimeter_m": 2 * (width + length),
        }


# ---------------------------------------------------------------------- shared
def wall_list(g):
    """(name, position, axis it faces, length) of the three walls a photo can show."""
    return (("back wall", g["far"], 2, g["right"] - g["left"]),
            ("left wall", g["left"], 0, g["far"]),
            ("right wall", g["right"], 0, g["far"]))


def fallback_geometry(floor_mask):
    """An ordinary room seen by an ordinary camera, lined up with the floor. Used when a photo can't be measured."""
    H, W = floor_mask.shape
    f, h, far = 0.75 * max(H, W), CAMERA_HEIGHT[0], 5.0
    rows = np.flatnonzero(floor_mask.any(axis=1))
    top = float(rows[0]) if len(rows) else 0.55 * H
    half = 0.5 * W / f * far
    return {"f": f, "cx": W / 2.0, "cy": min(top, 0.9 * H) - f * h / far,
            "R": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "h": h, "left": -half, "right": half, "far": far, "height": USUAL_CEILING}


def checked_geometry(g):
    """Room geometry comes back from the browser; only accept one that makes sense."""
    try:
        clean = {k: float(g[k]) for k in ("f", "cx", "cy", "h", "left", "right", "far", "height")}
        clean["R"] = [float(v) for v in g["R"]]
    except (KeyError, TypeError, ValueError):
        return None
    R = np.array(clean["R"])
    if len(R) != 9 or not np.all(np.isfinite(R)) or not np.all(np.isfinite([v for k, v in clean.items() if k != "R"])):
        return None
    R = R.reshape(3, 3)
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-2):
        return None
    sensible = (10 < clean["f"] < 1e5 and abs(clean["cx"]) < 1e5 and abs(clean["cy"]) < 1e5
                and 0.05 < clean["h"] < 20 and -60 < clean["left"] < 0 < clean["right"] < 60
                and 0.2 < clean["far"] < 60 and 0.5 < clean["height"] < 30)
    return clean if sensible else None


def room_metrics(room):
    """The measurements the app needs, in feet."""
    if not room:
        return {}
    return {
        "width_ft": round(room["width_m"] * FT_PER_M, 1),
        "length_ft": round(room["length_m"] * FT_PER_M, 1),
        "height_ft": round(room["height_m"] * FT_PER_M, 1),
        "height_seen": room["height_seen"],
        "width_seen": room["width_seen"],
        "floor_area_sqft": round(room["floor_area_m2"] * SQFT_PER_M2, 1),
        "visible_floor_sqft": round(room["visible_floor_m2"] * SQFT_PER_M2, 1),
        "gross_wall_sqft": round(room["gross_wall_m2"] * SQFT_PER_M2, 1),
        "wall_area_sqft": round(room["wall_area_m2"] * SQFT_PER_M2, 1),
        "walls": [{"name": w["name"], "runs_along": w["runs_along"],
                   "openings_sqft": round(w["openings_m2"] * SQFT_PER_M2, 1)} for w in room["walls"]],
        "skirting_linear_ft": round(max(0.0, room["perimeter_m"] - DOORWAY_M) * FT_PER_M, 1),
        "confidence": room["confidence"],
        "scale_references": room["scale_references"],
        "scale_error_pct": round(100 * room["scale_error"]),
    }


def wall_partition(g, W, H, rays=None):
    """Which wall each pixel would hit first: 0 back, 1 left, 2 right."""
    if rays is None:
        rays = RoomGeometryEngine._pixel_rays({**g, "R": np.array(g["R"]).reshape(3, 3)}, H, W)
    reach = []
    for _, offset, axis, _ in wall_list(g):
        with np.errstate(divide='ignore', invalid='ignore'):
            t = offset / rays[..., axis]
        reach.append(np.where(t > 0, t, np.inf))
    return np.argmin(np.stack(reach), axis=0)
