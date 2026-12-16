"""
Stage: 3D Multi-Plane Wall Detection, Occlusion Shielding, Perspective Warping & Dimension Estimation
"""

import cv2
import numpy as np
from pipeline.compositor import apply_pbr_finish
from pipeline.labels import FLOOR, OBJECTS, WALL
from pipeline.tile_renderer import RoomPlanes

# How sure the room model must be that a white or coloured patch on the wall is a thing, not wall.
# Clothes and bags hung on a wall score about 0.4; patches of plain wall 0.15 or less.
MOUNTED_OBJECT_CHANCE = 0.25


class WallEngine:
    def __init__(self):
        pass

    def extract_wall_mask(self, seg_map, floor_mask=None, image_bgr=None, object_chance=None):
        """
        Extracts clean, occlusion-free wall mask.
        Enforces strict mutual exclusivity with floor_mask and preserves doors,
        windows, paintings, TVs, ceilings, and all foreground furniture.
        Also keeps out things hung on the wall (clothes, bags, boards) that the room model
        only half recognised. object_chance is the model's own certainty map (see segmentation.py).
        """
        H, W = seg_map.shape[:2]

        wall_raw = (seg_map == WALL).astype(np.uint8) * 255
        if not np.any(wall_raw > 0):
            return np.zeros((H, W), dtype=bool)

        # Build strict wall occluder mask with protected structural objects only
        occluders = np.isin(seg_map, OBJECTS + [FLOOR]).astype(np.uint8) * 255

        # Things hung on the wall that the model called wall: white boards and sheets, or coloured bags and
        # clothes. A white or blue wall looks just the same, so a patch is only kept out when the model,
        # too, thinks it may well be a thing. Without that, whole pieces of plain wall were left untiled.
        if image_bgr is not None and object_chance is not None:
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            s_chan = hsv[:, :, 1]
            v_chan = hsv[:, :, 2]
            b_chan, g_chan, r_chan = image_bgr[:, :, 0], image_bgr[:, :, 1], image_bgr[:, :, 2]

            # Whiteboard/signboard/paper: achromatic white region on wall (low saturation, high value, neutral BGR)
            is_wb = (s_chan < 26) & (v_chan > 175) & (np.abs(r_chan.astype(int) - b_chan.astype(int)) <= 15) & (np.abs(g_chan.astype(int) - b_chan.astype(int)) <= 15)
            # Distinct wall-hung items (pouches, hangers) with distinct hue/chroma from ambient wall
            is_hung = (hsv[:, :, 0] >= 42) & (hsv[:, :, 0] <= 145) & (s_chan > 60)

            cand_mounted = (is_wb | is_hung) & (wall_raw > 0)
            num_m, labels_m, stats_m, _ = cv2.connectedComponentsWithStats(cand_mounted.astype(np.uint8))
            for lbl in range(1, num_m):
                area_m = stats_m[lbl, cv2.CC_STAT_AREA]
                y_m = stats_m[lbl, cv2.CC_STAT_TOP]
                h_m = stats_m[lbl, cv2.CC_STAT_HEIGHT]
                w_m = stats_m[lbl, cv2.CC_STAT_WIDTH]
                if 50 < area_m < (W * H * 0.15) and y_m > (H * 0.12) and (y_m + h_m) < (H * 0.92) and w_m < (W * 0.45):
                    patch = labels_m == lbl
                    if float(object_chance[patch].mean()) >= MOUNTED_OBJECT_CHANCE:
                        occluders[patch] = 255

        # Strict Mutual Exclusivity: Zero overlap between floor and wall
        if floor_mask is not None:
            occluders[floor_mask > 0] = 255

        # Subtract occluders
        wall_clean = wall_raw.copy()
        wall_clean[occluders > 0] = 0

        # Regularize the wall-floor baseboard junction (remove neural network scallop ripples)
        if floor_mask is not None and np.any(wall_clean > 0) and np.any(floor_mask > 0):
            ys_w, xs_w = np.where(wall_clean > 0)
            if len(xs_w) > 20:
                bot_w = {}
                for px, py in zip(xs_w, ys_w):
                    if px not in bot_w or py > bot_w[px]:
                        bot_w[px] = py
                cols = sorted(bot_w.keys())
                if len(cols) > 15:
                    vx = np.array(cols, dtype=np.float32)
                    vy = np.array([bot_w[c] for c in cols], dtype=np.float32)
                    A = np.column_stack([vx, np.ones(len(vx), dtype=np.float32)])
                    m_b, c_b = np.linalg.lstsq(A, vy, rcond=None)[0]
                    # Snap boundary points close to baseline to eliminate wavy scalloping
                    for c in cols:
                        y_line = int(round(m_b * c + c_b))
                        curr_bot = bot_w[c]
                        if abs(curr_bot - y_line) < 14 and 0 <= y_line < H:
                            if y_line > curr_bot:
                                wall_clean[curr_bot:min(y_line + 1, H), c] = 255
                            elif y_line < curr_bot:
                                wall_clean[y_line + 1:curr_bot + 1, c] = 0

        # Morphological Clutter Hole Healing on wall surface (micro-voids only, max 200px)
        cnts_w, hier_w = cv2.findContours(wall_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier_w is not None:
            max_hole_area = min(200, int(W * H * 0.0003))
            for i, c in enumerate(cnts_w):
                if hier_w[0][i][3] != -1:  # Internal hole enclosed by wall
                    if cv2.contourArea(c) < max_hole_area:
                        cv2.drawContours(wall_clean, [c], -1, 255, thickness=-1)

        # Enforce strict protection of all structural occluders and floor mutual exclusivity
        wall_clean[occluders > 0] = 0
        if floor_mask is not None:
            wall_clean[floor_mask > 0] = 0

        # Retain significant connected wall structures
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(wall_clean, connectivity=8)
        clean_mask = np.zeros((H, W), dtype=bool)
        min_wall_area = W * H * 0.002

        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_wall_area:
                clean_mask[labels == lbl] = True

        return clean_mask

    def partition_wall_planes(self, wall_mask, depth_map, W, H, floor_quad=None, room_box=None):
        """
        Partitions the wall mask into discrete 3D physical wall planes with slope-aware perspective quads.
        Snaps wall planes directly to coordinated 3D room-box geometry (Left Wall, Back Wall, Right Wall)
        to guarantee 100% vertex locking and seamless corner alignment across floor and walls.
        """
        if not np.any(wall_mask):
            return []

        # If room_box not supplied, derive from perspective engine if floor_quad available
        if room_box is None and floor_quad is not None and len(floor_quad) >= 4:
            from pipeline.perspective_engine import PerspectiveEngine
            room_box = PerspectiveEngine().compute_room_box_geometry(floor_quad, wall_mask, W, H, depth_map=depth_map)

        # Mesh grid for exact horizontal partition
        yy, xx = np.mgrid[0:H, 0:W]
        planes = []
        min_plane_area = max(100, int(W * H * 0.002))

        # Check for 2-wall corner room configuration
        if room_box is not None and room_box.get("is_corner_room") and room_box.get("corner_x") is not None:
            xc = float(room_box["corner_x"])
            left_quad = room_box["left_wall_quad"]
            back_quad = room_box["back_wall_quad"]

            left_mask = wall_mask & (xx < xc)
            back_mask = wall_mask & (xx >= xc)

            if np.count_nonzero(left_mask) >= min_plane_area:
                ys_l, xs_l = np.where(left_mask)
                bbox_l = [int(xs_l.min()), int(ys_l.min()), int(xs_l.max() - xs_l.min()), int(ys_l.max() - ys_l.min())]
                planes.append({
                    "id": "left_wall_1",
                    "name": "Left Wall",
                    "mask": left_mask,
                    "quad": left_quad,
                    "bbox": bbox_l,
                    "area_px": int(np.count_nonzero(left_mask))
                })

            if np.count_nonzero(back_mask) >= min_plane_area:
                ys_b, xs_b = np.where(back_mask)
                bbox_b = [int(xs_b.min()), int(ys_b.min()), int(xs_b.max() - xs_b.min()), int(ys_b.max() - ys_b.min())]
                planes.insert(0, {
                    "id": "back_wall_1",
                    "name": "Back Wall",
                    "mask": back_mask,
                    "quad": back_quad,
                    "bbox": bbox_b,
                    "area_px": int(np.count_nonzero(back_mask))
                })

            return planes

        if room_box is not None and "corners" in room_box:
            P_FL = room_box["corners"]["P_FL"]
            P_FR = room_box["corners"]["P_FR"]
            cx_left = float(P_FL[0])
            cx_right = float(P_FR[0])

            left_quad = room_box["left_wall_quad"]
            back_quad = room_box["back_wall_quad"]
            right_quad = room_box["right_wall_quad"]
        else:
            cx_left = float(W * 0.25)
            cx_right = float(W * 0.75)
            back_quad = [[0.0, 0.0], [float(W), 0.0], [float(W), float(H * 0.6)], [0.0, float(H * 0.6)]]
            left_quad = [[0.0, 0.0], [cx_left, 0.0], [cx_left, float(H * 0.6)], [0.0, float(H * 0.75)]]
            right_quad = [[cx_right, 0.0], [float(W), 0.0], [float(W), float(H * 0.75)], [cx_right, float(H * 0.6)]]

        # 1. Left Wall Plane (if visible corner is within camera view)
        if cx_left > 15.0:
            left_mask = wall_mask & (xx < cx_left)
            if np.count_nonzero(left_mask) >= min_plane_area:
                ys_l, xs_l = np.where(left_mask)
                bbox_l = [int(xs_l.min()), int(ys_l.min()), int(xs_l.max() - xs_l.min()), int(ys_l.max() - ys_l.min())]
                planes.append({
                    "id": "left_wall_1",
                    "name": "Left Wall",
                    "mask": left_mask,
                    "quad": left_quad,
                    "bbox": bbox_l,
                    "area_px": int(np.count_nonzero(left_mask))
                })

        # 2. Right Wall Plane (if visible corner is within camera view)
        if cx_right < (W - 15.0):
            right_mask = wall_mask & (xx > cx_right)
            if np.count_nonzero(right_mask) >= min_plane_area:
                ys_r, xs_r = np.where(right_mask)
                bbox_r = [int(xs_r.min()), int(ys_r.min()), int(xs_r.max() - xs_r.min()), int(ys_r.max() - ys_r.min())]
                planes.append({
                    "id": "right_wall_1",
                    "name": "Right Wall",
                    "mask": right_mask,
                    "quad": right_quad,
                    "bbox": bbox_r,
                    "area_px": int(np.count_nonzero(right_mask))
                })

        # 3. Back Wall Plane (spans between left and right corner seams, or entire room if single-wall)
        if cx_left > 15.0 and cx_right < (W - 15.0):
            back_mask = wall_mask & (xx >= cx_left) & (xx <= cx_right)
        elif cx_left > 15.0:
            back_mask = wall_mask & (xx >= cx_left)
        elif cx_right < (W - 15.0):
            back_mask = wall_mask & (xx <= cx_right)
        else:
            back_mask = wall_mask.copy()

        if np.count_nonzero(back_mask) >= min_plane_area:
            ys_b, xs_b = np.where(back_mask)
            bbox_b = [int(xs_b.min()), int(ys_b.min()), int(xs_b.max() - xs_b.min()), int(ys_b.max() - ys_b.min())]
            planes.insert(0, {
                "id": "back_wall_1",
                "name": "Back Wall",
                "mask": back_mask,
                "quad": back_quad,
                "bbox": bbox_b,
                "area_px": int(np.count_nonzero(back_mask))
            })

        # Fallback if no plane met the threshold
        if not planes and np.any(wall_mask):
            ys_w, xs_w = np.where(wall_mask)
            planes.append({
                "id": "back_wall_1",
                "name": "Back Wall",
                "mask": wall_mask.copy(),
                "quad": back_quad,
                "bbox": [int(xs_w.min()), int(ys_w.min()), int(xs_w.max() - xs_w.min()), int(ys_w.max() - ys_w.min())],
                "area_px": int(np.count_nonzero(wall_mask))
            })

        return planes

    def apply_wall_material(self, room_bgr, material, mask_bool, shadow_strength=0.55, finish="satin", fg_alpha=None, luminance_map=None):
        """
        Lights a wall material (already drawn in the room's perspective) like the original wall.
        Respects foreground object occlusion so decor/doors/windows remain on top.
        """
        H, W = room_bgr.shape[:2]
        if not np.any(mask_bool):
            return room_bgr

        warped = material

        # 2. Lighting & Shadow Modulation
        if luminance_map is not None:
            s_str = float(np.clip(shadow_strength, 0.0, 1.0))
            eff_gamma = 1.08 * (0.20 + 1.45 * s_str)
            gain = np.clip(luminance_map[..., None], 0.04, 1.0) ** eff_gamma
            material_lit = warped.astype(np.float32) * gain
        else:
            gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            blur_k = int(W * 0.06) | 1
            gray_blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

            wall_px = gray_blurred[mask_bool]
            if len(wall_px) > 0:
                white_pt = float(np.percentile(wall_px, 92))
                shadow_map = np.clip(gray_blurred / max(white_pt, 1.0), 0.0, 1.0)
                shadow_map = np.clip(0.65 * shadow_map + 0.35, 0.0, 1.0)
            else:
                shadow_map = np.ones((H, W), dtype=np.float32)

            light_gain = (1.0 - shadow_strength) + shadow_strength * shadow_map
            material_lit = warped.astype(np.float32) * light_gain[:, :, None]

        # 2b. Physically-Based Rendering (PBR) Finish Modulation
        ref_map = luminance_map if luminance_map is not None else (cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
        material_lit = apply_pbr_finish(
            material_lit=material_lit,
            lighting_ref=ref_map,
            finish=finish,
            specular_map=None,
            is_floor=False,
            surface_mask=mask_bool
        )

        # 3. Crisp Anti-Aliased Edge Feathering Blend (3x3)
        alpha_mask = cv2.GaussianBlur(mask_bool.astype(np.float32), (3, 3), 0)[:, :, None]

        # 3b. Architectural Baseboard Crease AO (Contact Shadow along bottom baseline)
        dist_to_edge = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 3)
        crease_ao = np.clip(dist_to_edge / 6.0, 0.0, 1.0)
        crease_factor = 0.85 + 0.15 * crease_ao[:, :, None]
        material_lit = material_lit * crease_factor

        composite = material_lit * alpha_mask + room_bgr.astype(np.float32) * (1.0 - alpha_mask)

        # 4. Strictly re-composite foreground objects on top if fg_alpha is provided
        if fg_alpha is not None:
            fg_a = fg_alpha[:, :, None] if fg_alpha.ndim == 2 else fg_alpha
            composite = composite * (1.0 - fg_a) + room_bgr.astype(np.float32) * fg_a

        return np.clip(composite, 0, 255).astype(np.uint8)

    def generate_skirting_strip(self, image_bgr, floor_mask, wall_mask, geometry, height_cm=10.0, material="mdf_dark_grey", luminance_map=None, seg_map=None, has_floor=True):
        """
        Inserts a perspective-aligned skirting board (baseboard) along the floor-wall boundary contour.
        - Height: real centimetres at each point along the wall, from the measured room
        - Material: Matte dark grey MDF with top bullnose bevel highlight
        - Contact shadows: 1-2px soft-edged shadow directly above on wall side, and below on floor side.
        - Multiply-blends original room luminance so skirting reacts naturally to lighting.
        - Strictly shields structural objects (door, bed, box, window, hanging clothes) to guarantee 0px diff.
        - Runs along a straight, smoothed line, so a wavy edge between the floor and wall areas does not
          make it ragged. It may cover the very edge of the new floor to stay straight, but where the
          edge strays far from the line (beside furniture), it is left out.
        - If has_floor is False (only wall tiles applied), floor is strictly 100% untouched.
        """
        H, W = image_bgr.shape[:2]
        if floor_mask is None or not np.any(floor_mask > 0) or wall_mask is None or not np.any(wall_mask > 0):
            return image_bgr, np.zeros((H, W), dtype=bool)

        fm_u8 = (floor_mask > 0).astype(np.uint8)
        wm_u8 = (wall_mask > 0).astype(np.uint8)

        # 1. Contact interface strictly where wall directly meets floor
        dil_fm = cv2.dilate(fm_u8, np.ones((5, 5), np.uint8))
        contact = (dil_fm > 0) & (wm_u8 > 0)

        ys_c, xs_c = np.where(contact)
        if len(xs_c) < 10:
            return image_bgr, np.zeros((H, W), dtype=bool)

        # Per-column contact point (the bottom edge of the wall meeting the floor)
        col_pts = {}
        for x, y in zip(xs_c, ys_c):
            if x not in col_pts or y > col_pts[x]:
                col_pts[x] = y

        contact_cols = np.array(sorted(col_pts.keys()))
        contact_ys = np.array([col_pts[c] for c in contact_cols], dtype=np.float32)

        span_min = int(contact_cols.min())
        span_max = int(contact_cols.max())
        span_cols = np.arange(span_min, span_max + 1)

        # The line where wall meets floor is blocky and wavy where the room model was unsure, and dips
        # down beside things standing against the wall. A skirting board is straight, so it follows a
        # smooth line through the lower part of each short stretch (so the board covers small bumps of
        # floor rather than leaving gaps under it), ignoring the dips.
        y_interp = np.interp(span_cols, contact_cols, contact_ys)
        k_win = max(5, int(W * 0.08) | 1)
        padded = np.pad(y_interp, k_win // 2, mode="edge")
        y_ref = np.percentile(np.lib.stride_tricks.sliding_window_view(padded, k_win), 75, axis=1)
        sigma = max(2.0, W * 0.02)
        kernel = np.exp(-0.5 * np.square(np.arange(-int(3 * sigma), int(3 * sigma) + 1) / sigma))
        y_fit = np.convolve(np.pad(y_ref, len(kernel) // 2, mode="edge"), kernel / kernel.sum(), mode="valid")

        # Only along stretches where the wall really meets the floor, not across gaps such as doorways
        has_contact = np.zeros(len(span_cols), dtype=np.uint8)
        has_contact[contact_cols - span_min] = 1
        gap = max(3, int(W * 0.01))
        has_contact = cv2.dilate(has_contact.reshape(-1, 1), np.ones((2 * gap + 1, 1), np.uint8)).ravel() > 0

        # Pixels per metre at each spot along the bottom of the wall
        _, down, _ = RoomPlanes(geometry).rays(span_cols, y_fit)
        strip_h = geometry["f"] * np.maximum(down, 0.02) / geometry["h"] * (float(height_cm) / 100.0)
        strip_h = np.clip(np.round(strip_h), 3, 0.12 * H).astype(int)

        # Build skirting polygon strip with perspective depth scaling
        skirting_mask = np.zeros((H, W), dtype=np.uint8)
        bevel_mask = np.zeros((H, W), dtype=np.uint8)

        drawn = np.zeros(len(span_cols), dtype=bool)
        for idx_c, c in enumerate(span_cols):
            y_base = int(round(y_fit[idx_c]))
            if y_base < 0 or y_base >= H or c < 0 or c >= W or not has_contact[idx_c]:
                continue
            # Where the edge strays far from the line, a straight board would hang in mid-air or cut
            # into something, so it is left out there
            below = y_interp[idx_c] - y_fit[idx_c]
            if below > max(3.0, 0.6 * strip_h[idx_c]) or -below > max(3.0, 1.5 * strip_h[idx_c]):
                continue
            # Sits at bottom of wall, rising up into the wall, and covers any sliver of wall left below the line
            y_bot = max(y_base, int(round(y_interp[idx_c])))
            y_top = max(0, y_base - strip_h[idx_c])

            skirting_mask[y_top:y_bot + 1, c] = 255
            bevel_mask[y_top:min(y_top + 2, y_bot), c] = 255
            drawn[idx_c] = True

        # Leave out pieces too short to look like a board
        min_run = max(5, int(W * 0.02))
        edges = np.flatnonzero(np.diff(np.concatenate(([0], drawn.astype(np.int8), [0]))))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < min_run:
                skirting_mask[:, span_cols[a]:span_cols[b - 1] + 1] = 0
                bevel_mask[:, span_cols[a]:span_cols[b - 1] + 1] = 0

        # Horizontal closure for architectural continuity
        skirting_mask = cv2.morphologyEx(skirting_mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
        bevel_mask = cv2.bitwise_and(bevel_mask, skirting_mask)

        # The board may cover the edge of a new floor to stay straight, but never a floor left as it was
        if not has_floor:
            skirting_mask[fm_u8 > 0] = 0
            bevel_mask[fm_u8 > 0] = 0

        # Structural protection shield (door, bed, box, clothes, window)
        structural_shield = None
        if seg_map is not None:
            structural_shield = np.isin(seg_map, OBJECTS)
            skirting_mask[structural_shield] = 0
            bevel_mask[structural_shield] = 0

        # 1. Base Material: Matte dark grey MDF skirting (BGR: 44, 46, 48)
        skirting_canvas = np.zeros_like(image_bgr, dtype=np.float32)
        skirting_canvas[:] = (44.0, 46.0, 48.0)
        skirting_canvas[bevel_mask > 0] = (78.0, 80.0, 84.0)

        # 2. Modulate with room luminance if provided
        if luminance_map is not None:
            lum_mod = 0.40 + 0.60 * luminance_map[..., None]
            skirting_canvas = skirting_canvas * lum_mod

        # 3. Contact shadows:
        # Above strip on wall side (always applies if wall is active)
        top_dil = cv2.dilate(skirting_mask, np.ones((3, 3), np.uint8))
        top_shadow_zone = ((top_dil > 0) & (skirting_mask == 0) & (wm_u8 > 0)).astype(np.float32)

        # Below strip on floor side:
        # ONLY applies if new floor material was applied (has_floor is True)!
        # If user only applied wall tiles, floor must remain 100% bit-exact untouched!
        if has_floor:
            bot_dil = cv2.dilate(skirting_mask, np.ones((3, 3), np.uint8))
            bot_shadow_zone = ((bot_dil > 0) & (skirting_mask == 0) & (fm_u8 > 0)).astype(np.float32)
        else:
            bot_shadow_zone = np.zeros((H, W), dtype=np.float32)

        if structural_shield is not None:
            top_shadow_zone[structural_shield] = 0.0
            bot_shadow_zone[structural_shield] = 0.0

        top_shadow_blur = cv2.GaussianBlur(top_shadow_zone, (3, 3), 0)
        bot_shadow_blur = cv2.GaussianBlur(bot_shadow_zone, (3, 3), 0)

        out_img = image_bgr.astype(np.float32).copy()
        out_img = out_img * (1.0 - 0.28 * top_shadow_blur[..., None])
        if has_floor:
            out_img = out_img * (1.0 - 0.32 * bot_shadow_blur[..., None])

        strip_alpha = (skirting_mask > 0).astype(np.float32)[..., None]
        out_img = skirting_canvas * strip_alpha + out_img * (1.0 - strip_alpha)

        if structural_shield is not None:
            out_img[structural_shield] = image_bgr[structural_shield]

        # The soft shadow above the board can spread a pixel onto the floor; a floor left as it was stays exact
        if not has_floor:
            out_img[fm_u8 > 0] = image_bgr[fm_u8 > 0]

        return np.clip(out_img, 0, 255).astype(np.uint8), (skirting_mask > 0)
