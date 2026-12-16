"""
Stage 9: Photometric Lighting & Shadow Preservation Engine
Decomposes original room illumination to extract ambient lighting, sunlight, and contact shadows.
"""

import cv2
import numpy as np

from .labels import BED, CEILING, CLOTHES, WALL_DECOR

def _box_filter(im, r):
    return cv2.boxFilter(im, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter_mono(guide01, src01, r=16, eps=0.005):
    """Edge-preserving smoothing: removes fine texture but keeps the outlines of things."""
    g = guide01.astype(np.float32)
    p = src01.astype(np.float32)
    mean_I = _box_filter(g, r)
    mean_p = _box_filter(p, r)
    cov_Ip = _box_filter(g * p, r) - mean_I * mean_p
    var_I = _box_filter(g * g, r) - mean_I * mean_I
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    return np.clip(_box_filter(a, r) * g + _box_filter(b, r), 0.0, 1.0)


def _blur_within(values, weights, sigma):
    """Gaussian blur that only averages where weights > 0, as if nothing else were there."""
    num = cv2.GaussianBlur(values * weights, (0, 0), sigma)
    den = cv2.GaussianBlur(weights, (0, 0), sigma)
    return num / np.maximum(den, 1e-6), den


class LightingEngine:
    def __init__(self):
        pass

    def surface_light(self, room_bgr, surface_mask, keep_out=None, strength=1.0, outlines=0.0):
        """
        How brightly each spot of a surface is lit, from 0 to 1, leaving out the old surface's own pattern.

        The photo's brightness is the light times the old material. Grout lines, marble veins, wood grain
        or a rug belong to the material: if they were taken for light, they would show through the new
        tiles. So the light is the surface's usual brightness around each spot, ignoring spots that stand
        out from it, then smoothed. Broad light from windows and lamps, and shade in corners, stay.

        strength below 1 evens the light out, for surfaces where differences are more often paint or
        material than light (walls: a dark splashback or a painted feature wall).

        outlines above 0 lets the photo's darker outlines show faintly through the new surface. On walls
        these are mostly things the room model missed (a mirror frame, a shelf, a switch), which would
        otherwise vanish under the tiles. Lighter marks, such as marble veins, never show.
        outlines can also be a map, one value per spot, to show them only in some places.
        """
        H, W = room_bgr.shape[:2]
        inside_full = surface_mask > 0
        if keep_out is not None:
            inside_full &= ~(keep_out > 0)
        if np.count_nonzero(inside_full) < 100:
            return np.ones((H, W), dtype=np.float32)

        # The light changes slowly, so it is worked out on a small copy, which is many times faster
        f = min(1.0, 320.0 / max(H, W))
        size = (max(1, int(round(W * f))), max(1, int(round(H * f))))
        L_full = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) / 255.0
        L = cv2.resize(L_full, size, interpolation=cv2.INTER_AREA)
        inside = cv2.resize(inside_full.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
        if np.count_nonzero(inside) < 20:
            return np.ones((H, W), dtype=np.float32)

        sigma = max(3.0, 0.035 * max(size))
        weights = inside.astype(np.float32)
        light, _ = _blur_within(L, weights, sigma)
        for _ in range(3):
            # Spots far from their neighbourhood's usual brightness count less and less
            off = L - light
            spread = 1.4826 * float(np.median(np.abs(off[inside]))) + 0.01
            weights = inside * np.exp(-np.square(off / (2.0 * spread))).astype(np.float32)
            light, support = _blur_within(L, weights, sigma)

        # Where little of the surface around a spot could be trusted, use the wider area's light
        wider, _ = _blur_within(L, inside.astype(np.float32), sigma * 4)
        trust = np.clip(support / 0.25, 0.0, 1.0)
        level = light * trust + wider * (1.0 - trust)

        usual = max(float(np.percentile(level[inside], 80)), 0.02)
        light = np.clip(level / usual, 0.0, 1.0)

        # On a dark surface the brightness differences are mostly reflections, not light, so tone them down
        light = light ** float(np.clip(usual / 0.4, 0.5, 1.0) * strength)
        light = cv2.resize(np.clip(light, 0.4, 1.0), (W, H), interpolation=cv2.INTER_LINEAR)

        if np.any(np.asarray(outlines) > 0):
            gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            sharp = guided_filter_mono(gray, L_full, r=14, eps=0.005)
            level_full = cv2.resize(level, (W, H), interpolation=cv2.INTER_LINEAR)
            darker = np.clip(sharp / np.maximum(level_full, 1e-3), 0.3, 1.0)
            light = light * np.power(darker, outlines)
        return light.astype(np.float32)

    @staticmethod
    def _just_below(things, reach, spread):
        """1 right under the things in the photo, fading to 0 at about reach pixels further down."""
        H, W = things.shape
        # Worked out at a quarter of the size, which is plenty for a soft fade
        h, w = max(1, H // 4), max(1, W // 4)
        small = cv2.resize(things.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        rows_below = np.full(w, np.inf, dtype=np.float32)
        near = np.zeros((h, w), dtype=np.float32)
        for y in range(h):
            rows_below = np.where(small[y], 0.0, rows_below + 1.0)
            near[y] = np.exp(-rows_below * 4.0 / float(reach))
        # A little to each side too, for legs that splay out
        k = 2 * max(1, spread // 4) + 1
        near = cv2.blur(cv2.dilate(near, np.ones((1, k), np.uint8)), (k, 1))
        return cv2.resize(near, (W, H), interpolation=cv2.INTER_LINEAR)

    def compute_advanced_floor_shadows(self, room_bgr, floor_mask, seg_map=None, obstacle_mask=None, wall_mask=None):
        """
        Computes physically realistic, photo-grounded shadow field for the floor:
        1. The room's light from the original photo, without the old floor's pattern (surface_light)
        2. Tight, subtle physical contact crease (4-5px max) directly under obstacle bases
        3. Real architectural baseboard crease along the wall junction
        4. Deep bed cavity occlusion only when a real bed is semantically detected
        """
        H, W = room_bgr.shape[:2]
        fm = (floor_mask > 0) if floor_mask is not None else np.ones((H, W), dtype=bool)

        # 1. The room's light on the floor, without the old floor's pattern. Just below furniture, the
        # photo's darker outlines still show faintly: thin parts the room model misses, such as table and
        # chair legs, would otherwise vanish, and the shade right under furniture stays crisp.
        near_things = 0.0
        if obstacle_mask is not None and np.any(obstacle_mask):
            near_things = self._just_below(obstacle_mask > 0, reach=0.06 * H, spread=max(1, int(0.01 * W)))
        floor_shading = self.surface_light(room_bgr, fm, keep_out=obstacle_mask, outlines=near_things)
        shadow_mult = np.ones((H, W), dtype=np.float32)

        # 2. Tight Physical Contact Grounding: ONLY subtle 4-5px crease directly where objects meet the floor
        if obstacle_mask is not None and np.any(obstacle_mask > 0):
            obs_binary = (obstacle_mask > 0).astype(np.uint8)
            dist_obs = cv2.distanceTransform(1 - obs_binary, cv2.DIST_L2, 3)
            # Gentle crease falloff: 18% max attenuation at contact edge, fully restored within 5 pixels
            crease = np.clip(dist_obs / 5.0, 0.0, 1.0)
            contact_crease = 0.82 + 0.18 * (crease ** 1.5)
            shadow_mult = np.minimum(shadow_mult, contact_crease)

        # 3. Baseboard Crease AO along back wall junction
        if wall_mask is not None and np.any(wall_mask > 0):
            dist_wall = cv2.distanceTransform((~wall_mask).astype(np.uint8), cv2.DIST_L2, 3)
            base_crease = 0.85 + 0.15 * np.clip(dist_wall / 6.0, 0.0, 1.0)
            shadow_mult = np.minimum(shadow_mult, base_crease)

        # 4. Under-Bed Cavity Occlusion (ONLY if a true bed is recognised in the photo)
        if seg_map is not None:
            bed_mask = (seg_map == BED).astype(np.uint8)
            if np.any(bed_mask > 0):
                dist_bed = cv2.distanceTransform((1 - bed_mask).astype(np.uint8), cv2.DIST_L2, 5)
                bed_ao = 0.40 + 0.60 * (np.clip(dist_bed / 16.0, 0.0, 1.0) ** 0.8)
                shadow_mult = np.minimum(shadow_mult, bed_ao)

        total_floor_lighting = np.clip(floor_shading * shadow_mult, 0.05, 1.0)
        return total_floor_lighting.astype(np.float32)

    def compute_advanced_wall_shadows(self, room_bgr, wall_mask, seg_map=None, obstacle_mask=None, floor_mask=None, corner_x=None):
        """
        Computes physically realistic, photo-grounded shadow field for walls:
        1. The room's light from the original photo, evened out a little, with faint darker outlines (surface_light)
        2. Architectural creases: ceiling seam, floor baseboard crease, vertical corner seam
        3. Hanging clothes / frame shadows only when semantically classified
        """
        H, W = room_bgr.shape[:2]
        wm = (wall_mask > 0) if wall_mask is not None else np.ones((H, W), dtype=bool)

        wall_shading = self.surface_light(room_bgr, wm, keep_out=obstacle_mask, strength=0.6, outlines=0.8)
        shadow_mult = np.ones((H, W), dtype=np.float32)

        # Semantic casters if seg_map is present
        if seg_map is not None:
            clothes_mask = np.isin(seg_map, CLOTHES).astype(np.uint8)
            if np.any(clothes_mask > 0):
                M_c = np.float32([[1, 0, 2], [0, 1, 8]])
                sh_c = cv2.warpAffine(clothes_mask, M_c, (W, H))
                c_reg = (sh_c > 0) & (clothes_mask == 0) & wm
                c_blur = cv2.GaussianBlur(c_reg.astype(np.float32), (11, 11), 0)
                shadow_mult = np.minimum(shadow_mult, 1.0 - c_blur * 0.35)

            board_mask = np.isin(seg_map, WALL_DECOR).astype(np.uint8)
            if np.any(board_mask > 0):
                M_b = np.float32([[1, 0, 1], [0, 1, 6]])
                sh_b = cv2.warpAffine(board_mask, M_b, (W, H))
                b_reg = (sh_b > 0) & (board_mask == 0) & wm
                b_blur = cv2.GaussianBlur(b_reg.astype(np.float32), (9, 9), 0)
                shadow_mult = np.minimum(shadow_mult, 1.0 - b_blur * 0.25)

            # Ceiling Crease AO
            if np.any(seg_map == CEILING):
                ceil_dist = cv2.distanceTransform((seg_map != CEILING).astype(np.uint8), cv2.DIST_L2, 3)
                shadow_mult = np.minimum(shadow_mult, 0.85 + 0.15 * np.clip(ceil_dist / 8.0, 0.0, 1.0))

        # Architectural Baseboard Crease AO along bottom baseline meeting floor
        if floor_mask is not None and np.any(floor_mask > 0):
            base_dist = cv2.distanceTransform((~floor_mask).astype(np.uint8), cv2.DIST_L2, 3)
            shadow_mult = np.minimum(shadow_mult, 0.85 + 0.15 * np.clip(base_dist / 6.0, 0.0, 1.0))

        # Vertical Room Corner Crease AO at corner_x
        if corner_x is not None and 10 < corner_x < (W - 10):
            corner_band = np.ones((H, W), dtype=np.float32)
            cx = int(round(corner_x))
            for x in range(max(0, cx - 20), min(W, cx + 20)):
                d_c = abs(x - cx)
                corner_band[:, x] = 0.85 + 0.15 * min(1.0, d_c / 15.0)
            shadow_mult = np.minimum(shadow_mult, corner_band)

        total_wall_lighting = np.clip(wall_shading * shadow_mult, 0.05, 1.0)
        return total_wall_lighting.astype(np.float32)

    def extract_lighting_map(self, room_bgr, floor_mask):
        """
        Extracts the smooth, normalized room lighting multiplier across the floor or active surface.
        Uses large-kernel morphological opening and Gaussian blurring to strip out high-frequency
        textures, seams, and clutter while preserving natural window illumination and room shadows.
        """
        H, W = room_bgr.shape[:2]
        gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # Alternating morphological opening and closing to strip out old tile grout lines, borders, and textures
        k_open = max(15, (int(W * 0.025) | 1))
        open_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        gray_co = cv2.morphologyEx(gray, cv2.MORPH_OPEN, open_elem)
        gray_co = cv2.morphologyEx(gray_co, cv2.MORPH_CLOSE, open_elem)

        # Wide Gaussian blur to capture pure ambient room light field
        blur_k = max(31, (int(W * 0.08) | 1))
        gray_blurred = cv2.GaussianBlur(gray_co.astype(np.float32), (blur_k, blur_k), 0)

        floor_px = gray_blurred[floor_mask > 0] if np.any(floor_mask > 0) else []
        if len(floor_px) > 0:
            white_pt = float(np.percentile(floor_px, 94))
            shadow_map = np.clip(gray_blurred / max(white_pt, 1.0), 0.0, 1.0)
            shadow_map = np.clip(0.68 * shadow_map + 0.32, 0.32, 1.0)
        else:
            shadow_map = np.ones((H, W), dtype=np.float32)

        return shadow_map

    def extract_specular_map(self, room_bgr, active_mask):
        """
        Extracts natural specular reflection highlights from windows and ambient light sources
        present on glossy/polished surfaces in the original room.
        Strips out all high-frequency tile patterns and grout lines so that only true
        macro light source sheens are captured.
        """
        H, W = room_bgr.shape[:2]
        gray_u8 = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Strip high-frequency tile seams and patterns
        k_seam = max(9, int(W * 0.02) | 1)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_seam, k_seam))
        co = cv2.morphologyEx(gray_u8, cv2.MORPH_OPEN, elem)
        co = cv2.morphologyEx(co, cv2.MORPH_CLOSE, elem)

        # 2. Smooth macro light field to capture window illumination zones without tile edges
        smooth_light = cv2.GaussianBlur(co.astype(np.float32), (0, 0), sigmaX=max(20.0, float(W) * 0.03))

        active_px = smooth_light[active_mask > 0] if np.any(active_mask > 0) else []
        if len(active_px) == 0:
            return np.zeros((H, W), dtype=np.float32)

        p80 = float(np.percentile(active_px, 80))
        p98 = max(float(np.percentile(active_px, 98)), p80 + 10.0)

        # 3. Specular sheen ramp from macro light field
        specular = np.clip((smooth_light - p80) / max(1.0, p98 - p80), 0.0, 1.0)
        specular = cv2.GaussianBlur(specular, (0, 0), sigmaX=max(10.0, float(W) * 0.015))
        specular[active_mask == 0] = 0.0

        return specular

    def extract_ambient_luminance(self, room_bgr, sigma=None):
        """
        Extracts smooth, normalized macro ambient luminance field from original room photo (0.0 to 1.0).
        Strips out all high-frequency tile designs, grout lines, seams, and patterns via
        alternating morphological opening & closing, followed by adaptive macro Gaussian blurring,
        while strictly preserving macro lighting gradients, window-light falloff, and room illumination.
        """
        H, W = room_bgr.shape[:2]
        gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Alternating morphological filter to erase both dark seams (grout) and bright patterns
        k_seam = max(9, int(W * 0.02) | 1)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_seam, k_seam))
        co = cv2.morphologyEx(gray, cv2.MORPH_OPEN, elem)
        co = cv2.morphologyEx(co, cv2.MORPH_CLOSE, elem)

        # 2. Adaptive wide Gaussian blur scaled to room geometry to capture pure ambient lighting field
        sigma_val = float(sigma) if (sigma is not None and sigma > 12.0) else max(25.0, float(W) * 0.035)
        luminance_map = cv2.GaussianBlur(co.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma_val)
        return luminance_map
