"""
Stage 7 & Stage 8: 3D Perspective Ground Quad & Tile Surface Synthesizer
"""

import cv2
import numpy as np

class PerspectiveEngine:
    def __init__(self):
        pass

    def compute_ground_quad(self, final_mask, ground_plane_info, W, H):
        """
        Computes the 4-corner perspective quad [P1_far_left, P2_far_right, P3_near_right, P4_near_left].
        Prioritizes 3D RANSAC projected plane corners if valid, with robust mask trapezoid fallback.
        """
        if ground_plane_info is not None and ground_plane_info.get("corners_2d") is not None:
            corners = ground_plane_info["corners_2d"]
            if isinstance(corners, (list, np.ndarray)) and len(corners) == 4:
                # Validate that near corners are strictly lower than far corners and outward flaring
                c_fl, c_fr, c_nr, c_nl = corners
                if (c_nr[1] > c_fl[1] + H * 0.1 and c_nl[1] > c_fr[1] + H * 0.1 and 
                    (c_nr[0] - c_nl[0]) >= (c_fr[0] - c_fl[0]) * 0.85):
                    return corners

        ys, xs = np.where(final_mask)
        if len(ys) == 0:
            return [[-int(W * 0.15), int(H * 0.5)], [int(W * 1.15), int(H * 0.5)],
                    [int(W * 1.15), int(H * 1.02)], [-int(W * 0.15), int(H * 1.02)]]

        top_y = float(ys.min())
        bot_y = float(ys.max())
        
        clean = cv2.morphologyEx(
            final_mask.astype(np.uint8), cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(11, W // 45) | 1, max(11, W // 45) | 1))
        )
        col_has = clean.max(axis=0) > 0
        cols = np.where(col_has)[0]
        if len(cols) < 4:
            cols = np.arange(W)
        ftop = (clean > 0).argmax(axis=0).astype(np.float32)
        fbot = (H - 1 - (clean[::-1] > 0).argmax(axis=0)).astype(np.float32)

        near_y = float(np.clip(np.percentile(fbot[cols], 90), top_y + H * 0.15, H - 1))
        near_band = clean[int(max(0, near_y - H * 0.07)):int(near_y) + 1, :].max(axis=0) > 0
        nb = np.where(near_band)[0]
        near_lx = float(nb.min()) if len(nb) else 0.0
        near_rx = float(nb.max()) if len(nb) else float(W - 1)
        if near_lx <= W * 0.05:
            near_lx = -W * 0.10
        if near_rx >= W * 0.95:
            near_rx = W * 1.10

        far_y = float(np.percentile(ftop[cols], 10))
        far_y = float(np.clip(far_y, top_y, near_y - H * 0.12))
        far_band = clean[int(far_y):int(min(H - 1, far_y + H * 0.08)) + 1, :].max(axis=0) > 0
        fb = np.where(far_band)[0]
        if len(fb) > 6:
            far_lx = float(np.percentile(fb, 3))
            far_rx = float(np.percentile(fb, 97))
        else:
            far_lx, far_rx = float(W * 0.35), float(W * 0.65)

        near_w = max(1.0, near_rx - near_lx)
        near_cx = 0.5 * (near_lx + near_rx)
        far_cx = 0.5 * (far_lx + far_rx)
        far_w = float(np.clip(far_rx - far_lx, 0.16 * near_w, 0.88 * near_w))
        far_cx += (near_cx - far_cx) * 0.4
        far_lx, far_rx = far_cx - far_w / 2.0, far_cx + far_w / 2.0

        near_y_ext = H * 1.02

        # Fit angled top baseline
        valid_x = cols[(cols >= far_lx) & (cols <= far_rx)]
        if len(valid_x) > 10:
            vx = valid_x.astype(np.float32)
            vy = ftop[valid_x]
            p_thresh = np.percentile(vy, 75)
            keep = vy <= (p_thresh + H * 0.1)
            if np.count_nonzero(keep) >= 5:
                vx, vy = vx[keep], vy[keep]
            if len(vx) >= 2 and (vx.max() - vx.min()) > 10:
                A = np.column_stack([vx, np.ones(len(vx), dtype=np.float32)])
                m_top, c_top = np.linalg.lstsq(A, vy, rcond=None)[0]
                m_top = float(np.clip(m_top, -0.45, 0.45))
                c_top = float(np.median(vy - m_top * vx))
                y_far_l = float(np.clip(m_top * far_lx + c_top, top_y, near_y - H * 0.1))
                y_far_r = float(np.clip(m_top * far_rx + c_top, top_y, near_y - H * 0.1))
            else:
                y_far_l = y_far_r = far_y
        else:
            y_far_l = y_far_r = far_y

        def _extrap(xf, xn, yf, yn, yt):
            if abs(yn - yf) < 1e-3:
                return xn
            return xf + (yt - yf) / (yn - yf) * (xn - xf)

        nl_x = _extrap(far_lx, near_lx, y_far_l, near_y, near_y_ext)
        nr_x = _extrap(far_rx, near_rx, y_far_r, near_y, near_y_ext)

        return [
            [float(far_lx), float(y_far_l)],
            [float(far_rx), float(y_far_r)],
            [float(nr_x), float(near_y_ext)],
            [float(nl_x), float(near_y_ext)]
        ]

    def compute_room_box_geometry(self, floor_quad, wall_mask, W, H, depth_map=None, floor_mask=None, seg_map=None):
        P_FL = np.array(floor_quad[0], dtype=np.float32)
        P_FR = np.array(floor_quad[1], dtype=np.float32)
        P_NR = np.array(floor_quad[2], dtype=np.float32)
        P_NL = np.array(floor_quad[3], dtype=np.float32)
        pfl_x, pfr_x = float(P_FL[0]), float(P_FR[0])

        wm = wall_mask if wall_mask is not None else np.zeros((H, W), dtype=bool)
        fm = floor_mask if floor_mask is not None else np.zeros((H, W), dtype=bool)

        # 1. Continuous Ceiling Profile across all columns
        ceil_mask = (seg_map == 5) if seg_map is not None else np.zeros((H, W), dtype=bool)
        ceil_y = np.full(W, np.nan, dtype=np.float32)
        for x in range(W):
            ys_c = np.where(ceil_mask[:, x])[0]
            if len(ys_c) > 0:
                ceil_y[x] = float(ys_c.max())
            elif np.any(wm):
                ys_w = np.where(wm[:, x])[0]
                if len(ys_w) > 0 and ys_w.min() < H * 0.45:
                    ceil_y[x] = float(ys_w.min())

        valid_c = np.where(~np.isnan(ceil_y))[0]
        if len(valid_c) > 10:
            interp_c = np.interp(np.arange(W), valid_c, ceil_y[valid_c])
            ksize_c = (int(W // 25) | 1, 1)
            ceil_y_smooth = cv2.GaussianBlur(interp_c.reshape(1, -1), ksize_c, 0).flatten()
        else:
            ceil_y_smooth = np.full(W, H * 0.05, dtype=np.float32)

        # Physical room boundary constraint: near camera edges (x=0, x=W-1), ceiling cannot sink below H * 0.25
        idx_10 = max(10, int(W * 0.12))
        if ceil_y_smooth[0] > H * 0.25:
            ceil_y_smooth[:idx_10] = np.linspace(0.0, ceil_y_smooth[idx_10], idx_10)
        idx_90 = min(W - 10, int(W * 0.88))
        if ceil_y_smooth[-1] > H * 0.25:
            ceil_y_smooth[idx_90:] = np.linspace(ceil_y_smooth[idx_90], 0.0, W - idx_90)

        # 2. Continuous Floor Baseline Profile across all columns
        floor_y = np.full(W, np.nan, dtype=np.float32)
        if np.any(fm):
            for x in range(W):
                ys_f = np.where(fm[:, x])[0]
                if len(ys_f) > 0:
                    floor_y[x] = float(np.percentile(ys_f, 5))

        valid_f = np.where(~np.isnan(floor_y))[0]
        if len(valid_f) > 20:
            interp_f = np.interp(np.arange(W), valid_f, floor_y[valid_f])
            ksize_f = (int(W // 25) | 1, 1)
            floor_y_smooth = cv2.GaussianBlur(interp_f.reshape(1, -1), ksize_f, 0).flatten()
        else:
            floor_y_smooth = np.full(W, H * 0.80, dtype=np.float32)

        # 3. Macro Regional Slope Divergence Corner Detection
        wall_x, wall_z = [], []
        if depth_map is not None and np.any(wm):
            for x in range(W):
                col = wm[:, x]
                if np.count_nonzero(col) > 20:
                    wall_x.append(x)
                    wall_z.append(float(np.median(depth_map[col, x])))

        peaks = []
        if len(wall_x) > 40:
            wall_x_arr = np.array(wall_x, dtype=np.float32)
            wall_z_arr = np.array(wall_z, dtype=np.float32)
            ksize_z = (int(W // 30) | 1, 1)
            wall_z_smooth = cv2.GaussianBlur(wall_z_arr.reshape(1, -1), ksize_z, 0).flatten()
            dz = np.gradient(wall_z_smooth, wall_x_arr)
            ksize_d = (int(W // 25) | 1, 1)
            dz_smooth = cv2.GaussianBlur(dz.reshape(1, -1), ksize_d, 0).flatten()

            wr = max(20, int(W * 0.08))
            scores = np.zeros(len(wall_x), dtype=np.float32)
            for i in range(wr, len(wall_x) - wr):
                xc = int(wall_x[i])
                if not (int(W * 0.15) <= xc <= int(W * 0.85)):
                    continue
                slope_l = float(np.mean(dz_smooth[i - wr : i]))
                slope_r = float(np.mean(dz_smooth[i : i + wr]))
                scores[i] = abs(slope_r - slope_l)

            min_dist = int(W * 0.18)
            pos_scores = scores[scores > 0]
            thresh = max(0.0025, float(np.percentile(pos_scores, 80)) if len(pos_scores) > 0 else 0.0025)
            for i in range(wr, len(wall_x) - wr):
                if scores[i] >= thresh and scores[i] == np.max(scores[max(0, i - min_dist // 2) : min(len(wall_x), i + min_dist // 2 + 1)]):
                    peaks.append((int(wall_x[i]), float(scores[i])))

        # Synthesize detected peaks with floor_quad boundaries
        peaks = sorted(peaks, key=lambda p: p[0])
        final_corners = []
        if len(peaks) >= 2:
            c1, c2 = peaks[0][0], peaks[-1][0]
            if (c2 - c1) > W * 0.20:
                final_corners = [c1, c2]
            else:
                final_corners = [c1 if peaks[0][1] >= peaks[-1][1] else c2]
        elif len(peaks) == 1:
            final_corners = [peaks[0][0]]
        else:
            if pfl_x > W * 0.18 and pfr_x < W * 0.82 and (pfr_x - pfl_x) > W * 0.25:
                final_corners = [int(pfl_x), int(pfr_x)]
            elif pfl_x > W * 0.25:
                final_corners = [int(pfl_x)]
            elif pfr_x < W * 0.75:
                final_corners = [int(pfr_x)]

        # 4. Construct perspective quads based on verified physical room layout
        if len(final_corners) == 2:
            xc1, xc2 = final_corners[0], final_corners[1]
            left_wall_quad = [
                [0.0, float(ceil_y_smooth[0])],
                [float(xc1), float(ceil_y_smooth[xc1])],
                [float(xc1), float(floor_y_smooth[xc1])],
                [0.0, float(floor_y_smooth[0])]
            ]
            back_wall_quad = [
                [float(xc1), float(ceil_y_smooth[xc1])],
                [float(xc2), float(ceil_y_smooth[xc2])],
                [float(xc2), float(floor_y_smooth[xc2])],
                [float(xc1), float(floor_y_smooth[xc1])]
            ]
            right_wall_quad = [
                [float(xc2), float(ceil_y_smooth[xc2])],
                [float(W), float(ceil_y_smooth[-1])],
                [float(W), float(floor_y_smooth[-1])],
                [float(xc2), float(floor_y_smooth[xc2])]
            ]
            return {
                "floor_quad": floor_quad,
                "back_wall_quad": back_wall_quad,
                "left_wall_quad": left_wall_quad,
                "right_wall_quad": right_wall_quad,
                "corners": {
                    "P_FL": [float(xc1), float(floor_y_smooth[xc1])],
                    "P_FR": [float(xc2), float(floor_y_smooth[xc2])],
                    "C_FL": [float(xc1), float(ceil_y_smooth[xc1])],
                    "C_FR": [float(xc2), float(ceil_y_smooth[xc2])],
                    "C_NL": [0.0, float(ceil_y_smooth[0])],
                    "C_NR": [float(W), float(ceil_y_smooth[-1])],
                },
                "is_corner_room": False,
                "is_three_wall_room": True,
                "corner_x": None,
                "horizon_y": 0.5 * (ceil_y_smooth[xc1] + floor_y_smooth[xc1]),
                "lambda": 1.0
            }
        elif len(final_corners) == 1:
            xc = float(final_corners[0])
            left_wall_quad = [
                [0.0, float(ceil_y_smooth[0])],
                [xc, float(ceil_y_smooth[int(xc)])],
                [xc, float(floor_y_smooth[int(xc)])],
                [0.0, float(floor_y_smooth[0])]
            ]
            back_wall_quad = [
                [xc, float(ceil_y_smooth[int(xc)])],
                [float(W), float(ceil_y_smooth[-1])],
                [float(W), float(floor_y_smooth[-1])],
                [xc, float(floor_y_smooth[int(xc)])]
            ]
            right_wall_quad = [
                [float(W), float(ceil_y_smooth[-1])],
                [float(W * 1.15), 0.0],
                [float(W * 1.15), float(H)],
                [float(W), float(floor_y_smooth[-1])]
            ]
            return {
                "floor_quad": floor_quad,
                "back_wall_quad": back_wall_quad,
                "left_wall_quad": left_wall_quad,
                "right_wall_quad": right_wall_quad,
                "corners": {
                    "P_FL": [0.0, float(floor_y_smooth[0])],
                    "P_FC": [xc, float(floor_y_smooth[int(xc)])],
                    "P_FR": [float(W), float(floor_y_smooth[-1])],
                    "C_NL": [0.0, float(ceil_y_smooth[0])],
                    "C_FC": [xc, float(ceil_y_smooth[int(xc)])],
                    "C_FR": [float(W), float(ceil_y_smooth[-1])],
                },
                "corner_x": xc,
                "is_corner_room": True,
                "is_three_wall_room": False,
                "horizon_y": 0.5 * (ceil_y_smooth[int(xc)] + floor_y_smooth[int(xc)]),
                "lambda": 1.0
            }
        else:
            back_wall_quad = [
                [0.0, float(ceil_y_smooth[0])],
                [float(W), float(ceil_y_smooth[-1])],
                [float(W), float(floor_y_smooth[-1])],
                [0.0, float(floor_y_smooth[0])]
            ]
            return {
                "floor_quad": floor_quad,
                "back_wall_quad": back_wall_quad,
                "left_wall_quad": back_wall_quad,
                "right_wall_quad": back_wall_quad,
                "corners": {
                    "P_FL": [0.0, float(floor_y_smooth[0])],
                    "P_FR": [float(W), float(floor_y_smooth[-1])],
                    "C_NL": [0.0, float(ceil_y_smooth[0])],
                    "C_NR": [float(W), float(ceil_y_smooth[-1])],
                },
                "corner_x": None,
                "is_corner_room": False,
                "is_three_wall_room": False,
                "horizon_y": 0.5 * (ceil_y_smooth[W // 2] + floor_y_smooth[W // 2]),
                "lambda": 1.0
            }

    def plan_tiling(self, floor_quad, W, H, ppm=200.0, tile_w_mm=600.0, tile_h_mm=600.0, tile_scale=1.0, is_wall=False):
        """
        Plans tile surface grid dimensions and resolution matching true architectural scale.
        Produces 4-7 tiles across visible room by default (not 40 micro-tiles).
        """
        pw = int(np.clip(W * 1.5, 1400, 2400))
        ph = int(np.clip(H * 1.5, 1000, 2000))

        # Normalize UI scale multiplier (slider default is 0.18)
        raw_scale = float(tile_scale) if tile_scale else 1.0
        if raw_scale <= 0.40:
            size_mult = float(np.clip(raw_scale / 0.18, 0.4, 3.0))
        else:
            size_mult = float(np.clip(raw_scale, 0.4, 3.0))

        tw_mm = float(tile_w_mm) if tile_w_mm else 600.0
        th_mm = float(tile_h_mm) if tile_h_mm else 600.0
        aspect = max(tw_mm, th_mm) / max(1.0, min(tw_mm, th_mm))

        if is_wall:
            if aspect > 2.5: # Wood planks (e.g. 150x900 mm)
                tx = max(1, int(round(3.0 / size_mult)))
                ty = max(2, int(round(2.0 / size_mult)))
            else: # Standard wall tiles / slabs
                tx = max(2, int(round(4.0 / size_mult)))
                ty = max(2, int(round(3.0 / size_mult)))
        else:
            if tw_mm >= 1200.0 or th_mm >= 1200.0: # Large format marble slabs
                tx = max(2, int(round(3.0 / size_mult)))
                ty = max(2, int(round(2.0 / size_mult)))
            elif aspect > 2.5: # Wood planks on floor
                tx = max(2, int(round(4.0 / size_mult)))
                ty = max(3, int(round(6.0 / size_mult)))
            else: # Standard 600x600 or 800x800 floor tiles
                tx = max(3, int(round(5.0 / size_mult)))
                ty = max(2, int(round(4.0 / size_mult)))

        return tx, ty, pw, ph

    def build_surface(self, tile_bgr, pw, ph, tx, ty, pattern="grid", grout_w=0, grout_col=(200, 200, 200), slab=False):
        """
        Builds a high-fidelity tiled surface with seamless random tile rotation/flip
        variants to prevent repetitive stamping patterns in natural stone/wood.
        """
        if slab:
            # Bookmatched slab mode
            top = np.hstack([tile_bgr, cv2.flip(tile_bgr, 1)])
            block = np.vstack([top, cv2.flip(top, 0)])
            return cv2.resize(block, (pw, ph), interpolation=cv2.INTER_AREA)

        surface = np.zeros((ph, pw, 3), dtype=np.uint8)
        cell_w = max(16, pw // max(1, tx))
        cell_h = max(16, ph // max(1, ty))
        cell = cv2.resize(tile_bgr, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

        # Subtle natural variants: 0 deg, 180 deg, flip X, flip Y
        variants = [
            cell,
            cv2.flip(cell, 1),
            cv2.flip(cell, 0),
            cv2.rotate(cell, cv2.ROTATE_180)
        ]

        n_rows = int(np.ceil(ph / cell_h)) + 2
        n_cols = int(np.ceil(pw / cell_w)) + 2

        for r in range(n_rows):
            ox = (cell_w // 2) if (pattern == "brick" and (r % 2)) else 0
            for c in range(-1, n_cols):
                x1, y1 = c * cell_w + ox, r * cell_h
                x2, y2 = x1 + cell_w, y1 + cell_h

                dst_x1 = max(0, x1)
                dst_y1 = max(0, y1)
                dst_x2 = min(pw, x2)
                dst_y2 = min(ph, y2)
                src_x1 = max(0, -x1)
                src_y1 = max(0, -y1)
                src_x2 = src_x1 + (dst_x2 - dst_x1)
                src_y2 = src_y1 + (dst_y2 - dst_y1)

                if dst_x2 > dst_x1 and dst_y2 > dst_y1:
                    v = variants[(r * 3 + (c + 2) * 7) % 4]
                    surface[dst_y1:dst_y2, dst_x1:dst_x2] = v[src_y1:src_y2, src_x1:src_x2]

        # Apply realistic grout lines
        gw = int(max(0, grout_w))
        if gw > 0:
            g_col = tuple(int(c) for c in grout_col)
            # Continuous horizontal seams
            for r in range(n_rows + 1):
                y = min(ph - 1, r * cell_h)
                surface[max(0, y - gw // 2):min(ph, y + (gw + 1) // 2), :] = g_col

            if pattern == "brick":
                # Staggered vertical seams per row
                for r in range(n_rows):
                    y1 = r * cell_h
                    y2 = min(ph, (r + 1) * cell_h)
                    ox = (cell_w // 2) if (r % 2) else 0
                    for c in range(-1, n_cols + 1):
                        x = c * cell_w + ox
                        if 0 <= x < pw:
                            surface[y1:y2, max(0, x - gw // 2):min(pw, x + (gw + 1) // 2)] = g_col
            else:
                # Continuous vertical seams for standard grid
                for c in range(n_cols + 1):
                    x = min(pw - 1, c * cell_w)
                    surface[:, max(0, x - gw // 2):min(pw, x + (gw + 1) // 2)] = g_col

        return surface

    def warp_to_quad(self, surface, floor_quad, W, H):
        """Applies perspective homography warping to project the flat tile surface into room perspective."""
        ph, pw = surface.shape[:2]
        src_pts = np.array([
            [0, 0],
            [pw - 1, 0],
            [pw - 1, ph - 1],
            [0, ph - 1]
        ], dtype=np.float32)
        dst_pts = np.array(floor_quad, dtype=np.float32)

        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(surface, H_mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped
