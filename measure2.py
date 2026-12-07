"""Ukur jarak, tinggi orang, dan ukuran objek dari video stereo.

Cara pakai:  python measure2.py        (take 1)
             python measure2.py 2      (take 2)
Saat video jalan : spasi = berhenti di frame ini | a = ukur otomatis | q = keluar
Saat berhenti    : 1-5 = pilih besaran (5 = bagian badan yang terlihat), lalu 3 klik: tengah permukaan benda, ujung 1, ujung 2
                   a = ukur otomatis dengan kotak, mulai dari frame ini
                   r = hapus semua | s = simpan gambar | n = lanjut video | q = keluar
"""
import csv
import sys
import cv2
import numpy as np

ASLI = {"tinggi_orang": 173, "panjang_objek": 13, "lebar_objek": 7.5, "tinggi_objek": 7.5,
        "jarak_orang": 0,
        "tinggi_terlihat": 0}
SCALE = 0.5
Z_MIN = 80
TOL_ORANG = 30
TOL_OBJEK = 7
N_FRAME = 10
WIN = 6
NAMES = ["tinggi_orang", "panjang_objek", "lebar_objek", "tinggi_objek", "tinggi_terlihat"]


def make_matcher(f, baseline):
    num = int(np.ceil(f * SCALE * baseline / Z_MIN / 16)) * 16
    block = 5
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=max(num, 16), blockSize=block,
        P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def depth_map(matcher, left, right, f, baseline):
    small = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None, fx=SCALE, fy=SCALE)
             for i in (left, right)]
    pad = matcher.getNumDisparities()
    small = [cv2.copyMakeBorder(i, 0, 0, pad, 0, cv2.BORDER_CONSTANT) for i in small]
    disp = matcher.compute(*small).astype(np.float32)[:, pad:] / 16.0
    disp = cv2.resize(disp, (left.shape[1], left.shape[0]),
                      interpolation=cv2.INTER_NEAREST) / SCALE
    z = np.zeros_like(disp)
    valid = disp > 1
    z[valid] = f * baseline / disp[valid]
    return z, disp


def clamp_box(box, shape):
    h_img, w_img = shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    w = max(8, min(w, w_img))
    h = max(8, min(h, h_img))
    x = max(0, min(x, w_img - w))
    y = max(0, min(y, h_img - h))
    return (x, y, w, h)


def klt_shift(prev_gray, curr_gray, box, shape):
    x, y, w, h = clamp_box(box, shape)
    pts = cv2.goodFeaturesToTrack(prev_gray[y:y + h, x:x + w],
                                  maxCorners=40, qualityLevel=0.04, minDistance=4)
    if pts is None or len(pts) < 4:
        return None
    pts[:, 0, 0] += x
    pts[:, 0, 1] += y
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None,
                                          winSize=(21, 21), maxLevel=3)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None,
                                           winSize=(21, 21), maxLevel=3)
    good = ((st1.ravel() == 1) & (st2.ravel() == 1)
            & (np.linalg.norm(pts - p0r, axis=2).ravel() < 2.0))
    if np.count_nonzero(good) < 4:
        return None
    delta = (p1[good] - pts[good]).reshape(-1, 2)
    return float(np.median(delta[:, 0])), float(np.median(delta[:, 1]))


def trim_span(profile, center_idx, frac=0.55):
    nz = profile[profile > 0]
    if nz.size == 0:
        return 0, len(profile)
    ref = float(np.percentile(nz, 85))
    keep = profile >= frac * ref
    idx = int(np.clip(center_idx, 0, len(profile) - 1))
    if not keep[idx]:
        valid = np.where(keep)[0]
        if valid.size == 0:
            return 0, len(profile)
        idx = int(valid[np.argmin(np.abs(valid - idx))])
    left_i = idx
    while left_i > 0 and keep[left_i - 1]:
        left_i -= 1
    right_i = idx + 1
    while right_i < len(profile) and keep[right_i]:
        right_i += 1
    return left_i, right_i


class PersonTracker:
    def __init__(self, frame, z, roi, f):
        self.f = f
        self.box = clamp_box(roi, frame.shape)
        res = self._segment(z, self.box, init=True)
        if res is not None:
            self.box = res["box"]
            self.z_ref = res["jarak"]
        else:
            x, y, w, h = self.box
            valid = z[y:y + h, x:x + w]
            valid = valid[valid > 0]
            self.z_ref = float(np.median(valid)) if valid.size > 0 else 0.0

    def _segment(self, z, search_roi, init=False):
        x, y, w, h = clamp_box(search_roi, z.shape)
        part = z[y:y + h, x:x + w]
        if init or self.z_ref <= 0:
            center = part[h // 4:3 * h // 4 + 1, w // 4:3 * w // 4 + 1]
            center = center[center > 0]
            if center.size < 50:
                return None
            z0 = float(np.median(center))
        else:
            valid = part[(part > 0) & (np.abs(part - self.z_ref) < TOL_ORANG)]
            if valid.size < 100:
                return None
            z0 = float(np.median(valid))

        mask = ((part > 0) & (np.abs(part - z0) < TOL_ORANG)).astype(np.uint8)
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            return None
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] < 500:
            return None
        bx, by, bw, bh = [int(v) for v in stats[best, :4]]
        dist = float(np.median(part[(labels == best) & (part > 0)]))
        return {
            "jarak": dist,
            "lebar": float(bw * dist / self.f),
            "tinggi": float(bh * dist / self.f),
            "box": (x + bx, y + by, bw, bh),
        }

    def update(self, prev_gray, curr_gray, z):
        shift = klt_shift(prev_gray, curr_gray, self.box, z.shape)
        bx, by, bw, bh = self.box
        dx, dy = shift if shift is not None else (0.0, 0.0)
        cx = bx + bw / 2.0 + dx
        cy = by + bh / 2.0 + dy
        sw = max(int(bw * 1.45), bw + 120)
        sh = max(int(bh * 1.25), bh + 80)
        res = self._segment(z, (cx - sw / 2.0, cy - sh / 2.0, sw, sh), init=False)
        if res is None:
            res = self._segment(z, (cx - sw * 0.75, cy - sh * 0.75, sw * 1.5, sh * 1.5), init=False)
        if res is not None:
            self.box = res["box"]
            self.z_ref = 0.7 * res["jarak"] + 0.3 * self.z_ref if self.z_ref > 0 else res["jarak"]
        return res


class ObjectTracker:
    def __init__(self, frame, z, roi, f, person_box=None):
        self.f = f
        self.box = clamp_box(roi, frame.shape)
        x, y, w, h = self.box
        part_z = z[y:y + h, x:x + w]
        inner = part_z[h // 5:4 * h // 5 + 1, w // 5:4 * w // 5 + 1]
        valid = inner[inner > 0]
        self.z_ref = float(np.percentile(valid, 40)) if valid.size >= 20 else 0.0
        self.z_init = self.z_ref
        self.w_init, self.h_init = float(w), float(h)

        self.tpl_init = frame[y:y + h, x:x + w].copy()
        self.tpl_curr = self.tpl_init.copy()

        pad_x, pad_y = max(20, w // 2), max(20, h // 2)
        rx, ry, rw, rh = clamp_box((x - pad_x, y - pad_y, w + 2 * pad_x, h + 2 * pad_y), frame.shape)
        hsv_ring = cv2.cvtColor(frame[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2HSV)

        fg_mask = np.zeros((rh, rw), dtype=np.uint8)
        ix0, iy0 = x - rx + max(2, w // 10), y - ry + max(2, h // 10)
        ix1, iy1 = x - rx + w - max(2, w // 10), y - ry + h - max(2, h // 10)
        fg_mask[iy0:iy1, ix0:ix1] = 255

        bg_mask = np.ones((rh, rw), dtype=np.uint8) * 255
        bg_mask[max(0, y - ry - 4):min(rh, y - ry + h + 4),
                max(0, x - rx - 4):min(rw, x - rx + w + 4)] = 0

        hist_fg = cv2.calcHist([hsv_ring], [0, 1, 2], fg_mask, [16, 12, 8], [0, 180, 0, 256, 0, 256])
        hist_bg = cv2.calcHist([hsv_ring], [0, 1, 2], bg_mask, [16, 12, 8], [0, 180, 0, 256, 0, 256])
        hist_fg = hist_fg / max(1.0, hist_fg.sum())
        hist_bg = hist_bg / max(1.0, hist_bg.sum())
        self.fg_prob_lut = (hist_fg + 1e-5) / (hist_fg + hist_bg + 2e-5)

        self.rel_person = None
        if person_box is not None:
            px, py, pw, ph = person_box
            self.rel_person = ((x + w / 2 - (px + pw / 2)) / max(1, pw),
                               (y + h / 2 - (py + ph / 2)) / max(1, ph))
        self.lost_frames = 0

    def _fg_prob_map(self, bgr_patch, blur=7):
        hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
        hb = np.clip((hsv[:, :, 0].astype(np.int32) * 16) // 180, 0, 15)
        sb = np.clip((hsv[:, :, 1].astype(np.int32) * 12) // 256, 0, 11)
        vb = np.clip((hsv[:, :, 2].astype(np.int32) * 8) // 256, 0, 7)
        prob = self.fg_prob_lut[hb, sb, vb].astype(np.float32)
        return cv2.GaussianBlur(prob, (blur, blur), 0) if blur > 1 else prob

    def update(self, prev_gray, curr_gray, frame, z, person_res=None, person_delta=(0.0, 0.0)):
        bx, by, bw, bh = self.box
        cx_prev, cy_prev = bx + bw / 2.0, by + bh / 2.0

        shift = klt_shift(prev_gray, curr_gray, self.box, frame.shape)
        if shift is not None:
            pred_cx, pred_cy = cx_prev + shift[0], cy_prev + shift[1]
        else:
            pred_cx, pred_cy = cx_prev + person_delta[0], cy_prev + person_delta[1]

        if self.lost_frames > 3 and person_res is not None and self.rel_person is not None:
            px, py, pw, ph = person_res["box"]
            pred_cx = px + pw / 2.0 + self.rel_person[0] * pw
            pred_cy = py + ph / 2.0 + self.rel_person[1] * ph

        scale_z = (self.z_init / self.z_ref) if (self.z_init > 0 and self.z_ref > 0) else 1.0
        scale_z = float(np.clip(scale_z, 0.4, 2.5))
        exp_w = max(20, int(round(self.w_init * scale_z)))
        exp_h = max(20, int(round(self.h_init * scale_z)))

        mult = 2.6 if self.lost_frames == 0 else 4.0
        sw = max(int(max(bw, exp_w) * mult), 180)
        sh = max(int(max(bh, exp_h) * mult), 180)
        sx, sy, sw, sh = clamp_box((pred_cx - sw / 2.0, pred_cy - sh / 2.0, sw, sh), frame.shape)
        patch = frame[sy:sy + sh, sx:sx + sw]
        patch_z = z[sy:sy + sh, sx:sx + sw]

        score_tm = np.zeros((sh, sw), dtype=np.float32)
        tw_s = max(12, int(round(self.w_init * scale_z)))
        th_s = max(12, int(round(self.h_init * scale_z)))
        candidates = [(self.tpl_curr, 1.0)]
        if tw_s < sw - 4 and th_s < sh - 4:
            candidates.append((cv2.resize(self.tpl_init, (tw_s, th_s)), 0.95))

        for tpl, weight in candidates:
            th, tw = tpl.shape[:2]
            if th >= sh - 2 or tw >= sw - 2:
                continue
            res_tm = np.clip(cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED), 0.0, 1.0) * weight
            pad_map = np.zeros((sh, sw), dtype=np.float32)
            pad_map[th // 2:th // 2 + res_tm.shape[0], tw // 2:tw // 2 + res_tm.shape[1]] = res_tm
            score_tm = np.maximum(score_tm, pad_map)

        fg_prob = self._fg_prob_map(patch, blur=7)
        combined = 0.55 * score_tm + 0.45 * fg_prob

        if self.z_ref > 0:
            combined[patch_z > self.z_ref + 25] *= 0.2
        if person_res is not None:
            combined[patch_z > person_res["jarak"] + 12] *= 0.2

        _, comb_max, _, comb_loc = cv2.minMaxLoc(combined)
        cx_det = sx + comb_loc[0]
        cy_det = sy + comb_loc[1]

        rw = int(max(exp_w, bw) * 1.35)
        rh = int(max(exp_h, bh) * 1.35)
        rx, ry, rw, rh = clamp_box((cx_det - rw / 2.0, cy_det - rh / 2.0, rw, rh), frame.shape)
        part_z = z[ry:ry + rh, rx:rx + rw]
        sub_fg = self._fg_prob_map(frame[ry:ry + rh, rx:rx + rw], blur=3)

        core_z = part_z[rh // 4:3 * rh // 4 + 1, rw // 4:3 * rw // 4 + 1]
        core_valid = core_z[core_z > 0]
        if self.z_ref > 0:
            near_valid = core_valid[np.abs(core_valid - self.z_ref) < 25]
            if near_valid.size >= 25:
                core_valid = near_valid
        if core_valid.size < 25:
            self.lost_frames += 1
            return None

        z0 = float(np.percentile(core_valid, 35))
        z_mask = ((part_z > 0) & (np.abs(part_z - z0) < TOL_OBJEK)).astype(np.uint8)

        inter = z_mask & (sub_fg > 0.44).astype(np.uint8)
        mask = inter if np.count_nonzero(inter) >= 0.35 * np.count_nonzero(z_mask) else z_mask

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            self.lost_frames += 1
            return None

        local_cx, local_cy = cx_det - rx, cy_det - ry
        min_area = max(80, int(0.15 * exp_w * exp_h))
        best_id, best_dist_sq = -1, 1e18
        for cid in range(1, n):
            if stats[cid, cv2.CC_STAT_AREA] < min_area:
                continue
            dx_c = centroids[cid][0] - local_cx
            dy_c = centroids[cid][1] - local_cy
            d2 = dx_c * dx_c + dy_c * dy_c
            if d2 < best_dist_sq:
                best_dist_sq = d2
                best_id = cid

        if best_id == -1:
            n2, labels2, stats2, centroids2 = cv2.connectedComponentsWithStats(
                cv2.morphologyEx(z_mask, cv2.MORPH_OPEN, kernel))
            if n2 < 2:
                self.lost_frames += 1
                return None
            best2 = 1 + int(np.argmax(stats2[1:, cv2.CC_STAT_AREA]))
            comp_mask = (labels2 == best2).astype(np.uint8)
            c_x, c_y = centroids2[best2]
        else:
            comp_mask = (labels == best_id).astype(np.uint8)
            c_x, c_y = centroids[best_id]

        eroded = cv2.erode(comp_mask, kernel)
        if np.count_nonzero(eroded) >= 0.40 * np.count_nonzero(comp_mask):
            comp_mask = eroded

        x0c, x1c = trim_span(comp_mask.sum(axis=0), int(round(c_x)), frac=0.55)
        y0c, y1c = trim_span(comp_mask[:, x0c:x1c].sum(axis=1), int(round(c_y)), frac=0.55)
        x0c, x1c = trim_span(comp_mask[y0c:y1c, :].sum(axis=0), (x0c + x1c) // 2, frac=0.55)

        if (x1c - x0c) >= 0.45 * min(exp_w, exp_h) and (y1c - y0c) >= 0.45 * min(exp_w, exp_h):
            trimmed = np.zeros_like(comp_mask)
            trimmed[y0c:y1c, x0c:x1c] = comp_mask[y0c:y1c, x0c:x1c]
            obx, oby, obw, obh = x0c, y0c, x1c - x0c, y1c - y0c
        else:
            trimmed = comp_mask
            ys_m, xs_m = np.where(trimmed > 0)
            obx, oby = int(xs_m.min()), int(ys_m.min())
            obw, obh = int(xs_m.max() - obx + 1), int(ys_m.max() - oby + 1)

        pts = np.column_stack(np.where(trimmed > 0))[:, ::-1]
        if len(pts) >= 20:
            (_, _), (rw_r, rh_r), ang = cv2.minAreaRect(pts.astype(np.float32))
            meas_w_px, meas_h_px = (rh_r, rw_r) if abs(ang) > 45 else (rw_r, rh_r)
        else:
            meas_w_px, meas_h_px = float(obw), float(obh)

        z_vals = part_z[(trimmed > 0) & (part_z > 0)]
        dist = float(np.median(z_vals)) if z_vals.size > 0 else float(z0)
        new_box = (rx + obx, ry + oby, obw, obh)
        self.box = new_box
        self.z_ref = 0.7 * dist + 0.3 * self.z_ref if self.z_ref > 0 else dist
        self.lost_frames = 0

        if comb_max > 0.40 and obw >= 0.45 * exp_w and obh >= 0.45 * exp_h:
            self.tpl_curr = frame[new_box[1]:new_box[1] + obh, new_box[0]:new_box[0] + obw].copy()

        return {
            "jarak": dist,
            "lebar": float(meas_w_px * dist / self.f),
            "tinggi": float(meas_h_px * dist / self.f),
            "box": new_box,
        }


def select(title, img):
    s = min(1.0, 1280 / img.shape[1], 720 / img.shape[0])
    roi = cv2.selectROI(title, cv2.resize(img, None, fx=s, fy=s), showCrosshair=False)
    cv2.destroyWindow(title)
    if roi[2] == 0 or roi[3] == 0:
        raise SystemExit("Kotak tidak dipilih")
    return tuple(int(v / s) for v in roi)


def point_disparity(disps, u, v):
    values = np.concatenate([
        d[max(0, v - WIN):v + WIN + 1, max(0, u - WIN):u + WIN + 1].ravel() for d in disps])
    values = values[values > 1]
    if values.size < 20:
        return None
    front = np.percentile(values, 85)
    return float(np.median(values[np.abs(values - front) < 0.05 * front]))


def to_3d(point, d, f, cx, cy, baseline):
    z = f * baseline / d
    return np.array([(point[0] - cx) * z / f, (point[1] - cy) * z / f, z])


def draw(img, results, points, mouse, active):
    s = 1280 / img.shape[1]
    view = cv2.resize(img, None, fx=s, fy=s)
    for name, r in results.items():
        a, b = [(int(p[0] * s), int(p[1] * s)) for p in r["titik"]]
        cv2.line(view, a, b, (0, 255, 0), 2)
        cv2.putText(view, f"{name}: {r['cm']:.1f} cm", (a[0] + 8, a[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    for p in points:
        cv2.circle(view, (int(p[0] * s), int(p[1] * s)), 4, (0, 0, 255), -1)
    cv2.putText(view, f"Mengukur: {active}   (1-5 ganti)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    step = ["klik TENGAH benda (acuan jarak)", "klik ujung 1", "klik ujung 2"][len(points)]
    cv2.putText(view, step, (10, view.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    u, v = mouse
    padded = cv2.copyMakeBorder(img, 30, 30, 30, 30, cv2.BORDER_CONSTANT)
    zoom = cv2.resize(padded[v:v + 61, u:u + 61], (244, 244), interpolation=cv2.INTER_NEAREST)
    cv2.drawMarker(zoom, (122, 122), (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
    x0 = view.shape[1] - 254 if u * s < view.shape[1] / 2 else 10
    view[40:284, x0:x0 + 244] = zoom
    return view


def click_mode(win, take, frame, history, disps, matcher, f, cx, cy, baseline, saved):
    state = {"mouse": (0, 0), "points": [], "active": 0, "d": None}
    results = {}

    def on_mouse(event, x, y, flags, param):
        s = 1280 / frame.shape[1]
        u = int(np.clip(x / s, 0, frame.shape[1] - 1))
        v = int(np.clip(y / s, 0, frame.shape[0] - 1))
        state["mouse"] = (u, v)
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if not disps:
            print("Menghitung disparity, tunggu...")
            disps.extend(depth_map(matcher, *pr, f, baseline)[1] for pr in history)
        if state["d"] is None:
            d = point_disparity(disps, u, v)
            if d is None:
                print("Tidak ada data jarak di sini, klik bagian yang bertekstur")
                return
            state["d"] = d
            print(f"  jarak acuan Z = {f * baseline / d:.1f} cm")
            state["points"].append(((u, v), None))
            return
        if u < 5 or v < 5 or u > frame.shape[1] - 6 or v > frame.shape[0] - 6:
            print("  PERHATIAN: titik di tepi gambar, benda mungkin terpotong")
        state["points"].append(((u, v), to_3d((u, v), state["d"], f, cx, cy, baseline)))
        if len(state["points"]) == 3:
            (a, pa), (b, pb) = state["points"][1:]
            name = NAMES[state["active"]]
            cm = float(np.linalg.norm(pa - pb))
            results[name] = saved[name] = {"titik": (a, b), "cm": cm,
                                           "z1": pa[2], "z2": pb[2]}
            true = ASLI[name]
            err = f"  asli {true}  error {abs(cm - true) / true * 100:.1f}%" if true else ""
            print(f"{name}: {cm:.1f} cm{err}")
            state["points"], state["d"] = [], None

    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = draw(frame, results, [pt for pt, _ in state["points"]],
                    state["mouse"], NAMES[state["active"]])
        cv2.imshow(win, view)
        key = cv2.waitKey(20) & 0xFF
        if ord("1") <= key <= ord("5"):
            state["active"], state["points"], state["d"] = key - ord("1"), [], None
        elif key == ord("r"):
            results.clear()
            saved.clear()
            state["points"], state["d"] = [], None
        elif key == ord("s"):
            cv2.imwrite(f"titik_{take}.png", view)
            print(f"Gambar disimpan: titik_{take}.png")
        elif key in (ord("a"), ord("n"), ord("q")):
            break
    cv2.setMouseCallback(win, lambda *a: None)
    return key


def automatic(take, pair, next_pair, matcher, f, baseline, size, fps):
    roi_orang = select("Kotak ORANG: atas kepala sampai bawah terlihat, lalu Enter", pair[0])
    roi_objek = select("Kotak OBJEK: pas mengelilingi objek, lalu Enter", pair[0])

    z_init, _ = depth_map(matcher, pair[0], pair[1], f, baseline)
    person_tracker = PersonTracker(pair[0], z_init, roi_orang, f)
    object_tracker = ObjectTracker(pair[0], z_init, roi_objek, f, person_tracker.box)
    prev_gray = cv2.cvtColor(pair[0], cv2.COLOR_BGR2GRAY)

    rows, writer, frame_no = [], None, 0
    while pair is not None:
        left, right = pair
        z, disp = depth_map(matcher, left, right, f, baseline)
        curr_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)

        prev_pbox = person_tracker.box
        orang = person_tracker.update(prev_gray, curr_gray, z)
        if orang is not None:
            pdelta = ((orang["box"][0] + orang["box"][2] / 2.0) - (prev_pbox[0] + prev_pbox[2] / 2.0),
                      (orang["box"][1] + orang["box"][3] / 2.0) - (prev_pbox[1] + prev_pbox[3] / 2.0))
        else:
            pdelta = (0.0, 0.0)
        objek = object_tracker.update(prev_gray, curr_gray, left, z, orang, pdelta)
        prev_gray = curr_gray

        view = left.copy()
        for name, res, color in (("orang", orang, (0, 255, 0)), ("objek", objek, (0, 200, 255))):
            if res:
                x, y, w, h = res["box"]
                cv2.rectangle(view, (x, y), (x + w, y + h), color, 3)
                text = f"{name} Z={res['jarak']:.0f} L={res['lebar']:.1f} T={res['tinggi']:.1f} cm"
                tx, ty = x, max(35, y - 10)
                cv2.putText(view, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
                cv2.putText(view, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if orang and objek:
            rows.append([frame_no, orang["jarak"], orang["tinggi"],
                         objek["jarak"], objek["lebar"], objek["tinggi"]])

        disp_color = cv2.applyColorMap(
            np.clip(disp * SCALE * 255 / matcher.getNumDisparities(), 0, 255).astype(np.uint8),
            cv2.COLORMAP_JET)
        if writer is None:
            writer = cv2.VideoWriter(f"hasil_{take}.avi", cv2.VideoWriter_fourcc(*"MJPG"),
                                     fps, size)
            cv2.imwrite("disparity.png", disp_color)
            cv2.imwrite("hasil_frame.png", view)
        writer.write(view)
        cv2.imshow("hasil | disparity", cv2.resize(
            np.hstack((view, disp_color)), (1280, size[1] * 640 // size[0])))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        frame_no += 1
        pair = next_pair()

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if not rows:
        raise SystemExit("Tidak ada frame yang berhasil diukur")

    names = ["jarak_orang", "tinggi_orang", "jarak_objek", "panjang_objek", "tinggi_objek"]
    with open(f"hasil_{take}.csv", "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["frame"] + names)
        out.writerows(rows)

    data = np.array(rows)[:, 1:]
    print(f"\nFrame terukur: {len(rows)}")
    print(f"{'besaran':14s} {'median':>8s} {'std':>6s} {'asli':>7s} {'error':>7s}")
    horiz = data[:, 3]
    rotated = len(rows) >= 15 and (np.percentile(horiz, 90) - np.percentile(horiz, 10)) >= 3.5
    for i, name in enumerate(names):
        if i == 3 and rotated:
            p_val = float(np.percentile(horiz, 85))
            l_val = float(np.percentile(horiz, 15))
            for r_name, val in (("panjang_objek", p_val), ("lebar_objek", l_val)):
                true = ASLI.get(r_name, 0)
                err = f"{abs(val - true) / true * 100:6.1f}%" if true else "      -"
                print(f"{r_name:14s} {val:8.1f} {np.std(horiz):6.1f} {true or '-':>7} {err}")
            continue
        med, std = np.median(data[:, i]), np.std(data[:, i])
        true = ASLI.get(name, 0)
        err = f"{abs(med - true) / true * 100:6.1f}%" if true else "      -"
        print(f"{name:14s} {med:8.1f} {std:6.1f} {true or '-':>7} {err}")
    print(f"Tersimpan: hasil_{take}.avi, hasil_{take}.csv, disparity.png, hasil_frame.png")


def main():
    take = sys.argv[1] if len(sys.argv) > 1 else "1"
    p = np.load("stereo_params.npz")
    f, cx, cy = float(p["P1"][0, 0]), float(p["P1"][0, 2]), float(p["P1"][1, 2])
    baseline = float(abs(p["P2"][0, 3] / p["P2"][0, 0]))
    size = tuple(int(v) for v in p["size"])
    matcher = make_matcher(f, baseline)
    caps = [cv2.VideoCapture(f"video/{n}_{take}.avi") for n in ("left", "right")]
    if not all(c.isOpened() for c in caps):
        raise SystemExit(f"Video take {take} tidak ditemukan di folder video")

    def next_pair():
        results = [c.read() for c in caps]
        if not all(ok for ok, _ in results):
            return None
        frames = [img for _, img in results]
        if (frames[0].shape[1], frames[0].shape[0]) != size:
            raise SystemExit("Resolusi video berbeda dengan kalibrasi")
        return (cv2.remap(frames[0], p["map1x"], p["map1y"], cv2.INTER_LINEAR),
                cv2.remap(frames[1], p["map2x"], p["map2y"], cv2.INTER_LINEAR))

    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30
    win = "measure"
    cv2.namedWindow(win)
    saved = {}
    print("Tekan spasi (ukur titik/otomatis) atau 'a' (langsung ukur & lacak otomatis) saat orang dan objek terlihat jelas")

    while True:
        pair = next_pair()
        if pair is None:
            print("Video habis")
            break
        cv2.imshow(win, cv2.resize(pair[0], (1280, size[1] * 1280 // size[0])))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("a"):
            cv2.destroyAllWindows()
            automatic(take, pair, next_pair, matcher, f, baseline, size, fps)
            break
        if key != ord(" "):
            continue

        frame = pair[0]
        disps = []
        history = [pair]
        while len(history) < N_FRAME:
            following = next_pair()
            if following is None:
                break
            history.append(following)
        key = click_mode(win, take, frame, history, disps, matcher, f, cx, cy, baseline, saved)
        if key == ord("a"):
            cv2.destroyAllWindows()
            queue = list(history)
            queue.pop(0)
            automatic(take, history[0], lambda: queue.pop(0) if queue else next_pair(),
                      matcher, f, baseline, size, fps)
            break
        if key == ord("q"):
            break

    cv2.destroyAllWindows()
    if saved:
        with open(f"titik_{take}.csv", "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["besaran", "hasil_cm", "asli_cm", "error_persen", "z1_cm", "z2_cm"])
            for name, r in saved.items():
                true = ASLI[name]
                err = round(abs(r["cm"] - true) / true * 100, 1) if true else ""
                out.writerow([name, round(r["cm"], 1), true or "", err,
                              round(r["z1"], 1), round(r["z2"], 1)])
        print(f"Tabel disimpan: titik_{take}.csv")


if __name__ == "__main__":
    main()
