"""Pembanding SATU kamera (kiri) dari video yang sama. Tidak ada isian manual.

Satu kamera hanya bisa memberi ukuran dalam PIKSEL.
Jarak (cm) dan ukuran sebenarnya (cm) tidak bisa dihitung, ditandai X.

Cara pakai:  python mono.py        (take 1)
             python mono.py 2      (take 2)
Saat video jalan : spasi = berhenti di frame ini | a = lacak otomatis (piksel) | q = keluar
Saat berhenti    : 1-5 = pilih besaran, lalu klik 2 titik
                   a = lacak otomatis (piksel) mulai frame ini
                   s = simpan gambar | n = lanjut video | q = keluar
"""
import csv
import sys
import cv2
import numpy as np

NAMES = ["tinggi_orang", "panjang_objek", "lebar_objek", "tinggi_objek", "tinggi_terlihat"]


def clamp_box(box, shape):
    h_img, w_img = shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    w = max(8, min(w, w_img))
    h = max(8, min(h, h_img))
    x = max(0, min(x, w_img - w))
    y = max(0, min(y, h_img - h))
    return (x, y, w, h)


def select_roi(title, img):
    s = min(1.0, 1280 / img.shape[1], 720 / img.shape[0])
    roi = cv2.selectROI(title, cv2.resize(img, None, fx=s, fy=s), showCrosshair=False)
    cv2.destroyWindow(title)
    if roi[2] == 0 or roi[3] == 0:
        raise SystemExit("Kotak tidak dipilih")
    return tuple(int(v / s) for v in roi)


class MonoVisualTracker:
    def __init__(self, frame, roi, scales=(0.95, 1.0, 1.05)):
        self.box = clamp_box(roi, frame.shape)
        self.scales = scales
        x, y, w, h = self.box
        self.w_init, self.h_init = float(w), float(h)
        self.tpl_init = frame[y:y + h, x:x + w].copy()
        self.tpl_curr = self.tpl_init.copy()

        pad_x, pad_y = max(20, w // 2), max(20, h // 2)
        rx, ry, rw, rh = clamp_box((x - pad_x, y - pad_y, w + 2 * pad_x, h + 2 * pad_y), frame.shape)
        hsv_ring = cv2.cvtColor(frame[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2HSV)

        fg_mask = np.zeros((rh, rw), dtype=np.uint8)
        fg_mask[y - ry + max(2, h // 10):y - ry + h - max(2, h // 10),
                x - rx + max(2, w // 10):x - rx + w - max(2, w // 10)] = 255
        bg_mask = np.ones((rh, rw), dtype=np.uint8) * 255
        bg_mask[max(0, y - ry - 4):min(rh, y - ry + h + 4),
                max(0, x - rx - 4):min(rw, x - rx + w + 4)] = 0

        hist_fg = cv2.calcHist([hsv_ring], [0, 1, 2], fg_mask, [16, 12, 8], [0, 180, 0, 256, 0, 256])
        hist_bg = cv2.calcHist([hsv_ring], [0, 1, 2], bg_mask, [16, 12, 8], [0, 180, 0, 256, 0, 256])
        hist_fg = hist_fg / max(1.0, hist_fg.sum())
        hist_bg = hist_bg / max(1.0, hist_bg.sum())
        self.fg_lut = (hist_fg + 1e-5) / (hist_fg + hist_bg + 2e-5)

    def _klt_shift_scale(self, prev_gray, curr_gray):
        x, y, w, h = self.box
        pts = cv2.goodFeaturesToTrack(prev_gray[y:y + h, x:x + w],
                                      maxCorners=50, qualityLevel=0.04, minDistance=4)
        if pts is None or len(pts) < 4:
            return None
        pts[:, 0, 0] += x
        pts[:, 0, 1] += y
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None, winSize=(21, 21), maxLevel=3)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, winSize=(21, 21), maxLevel=3)
        good = ((st1.ravel() == 1) & (st2.ravel() == 1)
                & (np.linalg.norm(pts - p0r, axis=2).ravel() < 2.0))
        if np.count_nonzero(good) < 4:
            return None
        p_old = pts[good].reshape(-1, 2)
        p_new = p1[good].reshape(-1, 2)
        delta = p_new - p_old
        scale = 1.0
        if len(p_old) >= 8:
            d_old = np.linalg.norm(p_old - np.median(p_old, axis=0), axis=1)
            d_new = np.linalg.norm(p_new - np.median(p_new, axis=0), axis=1)
            valid = d_old > 4.0
            if np.count_nonzero(valid) >= 5:
                scale = float(np.clip(np.median(d_new[valid] / d_old[valid]), 0.92, 1.08))
        return float(np.median(delta[:, 0])), float(np.median(delta[:, 1])), scale

    def update(self, prev_gray, curr_gray, frame):
        bx, by, bw, bh = self.box
        klt = self._klt_shift_scale(prev_gray, curr_gray)
        dx, dy, sc = klt if klt is not None else (0.0, 0.0, 1.0)
        pred_cx = bx + bw / 2.0 + dx
        pred_cy = by + bh / 2.0 + dy

        sw = max(int(bw * 1.8), bw + 120)
        sh = max(int(bh * 1.6), bh + 120)
        sx, sy, sw, sh = clamp_box((pred_cx - sw / 2.0, pred_cy - sh / 2.0, sw, sh), frame.shape)
        patch = frame[sy:sy + sh, sx:sx + sw]

        min_w, max_w = max(16, int(0.45 * self.w_init)), int(2.4 * self.w_init)
        min_h, max_h = max(16, int(0.45 * self.h_init)), int(2.4 * self.h_init)
        best_val, best_loc = -1.0, (pred_cx, pred_cy)
        best_w = int(np.clip(round(bw * sc), min_w, max_w))
        best_h = int(np.clip(round(bh * sc), min_h, max_h))

        for s in self.scales:
            tw = int(np.clip(round(bw * s), min_w, max_w))
            th = int(np.clip(round(bh * s), min_h, max_h))
            if tw >= sw - 2 or th >= sh - 2:
                continue
            tpl = cv2.resize(self.tpl_curr, (tw, th))
            res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
            _, val, _, loc = cv2.minMaxLoc(res)
            if val > best_val:
                best_val = val
                best_w, best_h = tw, th
                best_loc = (sx + loc[0] + tw / 2.0, sy + loc[1] + th / 2.0)

        if best_val < 0.35:
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            hb = np.clip((hsv[:, :, 0].astype(np.int32) * 16) // 180, 0, 15)
            sb = np.clip((hsv[:, :, 1].astype(np.int32) * 12) // 256, 0, 11)
            vb = np.clip((hsv[:, :, 2].astype(np.int32) * 8) // 256, 0, 7)
            prob = cv2.GaussianBlur(self.fg_lut[hb, sb, vb].astype(np.float32), (9, 9), 0)
            _, pval, _, ploc = cv2.minMaxLoc(prob)
            if pval > 0.55:
                best_loc = (sx + ploc[0], sy + ploc[1])
                best_w = int(np.clip(round(bw * sc), min_w, max_w))
                best_h = int(np.clip(round(bh * sc), min_h, max_h))

        nx, ny, nw, nh = clamp_box((best_loc[0] - best_w / 2.0, best_loc[1] - best_h / 2.0,
                                    best_w, best_h), frame.shape)
        self.box = (nx, ny, nw, nh)
        if best_val > 0.50:
            self.tpl_curr = frame[ny:ny + nh, nx:nx + nw].copy()
        return self.box


def automatic_mono(take, cap, frame, K, D):
    roi_orang = select_roi("Mono - Kotak ORANG, lalu Enter", frame)
    roi_objek = select_roi("Mono - Kotak OBJEK, lalu Enter", frame)

    t_orang = MonoVisualTracker(frame, roi_orang)
    t_objek = MonoVisualTracker(frame, roi_objek)
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(f"mono_auto_{take}.avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    rows, frame_no = [], 0

    curr = frame
    while curr is not None:
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        bo = t_orang.update(prev_gray, curr_gray, curr)
        bb = t_objek.update(prev_gray, curr_gray, curr)
        prev_gray = curr_gray

        view = curr.copy()
        for name, box, color in (("orang", bo, (0, 255, 0)), ("objek", bb, (0, 200, 255))):
            x, y, bw, bh = box
            cv2.rectangle(view, (x, y), (x + bw, y + bh), color, 3)
            txt = f"{name} Z:X L={bw}px T={bh}px | cm:X"
            cv2.putText(view, txt, (x, max(35, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4)
            cv2.putText(view, txt, (x, max(35, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

        cv2.putText(view, "SATU KAMERA - jarak: X | ukuran cm: X", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        rows.append([frame_no, bo[2], bo[3], bb[2], bb[3], "X", "X"])
        writer.write(view)
        cv2.imshow("mono | tracking piksel", cv2.resize(view, (1280, h * 1280 // w)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        ok, raw = cap.read()
        curr = cv2.undistort(raw, K, D) if ok else None
        frame_no += 1

    writer.release()
    cv2.destroyAllWindows()
    with open(f"mono_auto_{take}.csv", "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["frame", "lebar_orang_px", "tinggi_orang_px",
                      "lebar_objek_px", "tinggi_objek_px", "jarak_cm", "ukuran_cm"])
        out.writerows(rows)
    print(f"Tersimpan: mono_auto_{take}.avi dan mono_auto_{take}.csv ({len(rows)} frame)")


def main():
    take = sys.argv[1] if len(sys.argv) > 1 else "1"
    p = np.load("stereo_params.npz")
    K, D = p["K1"], p["D1"]

    cap = cv2.VideoCapture(f"video/left_{take}.avi")
    if not cap.isOpened():
        raise SystemExit(f"Video take {take} tidak ditemukan")

    win = "mono"
    cv2.namedWindow(win)
    points, results = [], {}
    state = {"paused": False, "active": 0, "scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or not state["paused"]:
            return
        points.append((int(x / state["scale"]), int(y / state["scale"])))
        if len(points) == 2:
            px = float(np.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]))
            name = NAMES[state["active"]]
            results[name] = (points[0], points[1], px)
            print(f"{name}: {px:.0f} piksel | jarak: X | ukuran cm: X")
            points.clear()

    cv2.setMouseCallback(win, on_mouse)
    frame = None
    while True:
        if not state["paused"]:
            ok, raw = cap.read()
            if not ok:
                if frame is None:
                    raise SystemExit("Video kosong")
                state["paused"] = True
            else:
                frame = cv2.undistort(raw, K, D)
                state["scale"] = min(1.0, 1280 / frame.shape[1])
        s = state["scale"]
        view = cv2.resize(frame, None, fx=s, fy=s)
        for name, (a, b, px) in results.items():
            pa, pb = [(int(v[0] * s), int(v[1] * s)) for v in (a, b)]
            cv2.line(view, pa, pb, (0, 255, 0), 2)
            cv2.putText(view, f"{name}: {px:.0f} px | cm: X", (pa[0] + 8, pa[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for pt in points:
            cv2.circle(view, (int(pt[0] * s), int(pt[1] * s)), 4, (0, 0, 255), -1)
        cv2.putText(view, f"SATU KAMERA - jarak: X (tidak bisa)   [{NAMES[state['active']]}]",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, view)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            state["paused"] = True
        elif key == ord("a") and frame is not None:
            cv2.destroyAllWindows()
            automatic_mono(take, cap, frame, K, D)
            break
        elif key == ord("n"):
            state["paused"] = False
            points.clear()
            results.clear()
        elif ord("1") <= key <= ord("5"):
            state["active"] = key - ord("1")
            points.clear()
        elif key == ord("s"):
            cv2.imwrite(f"mono_{take}.png", view)
            with open(f"mono_{take}.csv", "w", newline="") as fh:
                out = csv.writer(fh)
                out.writerow(["besaran", "piksel", "jarak_cm", "ukuran_cm"])
                for name in NAMES:
                    px = round(results[name][2]) if name in results else "-"
                    out.writerow([name, px, "X", "X"])
            print(f"Tersimpan: mono_{take}.png dan mono_{take}.csv")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
