"""
Saat video jalan : space = untuk memilih frame | q = keluar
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
TOL_OBJEK = 8    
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
    """Disparity -> jarak dengan Z = f x B / d. Piksel tanpa data bernilai 0."""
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


def measure_roi(z, roi, tol, f):
    """Pisahkan benda di dalam kotak berdasarkan kedalaman, lalu ukur."""
    x, y, w, h = roi
    part = z[y:y + h, x:x + w]
    center = part[h // 4:3 * h // 4 + 1, w // 4:3 * w // 4 + 1]
    center = center[center > 0]
    if center.size < 50:
        return None
    z0 = np.median(center)
    mask = ((part > 0) & (np.abs(part - z0) < tol)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    best = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    bx, by, bw, bh = stats[best, :4]
    dist = float(np.median(part[(labels == best) & (part > 0)]))
    # ukuran sebenarnya = ukuran piksel x Z / f
    return {"jarak": dist, "lebar": float(bw * dist / f), "tinggi": float(bh * dist / f),
            "box": (int(x + bx), int(y + by), int(bw), int(bh))}


def follow(roi, box, shape):
    """Geser kotak objek mengikuti posisi terakhir (ukuran kotak tetap)."""
    x, y, w, h = roi
    bx, by, bw, bh = box
    nx = int(np.clip(bx + bw // 2 - w // 2, 0, shape[1] - w))
    ny = int(np.clip(by + bh // 2 - h // 2, 0, shape[0] - h))
    return nx, ny, w, h


def select(title, img):
    s = min(1.0, 1280 / img.shape[1], 720 / img.shape[0])
    roi = cv2.selectROI(title, cv2.resize(img, None, fx=s, fy=s), showCrosshair=False)
    cv2.destroyWindow(title)
    if roi[2] == 0 or roi[3] == 0:
        raise SystemExit("Kotak tidak dipilih")
    return tuple(int(v / s) for v in roi)


def point_disparity(disps, u, v):
    """Disparity di sekitar titik, diutamakan permukaan paling depan (bukan latar)."""
    values = np.concatenate([
        d[max(0, v - WIN):v + WIN + 1, max(0, u - WIN):u + WIN + 1].ravel() for d in disps])
    values = values[values > 1]
    if values.size < 20:
        return None
    front = np.percentile(values, 85)
    return float(np.median(values[np.abs(values - front) < 0.05 * front]))


def to_3d(point, d, f, cx, cy, baseline):
    """Titik piksel + disparity -> koordinat kamera (cm)."""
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
    """Frame berhenti: klik acuan jarak lalu 2 ujung. Mengembalikan tombol keluar."""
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
            # klik 1: titik acuan jarak, di tengah permukaan benda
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
    """Ukur otomatis di setiap frame, mulai dari frame yang dipilih."""
    roi_orang = select("Kotak ORANG: atas kepala sampai telapak kaki, lalu Enter", pair[0])
    roi_objek = select("Kotak OBJEK: pas mengelilingi objek, lalu Enter", pair[0])

    rows, writer, frame_no = [], None, 0
    while pair is not None:
        left, right = pair
        z, disp = depth_map(matcher, left, right, f, baseline)
        orang = measure_roi(z, roi_orang, TOL_ORANG, f)
        objek = measure_roi(z, roi_objek, TOL_OBJEK, f)
        view = left.copy()
        for name, res, color in (("orang", orang, (0, 255, 0)), ("objek", objek, (0, 200, 255))):
            if res:
                x, y, w, h = res["box"]
                cv2.rectangle(view, (x, y), (x + w, y + h), color, 3)
                text = f"{name} Z={res['jarak']:.0f} L={res['lebar']:.1f} T={res['tinggi']:.1f} cm"
                cv2.putText(view, text, (x, max(30, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        if orang and objek:
            rows.append([frame_no, orang["jarak"], orang["tinggi"],
                         objek["jarak"], objek["lebar"], objek["tinggi"]])
            roi_objek = follow(roi_objek, objek["box"], z.shape)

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

    writer.release()
    cv2.destroyAllWindows()
    if not rows:
        raise SystemExit("Tidak ada frame yang berhasil diukur")

    names = ["jarak_orang", "tinggi_orang", "jarak_objek", "lebar_objek", "tinggi_objek"]
    with open(f"hasil_{take}.csv", "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["frame"] + names)
        out.writerows(rows)

    data = np.array(rows)[:, 1:]
    print(f"\nFrame terukur: {len(rows)}")
    print(f"{'besaran':14s} {'median':>8s} {'std':>6s} {'asli':>7s} {'error':>7s}")
    for i, name in enumerate(names):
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
    print("Tekan spasi pada frame saat badan dan objek terlihat jelas")

    while True:
        pair = next_pair()
        if pair is None:
            print("Video habis")
            break
        cv2.imshow(win, cv2.resize(pair[0], (1280, size[1] * 1280 // size[0])))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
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
