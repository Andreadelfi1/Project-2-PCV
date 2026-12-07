"""Ambil gambar chessboard dan rekam video. Kalibrasi ada di calibrate.py.
Urutan tombol:  Gambar chessboard tersimpan OTOMATIS saat papan terdeteksi dan diam
a = nyala/mati simpan otomatis | s = simpan manual | r = mulai/berhenti rekam | q = keluar
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from calibrate import PATTERN, find_corners

SIDE_BY_SIDE = False
CAM_ID = 0
CAM_LEFT, CAM_RIGHT = 2, 1
WIDTH, HEIGHT = 1920, 1080
FPS = 30
TARGET = 30
STILL_SEC = 0.7
STILL_PX = 12
NEW_PX = 60


def open_cam(index):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {index} tidak bisa dibuka")
    return cap


def read_pair(caps):
    if SIDE_BY_SIDE:
        ok, frame = caps[0].read()
        if not ok:
            return None
        half = frame.shape[1] // 2
        return frame[:, :half].copy(), frame[:, half:].copy()
    if not all([c.grab() for c in caps]):
        return None
    results = [c.retrieve() for c in caps]
    if not all(ok for ok, _ in results):
        return None
    return results[0][1], results[1][1]


def detect(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)
    ok, corners = cv2.findChessboardCorners(gray, PATTERN, flags=flags)
    return corners if ok else None


def moved(a, b):
    a, b = a.reshape(-1, 2), b.reshape(-1, 2)
    return min(np.linalg.norm(a - b, axis=1).mean(), np.linalg.norm(a - b[::-1], axis=1).mean())


def main():
    ids = [CAM_ID] if SIDE_BY_SIDE else [CAM_LEFT, CAM_RIGHT]
    caps = [open_cam(i) for i in ids]
    os.makedirs("calib/left", exist_ok=True)
    os.makedirs("calib/right", exist_ok=True)
    os.makedirs("video", exist_ok=True)

    count = 0
    while os.path.exists(f"calib/left/{count:03d}.png"):
        count += 1
    writers = None
    take = 0
    pool = ThreadPoolExecutor(max_workers=2)
    jobs, found = [None, None], [None, None]
    auto = True
    ref, since = None, 0.0
    poses = []
    saved_at = 0.0

    while True:
        pair = read_pair(caps)
        if pair is None:
            print("Gagal membaca frame")
            break
        left, right = pair
        if writers:
            writers[0].write(left)
            writers[1].write(right)

        shown = [left, right]
        if not writers:
            for i, img in enumerate((left, right)):
                if jobs[i] is None or jobs[i].done():
                    if jobs[i] is not None:
                        found[i] = jobs[i].result()
                    jobs[i] = pool.submit(detect, img.copy())
                if found[i] is not None:
                    shown[i] = img.copy()
                    cv2.drawChessboardCorners(shown[i], PATTERN, found[i], True)
        view = np.hstack(shown)
        scale = 1280 / view.shape[1]
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        status = f"{left.shape[1]}x{left.shape[0]}  tersimpan: {count}" + ("  REC" if writers else "")
        cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if not writers:
            for x, ok in zip((10, view.shape[1] // 2 + 10), (c is not None for c in found)):
                cv2.putText(view, "TERDETEKSI" if ok else "tidak terdeteksi", (x, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if ok else (0, 0, 255), 2)
        if not writers:
            if time.time() - saved_at < 0.7:
                note = "TERSIMPAN - pindahkan papan"
            elif len(poses) >= TARGET:
                note = f"Sudah {len(poses)} gambar baru. Tekan q lalu jalankan calibrate.py"
            elif not auto:
                note = "Otomatis MATI (tekan a)"
            elif any(c is None for c in found):
                note = "Menunggu: papan harus terdeteksi di KEDUA kamera"
            elif not all(moved(found[0], q) > NEW_PX for q in poses):
                note = "Posisi ini sudah diambil, pindahkan papan"
            else:
                note = f"Tahan diam... ({len(poses)}/{TARGET})"
            cv2.putText(view, note, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("kiri | kanan", view)

        key = cv2.waitKey(1) & 0xFF
        ready = False
        if auto and not writers and len(poses) < TARGET and all(c is not None for c in found):
            now = time.time()
            if ref is None or any(moved(c, r) > STILL_PX for c, r in zip(found, ref)):
                ref, since = list(found), now
            ready = (now - since >= STILL_SEC
                     and all(moved(found[0], q) > NEW_PX for q in poses))
        else:
            ref = None

        if key == ord("a"):
            auto = not auto
            print("Simpan otomatis:", "NYALA" if auto else "MATI")
        elif (key == ord("s") or ready) and not writers:
            if any(find_corners(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) is None for i in (left, right)):
                print("TIDAK disimpan: chessboard belum terdeteksi di kedua kamera")
                ref = None
            else:
                cv2.imwrite(f"calib/left/{count:03d}.png", left)
                cv2.imwrite(f"calib/right/{count:03d}.png", right)
                print("Disimpan pasangan", count)
                count += 1
                if found[0] is not None:
                    poses.append(found[0])
                saved_at = time.time()
        elif key == ord("r"):
            if writers:
                for w in writers:
                    w.release()
                writers = None
                print("Rekaman selesai")
            elif not os.path.exists("stereo_params.npz"):
                print("Jalankan calibrate.py dulu sebelum merekam")
            else:
                take += 1
                while os.path.exists(f"video/left_{take}.avi"):
                    take += 1
                size = (left.shape[1], left.shape[0])
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                writers = [cv2.VideoWriter(f"video/{n}_{take}.avi", fourcc, FPS, size)
                           for n in ("left", "right")]
                print("Merekam take", take)
        elif key == ord("q"):
            break

    for w in writers or []:
        w.release()
    for c in caps:
        c.release()
    cv2.destroyAllWindows()
    pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
