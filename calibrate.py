import glob
import os
import cv2
import numpy as np

PATTERN = (9, 6)
SQUARE_CM = 2.5


def find_corners(gray):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, PATTERN, flags=flags)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)


def main():
    lefts = sorted(glob.glob("calib/left/*.png"))
    rights = sorted(glob.glob("calib/right/*.png"))
    if not lefts or len(lefts) != len(rights):
        raise SystemExit("Gambar kiri/kanan tidak ada atau jumlahnya tidak sama")

    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_CM

    obj_pts, pts_l, pts_r, used = [], [], [], []
    size = None
    for fl, fr in zip(lefts, rights):
        gl = cv2.imread(fl, cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(fr, cv2.IMREAD_GRAYSCALE)
        size = gl.shape[::-1]
        cl, cr = find_corners(gl), find_corners(gr)
        if cl is None or cr is None:
            print("Dilewati (sudut tidak terdeteksi):", os.path.basename(fl))
            continue
        obj_pts.append(objp)
        pts_l.append(cl)
        pts_r.append(cr)
        used.append((fl, fr))

    print(f"Pasangan valid: {len(used)} dari {len(lefts)}")
    if len(used) < 10:
        raise SystemExit("Minimal 10 pasangan valid (disarankan 20-40)")

    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_pts, pts_l, size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_pts, pts_r, size, None, None)
    print(f"RMS kiri : {rms_l:.3f} px")
    print(f"RMS kanan: {rms_r:.3f} px")

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_s, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
        obj_pts, pts_l, pts_r, K1, D1, K2, D2, size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    print(f"RMS stereo: {rms_s:.3f} px")
    print(f"Baseline  : {np.linalg.norm(T):.2f} cm  (bandingkan dengan penggaris)")
    if T[0, 0] > 0:
        print("PERINGATAN: kamera kiri dan kanan kemungkinan tertukar")

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)

    errors = []
    for cl, cr in zip(pts_l, pts_r):
        ul = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1)
        ur = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2)
        errors.extend(np.abs(ul[:, 0, 1] - ur[:, 0, 1]))
    print(f"Selisih baris rata-rata: {np.mean(errors):.3f} px")
    print(f"f = {P1[0, 0]:.2f} px")

    np.savez("stereo_params.npz", K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, size=size,
             map1x=map1x, map1y=map1y, map2x=map2x, map2y=map2y)

    fl, fr = used[len(used) // 2]
    rl = cv2.remap(cv2.imread(fl), map1x, map1y, cv2.INTER_LINEAR)
    rr = cv2.remap(cv2.imread(fr), map2x, map2y, cv2.INTER_LINEAR)
    both = np.hstack((rl, rr))
    for y in range(20, both.shape[0], 40):
        cv2.line(both, (0, y), (both.shape[1], y), (0, 255, 0), 1)
    cv2.imwrite("rectification_check.png", both)
    print("Tersimpan: stereo_params.npz dan rectification_check.png")


if __name__ == "__main__":
    main()
