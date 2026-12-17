#!/usr/bin/env python3
"""Stereo camera calibration from side-by-side chessboard images.

本版本输出与 C++ 版 StereoCameraCalib::compute 完全对齐：
  * LOG 格式: `YYYY-MM-DD HH:MM:SS LEVEL [CalibUtils.cpp: <line>, <func>] <msg>`
  * 行号/函数名/Camera Matrix & Distortion Matrix 打印风格与 C++ 一致
  * 单目标定 RMS（左 LOG、右 printf+LOG）、每视图误差、`[StereoCalibrator]` 前缀、
    误差过滤、stereoCalibrate(CALIB_USE_INTRINSIC_GUESS)、stereoRectify(alpha=0, newImageSize)
    逐项对齐
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from stereo_utils import (
    list_top_images,
    load_chessboard_config,
    resolve_chessboard_path,
    save_stereo_params,
    split_stereo,
)


# ============================================================================
# C++ 兼容的日志 / OpenCV Mat 打印
# ============================================================================
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def LOG(level: str, line: int, func: str, msg: str) -> None:
    """模拟 C++ LOG 宏：`YYYY-MM-DD HH:MM:SS LEVEL [CalibUtils.cpp: line, func] msg`"""
    print(f"{_now()} {level} [CalibUtils.cpp: {line}, {func}] {msg}")


def _fmt_val(v: float) -> str:
    # OpenCV C++ `std::cout << cv::Mat` 对 double 大致使用 %.16g 精度
    return f"{float(v):.16g}"


def _print_cv_mat(mat) -> None:
    """模拟 `std::cout << cv::Mat`：行间 `;`，行内 `, `，第一行前 `[`，最后一行后 `]`。"""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[0] == 0:
        print("[]")
        return
    rows = [", ".join(_fmt_val(v) for v in arr[i]) for i in range(arr.shape[0])]
    if len(rows) == 1:
        print("[" + rows[0] + "]")
        return
    print("[" + rows[0])
    for r in rows[1:-1]:
        print(" " + r)
    print(" " + rows[-1] + "]")


# ============================================================================
# 角点 & 误差辅助
# ============================================================================
_CHESSBOARD_FLAGS = (
    cv2.CALIB_CB_ADAPTIVE_THRESH
    | cv2.CALIB_CB_FAST_CHECK
    | cv2.CALIB_CB_NORMALIZE_IMAGE
)
_CORNER_SUBPIX_WIN = (11, 11)
_CORNER_SUBPIX_ZERO = (-1, -1)
_CORNER_SUBPIX_CRITERIA = (
    cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS,
    30,
    0.01,
)


def make_object_points(rows: int, cols: int, square_size: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_size)
    return objp


def find_chessboard_corners_cpp(img_bgr: np.ndarray, pattern_size: Tuple[int, int]):
    found, corners = cv2.findChessboardCorners(
        img_bgr, pattern_size, flags=_CHESSBOARD_FLAGS
    )
    if not found:
        return False, None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    corners = cv2.cornerSubPix(
        gray, corners, _CORNER_SUBPIX_WIN, _CORNER_SUBPIX_ZERO, _CORNER_SUBPIX_CRITERIA
    )
    return True, corners


def compute_reprojection_errors(
    objpoints: List[np.ndarray],
    imgpoints: List[np.ndarray],
    rvecs: List[np.ndarray],
    tvecs: List[np.ndarray],
    K: np.ndarray,
    D: np.ndarray,
) -> List[float]:
    per_view: List[float] = []
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, D)
        # 规避 OpenCV 5.x cv2.norm 的类型严格校验；与 C++ computeReprojectionErrors 数学等价
        a = np.asarray(imgpoints[i], dtype=np.float32).reshape(-1, 2)
        b = np.asarray(proj, dtype=np.float32).reshape(-1, 2)
        err = float(np.linalg.norm((a - b).ravel())) / np.sqrt(a.shape[0])
        per_view.append(err)
    return per_view


def _print_per_view_errors(
    used_names: List[str], errs: List[float], prefix: str = ""
) -> None:
    for i, name in enumerate(used_names):
        print(f"{prefix}Image {name} reproject RMS error = {errs[i]:.6f} px.")


# ============================================================================
# 参数解析 & 角点采集
# ============================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="双目拼接图棋盘格标定（C++ 版本对齐）")
    p.add_argument("--img_dir", required=True, type=Path, help="输入拼接图目录（仅顶层）")
    p.add_argument(
        "--chessboard",
        type=Path,
        default=Path("chessboard/basic.yml"),
        help="棋盘格配置 yml（默认 chessboard/basic.yml）",
    )
    p.add_argument("--output", required=True, type=Path, help="输出参数 yml 路径")
    p.add_argument(
        "--error", type=float, default=0.1,
        help="单目每视图重投影误差阈值（px），>0 时启用剔除；与 C++ compute(error,...) 一致",
    )
    p.add_argument("--show", action="store_true", help="显示角点检测窗口（C++ 的 show 参数）")
    p.add_argument(
        "--write_corners", action="store_true",
        help="保存角点图像到 left/corners 与 right/corners（C++ 的 write 参数）",
    )
    return p.parse_args(argv)


def collect_corners(
    images: List[Path],
    pattern_size: Tuple[int, int],
    objp: np.ndarray,
    show: bool = False,
    write_corners: bool = False,
    out_root: Path | None = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], Tuple[int, int], List[str]]:
    # ---- loadImages：与 C++ 一致的加载日志 ----
    for p in images:
        LOG("INFO", 157, "loadImages", f"Loaded image: {p}")

    LOG("INFO", 225, "compute", "Detecting corners...")

    objpoints: List[np.ndarray] = []
    imgpoints_l: List[np.ndarray] = []
    imgpoints_r: List[np.ndarray] = []
    used: List[str] = []
    mono_size: Tuple[int, int] | None = None

    if show:
        cv2.namedWindow("corners", cv2.WINDOW_NORMAL)

    left_corners_dir = right_corners_dir = None
    if write_corners and out_root is not None:
        left_corners_dir = out_root / "left" / "corners"
        right_corners_dir = out_root / "right" / "corners"
        left_corners_dir.mkdir(parents=True, exist_ok=True)
        right_corners_dir.mkdir(parents=True, exist_ok=True)

    for path in images:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] % 2 != 0:
            LOG("INFO", 244, "compute", f"Bad chessboard corners of image: {path}")
            continue
        try:
            left, right = split_stereo(img)
        except ValueError:
            LOG("INFO", 244, "compute", f"Bad chessboard corners of image: {path}")
            continue

        h, w = left.shape[:2]
        if mono_size is None:
            mono_size = (w, h)
        elif mono_size != (w, h):
            LOG("INFO", 244, "compute", f"Bad chessboard corners of image: {path}")
            continue

        lok, lc = find_chessboard_corners_cpp(left, pattern_size)
        rok, rc = find_chessboard_corners_cpp(right, pattern_size)
        if not lok or not rok:
            LOG("INFO", 244, "compute", f"Bad chessboard corners of image: {path}")
            continue

        lc_n = np.asarray(lc, dtype=np.float32).reshape(-1, 2)
        rc_n = np.asarray(rc, dtype=np.float32).reshape(-1, 2)
        objpoints.append(objp.copy())
        imgpoints_l.append(lc_n)
        imgpoints_r.append(rc_n)
        used.append(str(path))

        if show:
            left_vis, right_vis = left.copy(), right.copy()
            cv2.drawChessboardCorners(left_vis, pattern_size, lc_n.reshape(-1, 1, 2), lok)
            cv2.drawChessboardCorners(right_vis, pattern_size, rc_n.reshape(-1, 1, 2), rok)
            cv2.imshow("corners", np.hstack([left_vis, right_vis]))
            cv2.waitKey(5)

        if write_corners and left_corners_dir and right_corners_dir:
            left_vis, right_vis = left.copy(), right.copy()
            cv2.drawChessboardCorners(left_vis, pattern_size, lc_n.reshape(-1, 1, 2), lok)
            cv2.drawChessboardCorners(right_vis, pattern_size, rc_n.reshape(-1, 1, 2), rok)
            cv2.imwrite(str(left_corners_dir / path.name), left_vis)
            cv2.imwrite(str(right_corners_dir / path.name), right_vis)

    if show:
        cv2.destroyWindow("corners")

    LOG("INFO", 282, "compute", "Detecting corners done.")
    LOG("INFO", 286, "compute", f"Number of good corner images = {len(used)}.")

    if mono_size is None:
        raise RuntimeError("没有可用图像")
    return objpoints, imgpoints_l, imgpoints_r, mono_size, used


# ============================================================================
# 主标定流程：与 C++ compute() 行号、顺序、日志前缀逐项对齐
# ============================================================================
def calibrate_stereo(
    objpoints: List[np.ndarray],
    imgpoints_l: List[np.ndarray],
    imgpoints_r: List[np.ndarray],
    image_size: Tuple[int, int],
    used_names: List[str],
    error_threshold: float = 0.0,
    write_corners: bool = False,
    out_root: Path | None = None,
) -> dict:
    if len(objpoints) < 3:
        LOG("ERROR", 291, "compute",
            "Number of good corner images < 3, can't compute camera intrinsic matrix.")
        raise RuntimeError("Number of good corner images < 3")

    # ---- 1) 单目标定（默认 TermCriteria，与 C++ 一致）----
    LOG("INFO", 296, "compute", "Calibrating camera...")
    rms_l, leftK, leftD, rvecs_l, tvecs_l = cv2.calibrateCamera(
        objpoints, imgpoints_l, image_size, None, None
    )
    rms_r, rightK, rightD, rvecs_r, tvecs_r = cv2.calibrateCamera(
        objpoints, imgpoints_r, image_size, None, None
    )
    LOG("INFO", 310, "compute", "Calibrating camera done.")

    # 左：先 LOG(316) 打印整体 RMS，再逐视图打印（printf）
    print("Left Camera param as follow: ")
    print("Camera Matrix: ")
    _print_cv_mat(leftK)
    print("Distortion Matrix: ")
    _print_cv_mat(leftD)
    LOG("INFO", 316, "compute",
        f"Overall images reproject RMS error = {rms_l:.6f} px.")
    errs_l = compute_reprojection_errors(objpoints, imgpoints_l, rvecs_l, tvecs_l, leftK, leftD)
    _print_per_view_errors(used_names, errs_l)

    # 右：先 printf 整体 RMS，再逐视图打印，最后 LOG(334) 重复一次
    print("Right Camera param as follow: ")
    print("Camera Matrix: ")
    _print_cv_mat(rightK)
    print("Distortion Matrix: ")
    _print_cv_mat(rightD)
    print(f"Overall images reproject RMS error = {rms_r:.6f} px.")
    errs_r = compute_reprojection_errors(objpoints, imgpoints_r, rvecs_r, tvecs_r, rightK, rightD)
    _print_per_view_errors(used_names, errs_r)
    LOG("INFO", 334, "compute",
        f"Overall images reproject RMS error = {rms_r:.6f} px.")

    # ---- 2) 角点保存路径日志（C++ 在 write=1 时打印）----
    if write_corners and out_root is not None:
        LOG("INFO", 339, "compute",
            f'Detected corners image save in folder: "{out_root / "left" / "corners"}".')
        LOG("INFO", 341, "compute",
            f'Detected corners image save in folder: "{out_root / "right" / "corners"}".')

    # ---- 3) 误差过滤 ----
    if error_threshold > 0:
        LOG("INFO", 347, "compute", "Checking reproject RMS error...")
        before = len(objpoints)
        keep = [
            i for i in range(len(objpoints))
            if errs_l[i] <= error_threshold and errs_r[i] <= error_threshold
        ]
        if len(keep) != before:
            for i in range(len(objpoints)):
                if i in keep:
                    continue
                LOG("INFO", 366, "compute",
                    f"Removing image {used_names[i]} which reproject RMS error > "
                    f"{error_threshold:.6f} px...")
            if len(keep) >= 3:
                LOG("INFO", 378, "compute", "ReCalibrating...")
                objpoints = [objpoints[i] for i in keep]
                imgpoints_l = [imgpoints_l[i] for i in keep]
                imgpoints_r = [imgpoints_r[i] for i in keep]
                used_names = [used_names[i] for i in keep]

                rms_l, leftK, leftD, rvecs_l, tvecs_l = cv2.calibrateCamera(
                    objpoints, imgpoints_l, image_size, None, None
                )
                rms_r, rightK, rightD, rvecs_r, tvecs_r = cv2.calibrateCamera(
                    objpoints, imgpoints_r, image_size, None, None
                )
                LOG("INFO", 386, "compute", "Calibrating camera done.")

                # 左：LOG(392) 后逐视图（带 [StereoCalibrator] 前缀）
                print("Left Camera param as follow: ")
                print("Camera Matrix: ")
                _print_cv_mat(leftK)
                print("Distortion Matrix: ")
                _print_cv_mat(leftD)
                LOG("INFO", 392, "compute",
                    f"Overall images reproject RMS error = {rms_l:.6f} px.")
                errs_l = compute_reprojection_errors(
                    objpoints, imgpoints_l, rvecs_l, tvecs_l, leftK, leftD
                )
                _print_per_view_errors(used_names, errs_l, prefix="[StereoCalibrator] ")

                # 右：printf 整体、逐视图、LOG(410) 重复
                print("Right Camera param as follow: ")
                print("Camera Matrix: ")
                _print_cv_mat(rightK)
                print("Distortion Matrix: ")
                _print_cv_mat(rightD)
                print(f"Overall images reproject RMS error = {rms_r:.6f} px.")
                errs_r = compute_reprojection_errors(
                    objpoints, imgpoints_r, rvecs_r, tvecs_r, rightK, rightD
                )
                _print_per_view_errors(used_names, errs_r)
                LOG("INFO", 410, "compute",
                    f"Overall images reproject RMS error = {rms_r:.6f} px.")

    # ---- 4) 立体标定：CALIB_USE_INTRINSIC_GUESS + perViewErrors ----
    LOG("INFO", 415, "compute", "Calibrating stereo camera...")
    R_init = np.eye(3, dtype=np.float64)
    T_init = np.zeros((3, 1), dtype=np.float64)
    (
        rms_s,
        leftK, leftD,
        rightK, rightD,
        R, t, E, F,
        _rvecs_s, _tvecs_s,
        perViewErrors,
    ) = cv2.stereoCalibrateExtended(
        objpoints, imgpoints_l, imgpoints_r,
        leftK, leftD, rightK, rightD, image_size,
        R_init, T_init,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
    )
    LOG("INFO", 419, "compute", "Stereo Calibrate done.")
    LOG("INFO", 422, "compute",
        f"Overall stereo images reproject RMS error = {rms_s:.6f} px.")

    pve = np.asarray(perViewErrors, dtype=np.float64).flatten()
    n = len(used_names)
    if pve.size == 2 * n:
        for i, name in enumerate(used_names):
            print(
                f"Stereo image {name} reproject RMS error = "
                f"{pve[2 * i]:.6f} px, {pve[2 * i + 1]:.6f} px."
            )
    elif pve.size == n:
        for i, name in enumerate(used_names):
            print(f"Stereo image {name} reproject RMS error = {pve[i]:.6f} px.")
    else:
        print(pve)

    print("Matrix R(rotation matrix): ")
    _print_cv_mat(R)
    print("Matrix t(translation vector): ")
    _print_cv_mat(t)
    print("Matrix E(essential matrix): ")
    _print_cv_mat(E)
    print("Matrix F(fundamental matrix): ")
    _print_cv_mat(F)

    # ---- 5) Rectify：alpha=0，newImageSize=imageSize（与 C++ 一致）----
    print("Calculating rectify param...")
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        leftK, leftD, rightK, rightD, image_size,
        R, t,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
        newImageSize=image_size,
    )
    print("Stereo rectify done.")
    print("Matrix R1(rotation matrix(camera 1)):")
    _print_cv_mat(R1)
    print("Matrix R2(rotation matrix(camera 2)):")
    _print_cv_mat(R2)
    print("Matrix P1(projection matrix(camera 1)):")
    _print_cv_mat(P1)
    print("Matrix P2(projection matrix(camera 2)):")
    _print_cv_mat(P2)
    print("Matrix Q(disparity-to-depth mapping matrix):")
    _print_cv_mat(Q)

    # ---- 6) 汇总 ----
    fx = float(P1[0, 0])
    fy = float(P1[1, 1])
    cx = float(P1[0, 2])
    cy = float(P1[1, 2])
    if abs(fx) > 1e-12:
        baseline = abs(float(P2[0, 3]) / fx)
    else:
        baseline = float(np.linalg.norm(t))

    leftD = np.asarray(leftD, dtype=np.float64).reshape(1, -1)
    rightD = np.asarray(rightD, dtype=np.float64).reshape(1, -1)
    t = np.asarray(t, dtype=np.float64).reshape(3, 1)

    return {
        "leftK": np.asarray(leftK, dtype=np.float64),
        "leftD": leftD,
        "rightK": np.asarray(rightK, dtype=np.float64),
        "rightD": rightD,
        "R": np.asarray(R, dtype=np.float64),
        "t": t,
        "E": np.asarray(E, dtype=np.float64),
        "F": np.asarray(F, dtype=np.float64),
        "R1": np.asarray(R1, dtype=np.float64),
        "R2": np.asarray(R2, dtype=np.float64),
        "P1": np.asarray(P1, dtype=np.float64),
        "P2": np.asarray(P2, dtype=np.float64),
        "Q": np.asarray(Q, dtype=np.float64),
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "baseline": baseline,
        "imgsz": image_size,
        "used": used_names,
    }


# ============================================================================
# 入口
# ============================================================================
def main(argv=None) -> int:
    args = parse_args(argv)
    img_dir = args.img_dir.resolve()
    out_path = args.output.resolve()
    chessboard_path = resolve_chessboard_path(args.chessboard, Path(__file__))

    try:
        rows, cols, square_size = load_chessboard_config(chessboard_path)
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    if rows * cols < 4:
        print("[错误] Compute Homography matrix need >= 4 points", file=sys.stderr)
        return 1

    pattern_size = (cols, rows)
    objp = make_object_points(rows, cols, square_size)

    try:
        images = list_top_images(img_dir)
    except FileNotFoundError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    if len(images) < 3:
        print("[错误] Compute camera intrinsic matrix need >= 3 images", file=sys.stderr)
        return 1

    try:
        objpoints, imgpoints_l, imgpoints_r, image_size, used = collect_corners(
            images, pattern_size, objp,
            show=args.show,
            write_corners=args.write_corners,
            out_root=img_dir,
        )
    except RuntimeError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    try:
        params = calibrate_stereo(
            objpoints, imgpoints_l, imgpoints_r, image_size, used,
            error_threshold=args.error,
            write_corners=args.write_corners,
            out_root=img_dir,
        )
    except RuntimeError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    try:
        save_stereo_params(out_path, params)
    except RuntimeError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    # 对齐 C++ 外围调用者的两行输出
    print(f'Stereo YML saved in floder: "{out_path}".')
    print(f'Stereo camera parameters loaded from  "{out_path}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())