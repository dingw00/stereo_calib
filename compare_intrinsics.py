#!/usr/bin/env python3
"""Compare two stereo calibrations, with left-camera errors drawn on raw images."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import textwrap
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from stereo_utils import (
    detect_chessboard_corners,
    list_top_images,
    load_chessboard_config,
    load_stereo_params,
    resolve_chessboard_path,
    split_stereo,
    unique_output_dir,
)

ERROR_NAMES = (
    "dx", "dy", "dz", "duL", "dvL", "duR", "dvR", "epiC", "epiW",
    "pnpC_dx", "pnpC_dy", "pnpC_dz", "pnpW_dx", "pnpW_dy", "pnpW_dz",
)
PNP_REPROJECTION_NAMES = ("pnp_reprojC_du", "pnp_reprojC_dv",
                          "pnp_reprojW_du", "pnp_reprojW_dv")
DEFAULT_SIMULATION_DEPTHS = (300., 400., 500., 600., 700.)


@dataclass(frozen=True)
class ImageSources:
    correct_param: Path
    wrong_param: Path
    chessboard: Path
    image_dir: Path | None = None


def source_lines(
    sources: ImageSources, *, simulated: bool = False, image_name: str | None = None,
) -> tuple[str, ...]:
    if simulated:
        photo = (f"未用于模拟；关联的照片目录：{sources.image_dir}"
                 if sources.image_dir is not None else "未使用（独立模拟）")
    elif image_name is not None and sources.image_dir is not None:
        photo = str(sources.image_dir / image_name)
    else:
        photo = str(sources.image_dir) if sources.image_dir is not None else "未提供"
    entries = (
        f"正确参数文件：{sources.correct_param}",
        f"错误参数文件：{sources.wrong_param}",
        f"棋盘格照片来源：{photo}",
        f"棋盘格配置：{sources.chessboard}",
    )
    return tuple(line for entry in entries for line in textwrap.wrap(
        entry, width=100, break_on_hyphens=False, replace_whitespace=False,
        subsequent_indent="    ",
    ))


def display_error_name(name: str) -> str:
    if name in ("epiC", "epiW"):
        return "dy'_" + name
    if name.startswith(("pnpC_", "pnpW_")):
        group, axis = name.split("_")
        return f"{axis}_{group}"
    return name


def mean_std_text(values: np.ndarray) -> str:
    return f"均值 {np.mean(values):+.4g}，标准差 {np.std(values):.4g}"


@lru_cache(maxsize=1)
def chinese_font_path() -> str:
    from matplotlib.font_manager import FontProperties, findfont

    try:
        return findfont(FontProperties(
            family=["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"]
        ), fallback_to_default=False)
    except ValueError as error:
        raise ValueError("绘图需要安装 Noto Sans CJK 或 WenQuanYi Zen Hei 中文字体") from error


def configure_plot_font() -> None:
    import matplotlib
    from matplotlib.font_manager import FontProperties

    matplotlib.rcParams["font.family"] = FontProperties(fname=chinese_font_path()).get_name()
    matplotlib.rcParams["axes.unicode_minus"] = False


def error_colormap(low: float, high: float):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    if low < 0 < high:
        cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#d9d9d9")
        norm = TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)
    else:
        cmap = plt.get_cmap("Blues_r" if high <= 0 else "Reds").with_extremes(bad="#d9d9d9")
        norm = Normalize(vmin=low, vmax=high)
    return cmap, norm


def add_colorbar(fig, ax, mesh, unit: str, low: float, high: float) -> None:
    cax = ax.inset_axes([1.025, 0, .04, 1])
    bar = fig.colorbar(mesh, cax=cax, label=unit)
    ticks = [low, low / 2 + high / 2, high]
    for precision in (4, 6, 9, 12, 17):
        labels = [f"{value:.{precision}g}" for value in ticks]
        if len(set(labels)) == len(ticks):
            break
    bar.set_ticks(ticks, labels=labels)


@dataclass
class Comparison:
    left: np.ndarray
    right: np.ndarray
    xyz_correct: np.ndarray
    xyz_correct_right: np.ndarray
    xyz_wrong: np.ndarray
    xyz_wrong_right: np.ndarray
    pnp_consistency_correct: np.ndarray
    pnp_consistency_wrong: np.ndarray
    stereo_pnp_correct: np.ndarray
    stereo_pnp_wrong: np.ndarray
    xyz_triangulated_correct: np.ndarray
    xyz_triangulated_wrong: np.ndarray
    delta_xyz: np.ndarray
    projected_wrong: np.ndarray
    projected_wrong_right: np.ndarray
    delta_uv: np.ndarray
    delta_uv_right: np.ndarray
    epipolar_correct: np.ndarray
    epipolar_wrong: np.ndarray
    pnp_rms_correct: float
    pnp_rms_correct_right: float


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="同一对原图角点分别使用正确和错误参数双目重建，比较 3D/2D/极线误差"
    )
    parser.add_argument("--correct_param", required=True, type=Path, help="正确参数 yml")
    parser.add_argument("--wrong_param", required=True, type=Path, help="错误参数 yml")
    parser.add_argument("--img_dir", required=True, type=Path, help="原始左右拼接图目录")
    parser.add_argument("--chessboard", type=Path, default=Path("chessboard/basic.yml"))
    parser.add_argument("--output", type=Path, help="输出目录，已存在时自动添加后缀")
    return parser.parse_args(argv)


def validate_params(params: dict) -> None:
    for side, index in (("left", 1), ("right", 2)):
        for key, shape in ((f"{side}K", (3, 3)), (f"R{index}", (3, 3)),
                           (f"P{index}", (3, 4))):
            matrix = params[key]
            if matrix.shape != shape or not np.isfinite(matrix).all():
                raise ValueError(f"{key}: 需要有限的 {shape} 矩阵")
        distortion = params[f"{side}D"]
        if distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
            raise ValueError(f"{side}D: 无效的 OpenCV 畸变系数")
        rotation = params[f"R{index}"]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-6
        ):
            raise ValueError(f"R{index}: 不是有效的旋转矩阵")
        for camera in (params[f"{side}K"], params[f"P{index}"][:, :3]):
            if camera[0, 0] <= 0 or camera[1, 1] <= 0 or not np.allclose(
                camera[2], [0, 0, 1]
            ):
                raise ValueError(f"{side}: 无效的相机内参矩阵")
    if min(params["imgsz"]) <= 0:
        raise ValueError("imgsz 必须为正")


def validate_stereo_extrinsics(params: dict) -> None:
    rotation = params["R"]
    translation = params["t"]
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.allclose(
        rotation.T @ rotation, np.eye(3), atol=1e-6
    ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError("双目参数 R: 不是有效的双目旋转矩阵")
    if translation.size != 3 or not np.isfinite(translation).all() or np.linalg.norm(
        translation
    ) <= 1e-12:
        raise ValueError("双目参数 t: 需要有限的非零双目平移")


def load_triangulation_params(path: Path) -> dict:
    params = load_stereo_params(path)
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise RuntimeError(f"无法打开参数文件: {path}")
    try:
        for key in ("R", "t"):
            node = storage.getNode(key)
            if node.empty():
                raise KeyError(f"参数文件 {path} 缺少双目外参: {key}")
            matrix = node.mat()
            if matrix is None:
                raise ValueError(f"参数文件 {path} 的 {key} 不是矩阵")
            params[key] = matrix
    finally:
        storage.release()
    validate_stereo_extrinsics(params)
    return params


def align_right_corners(
    left: np.ndarray, right: np.ndarray, rows: int, cols: int
) -> np.ndarray:
    """Resolve detector row/column flips for a normally oriented stereo rig."""
    left_grid = left.reshape(rows, cols, 2)
    right_grid = right.reshape(rows, cols, 2)
    for axis in (0, 1):
        lv = np.diff(left_grid, axis=axis).mean(axis=(0, 1))
        rv = np.diff(right_grid, axis=axis).mean(axis=(0, 1))
        norm = float(np.linalg.norm(lv) * np.linalg.norm(rv))
        similarity = float(np.dot(lv, rv)) / norm if norm > 0 else 0.0
        if abs(similarity) < 0.25:
            raise ValueError("左右棋盘格方向匹配不明确，请检查是否为同一棋盘及正常朝向双目图")
        if similarity < 0:
            right_grid = np.flip(right_grid, axis=axis)
    return np.ascontiguousarray(right_grid.reshape(-1, 2))


def undistort_points(
    raw: np.ndarray, camera: np.ndarray, distortion: np.ndarray,
    rotation: np.ndarray | None = None, projection: np.ndarray | None = None,
) -> np.ndarray:
    # OpenCV 5 folds the Iter overload into undistortPoints.
    undistort = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)
    return undistort(
        np.asarray(raw, dtype=np.float64).reshape(-1, 1, 2),
        camera,
        distortion,
        R=rotation,
        P=projection,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-10),
    ).reshape(-1, 2)


def rectify_corners(raw: np.ndarray, params: dict, side: str) -> np.ndarray:
    index = 1 if side == "left" else 2
    return undistort_points(
        raw, params[f"{side}K"], params[f"{side}D"],
        params[f"R{index}"], params[f"P{index}"],
    )


def solve_camera_pnp(
    object_points: np.ndarray, rectified: np.ndarray, params: dict, side: str
) -> tuple[np.ndarray, float]:
    index = 1 if side == "left" else 2
    camera = np.ascontiguousarray(params[f"P{index}"][:, :3])
    ok, rvec, tvec = cv2.solvePnP(
        object_points, rectified.reshape(-1, 1, 2), camera, None,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise ValueError(f"{side} 校正平面 solvePnP 失败")
    rotation, _ = cv2.Rodrigues(rvec)
    xyz_rectified = object_points @ rotation.T + tvec.reshape(1, 3)
    # R1/R2 map each physical camera frame to its rectified frame.
    xyz_camera = xyz_rectified @ params[f"R{index}"]
    if not np.isfinite(xyz_camera).all() or np.any(xyz_camera[:, 2] <= 0):
        raise ValueError("PnP 得到非有限坐标或相机后方的棋盘格")
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera, None)
    rms = float(np.sqrt(np.mean(np.sum(
        (projected.reshape(-1, 2) - rectified) ** 2, axis=1
    ))))
    return xyz_camera, rms


def project_camera_points(xyz: np.ndarray, params: dict, side: str) -> np.ndarray:
    projected, _ = cv2.projectPoints(
        xyz, np.zeros(3), np.zeros(3), params[f"{side}K"], params[f"{side}D"]
    )
    return projected.reshape(-1, 2)


def pnp_reprojection_residuals(
    object_points: np.ndarray, image_points: np.ndarray, params: dict,
) -> np.ndarray:
    """Fit left-camera PnP and return projected minus observed raw pixels."""
    objects = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    observed = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    if len(objects) != len(observed) or len(objects) < 4:
        raise ValueError("PnP 重投影需要数量相同且至少四个棋盘格角点")
    if not np.isfinite(objects).all() or not np.isfinite(observed).all():
        raise ValueError("PnP 重投影角点必须为有限值")
    ok, rvec, tvec = cv2.solvePnP(
        objects, observed, params["leftK"], params["leftD"],
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise ValueError("左目原图 solvePnP 失败")
    projected, _ = cv2.projectPoints(objects, rvec, tvec, params["leftK"], params["leftD"])
    residual = projected.reshape(-1, 2) - observed
    if not np.isfinite(residual).all():
        raise ValueError("左目 PnP 重投影残差不是有限值")
    return residual


def triangulate_camera_model(
    left_raw: np.ndarray, right_raw: np.ndarray, params: dict
) -> np.ndarray:
    validate_stereo_extrinsics(params)
    undistorted_pixels = []
    for side, pixels in (("left", left_raw), ("right", right_raw)):
        camera = params[f"{side}K"]
        points = undistort_points(pixels, camera, params[f"{side}D"], projection=camera)
        # Validate the inverse distortion numerically; triangulation below uses pixels.
        check_points = np.column_stack([points, np.ones(len(points))]) @ np.linalg.inv(camera).T
        roundtrip = project_camera_points(check_points, params, side)
        if not np.isfinite(points).all() or not np.isfinite(roundtrip).all() or np.max(
            np.linalg.norm(roundtrip - pixels, axis=1)
        ) > 1e-3:
            raise ValueError(f"{side}: 去畸变未收敛，投影往返残差超过 0.001 px")
        undistorted_pixels.append(points)
    left_projection = params["leftK"] @ np.column_stack([np.eye(3), np.zeros(3)])
    right_projection = params["rightK"] @ np.column_stack([
        params["R"], params["t"].reshape(3)
    ])
    homogeneous = cv2.triangulatePoints(
        left_projection, right_projection, undistorted_pixels[0].T, undistorted_pixels[1].T
    ).T
    if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 3]) <= 1e-12):
        raise ValueError("双目三角化退化，无法恢复有限 3D 点")
    reconstructed = homogeneous[:, :3] / homogeneous[:, 3, None]
    reconstructed_right = reconstructed @ params["R"].T + params["t"].reshape(1, 3)
    if not np.isfinite(reconstructed).all() or np.any(reconstructed[:, 2] <= 0) or np.any(
        reconstructed_right[:, 2] <= 0
    ):
        raise ValueError("双目三角化得到非有限坐标或相机后方的点")
    return reconstructed


def compare_corners(
    left: np.ndarray, right: np.ndarray, object_points: np.ndarray,
    correct: dict, wrong: dict,
) -> Comparison:
    left = np.asarray(left, dtype=np.float64).reshape(-1, 2)
    right = np.asarray(right, dtype=np.float64).reshape(-1, 2)
    if len(left) != len(object_points) or left.shape != right.shape:
        raise ValueError("棋盘格模型与左右角点数量不一致")
    lc = rectify_corners(left, correct, "left")
    lw = rectify_corners(left, wrong, "left")
    rc = rectify_corners(right, correct, "right")
    rw = rectify_corners(right, wrong, "right")
    xyz_correct, rms_correct = solve_camera_pnp(object_points, lc, correct, "left")
    xyz_correct_right, rms_correct_right = solve_camera_pnp(object_points, rc, correct, "right")
    xyz_wrong, _ = solve_camera_pnp(object_points, lw, wrong, "left")
    xyz_wrong_right, _ = solve_camera_pnp(object_points, rw, wrong, "right")
    consistency_correct = pnp_consistency(xyz_correct, xyz_correct_right, correct)
    consistency_wrong = pnp_consistency(xyz_wrong, xyz_wrong_right, wrong)
    xyz_triangulated_correct = triangulate_camera_model(left, right, correct)
    xyz_triangulated_wrong = triangulate_camera_model(left, right, wrong)
    reference_right = (
        xyz_triangulated_correct @ correct["R"].T + correct["t"].reshape(1, 3)
    )
    projected = project_camera_points(xyz_triangulated_correct, wrong, "left")
    projected_right = project_camera_points(reference_right, wrong, "right")
    result = Comparison(
        left=left, right=right,
        xyz_correct=xyz_correct, xyz_correct_right=xyz_correct_right,
        xyz_wrong=xyz_wrong, xyz_wrong_right=xyz_wrong_right,
        pnp_consistency_correct=consistency_correct, pnp_consistency_wrong=consistency_wrong,
        stereo_pnp_correct=xyz_triangulated_correct - xyz_correct,
        stereo_pnp_wrong=xyz_triangulated_wrong - xyz_wrong,
        xyz_triangulated_correct=xyz_triangulated_correct,
        xyz_triangulated_wrong=xyz_triangulated_wrong,
        delta_xyz=xyz_triangulated_wrong - xyz_triangulated_correct,
        projected_wrong=projected, projected_wrong_right=projected_right,
        delta_uv=projected - left, delta_uv_right=projected_right - right,
        epipolar_correct=rc[:, 1] - lc[:, 1], epipolar_wrong=rw[:, 1] - lw[:, 1],
        pnp_rms_correct=rms_correct, pnp_rms_correct_right=rms_correct_right,
    )
    if not all(np.isfinite(values).all() for values in (
        result.delta_xyz, result.delta_uv, result.delta_uv_right,
        result.epipolar_correct, result.epipolar_wrong,
        result.pnp_consistency_correct, result.pnp_consistency_wrong,
        result.stereo_pnp_correct, result.stereo_pnp_wrong,
    )):
        raise ValueError("误差计算出现非有限数值")
    return result


def pnp_consistency(left_xyz: np.ndarray, right_xyz: np.ndarray, params: dict) -> np.ndarray:
    validate_stereo_extrinsics(params)
    # X_right = R X_left + t; row-vector inverse is (X_right - t) R.
    return (right_xyz - params["t"].reshape(1, 3)) @ params["R"] - left_xyz


def magnitude_color(value: float, limit: float) -> tuple[int, int, int]:
    ratio = min(abs(value) / limit, 1.0) if limit > 0 else 0.0
    return (0, 255, int(round(510 * ratio))) if ratio <= 0.5 else (
        0, int(round(510 * (1 - ratio))), 255
    )


def draw_values(
    image: np.ndarray, points: np.ndarray, values: np.ndarray,
    limit: float | np.ndarray,
) -> None:
    values = np.asarray(values).reshape(len(points), -1)
    if values.shape[1] != 7:
        raise ValueError("汇总图需要 dx/dy/dz、du/dv、epiC/epiW 共七个误差分量")
    limits = np.broadcast_to(limit, (values.shape[1],))
    font_scale = .6
    groups = ((0, 1, 2), (3, 4), (5, 6))
    height, width = image.shape[:2]
    for point, components in zip(points, values):
        x, y = (int(round(float(v))) for v in point)
        if not (0 <= x < width and 0 <= y < height):
            continue
        cv2.circle(image, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
        rows = [
            [
                ("(" if i == 0 else "") + f"{components[index]:+.2f}"
                + (")" if i == len(group) - 1 else ", ")
                for i, index in enumerate(group)
            ]
            for group in groups
        ]
        widths = [
            [cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0]
             for text in row]
            for row in rows
        ]
        text_width = max(sum(row) for row in widths)
        tx = max(0, min(x + 7, width - text_width - 1))
        ty = max(20, min(y - 5, height - 24 * (len(groups) - 1) - 5))
        for row_index, (group, texts, text_widths) in enumerate(zip(groups, rows, widths)):
            cursor_x = tx
            for index, text, segment_width in zip(group, texts, text_widths):
                position = (cursor_x, ty + 24 * row_index)
                cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(
                    image, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    magnitude_color(float(components[index]), float(limits[index])),
                    1, cv2.LINE_AA,
                )
                cursor_x += segment_width


def add_title(image: np.ndarray, lines: tuple[str, ...]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    out = cv2.copyMakeBorder(
        image, 28 * len(lines) + 12, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25)
    )
    height = 28 * len(lines) + 12
    header = Image.fromarray(out[:height])
    draw = ImageDraw.Draw(header)
    font = ImageFont.truetype(chinese_font_path(), 18)
    for i, text in enumerate(lines):
        draw.text((10, 4 + 28 * i), text, font=font, fill=(255, 255, 255))
    out[:height] = np.asarray(header)
    return out


def write_visualizations(
    image: np.ndarray, result: Comparison, output: Path, name: str,
    excluded: np.ndarray | None = None,
    sources: ImageSources | None = None,
) -> None:
    left, _ = split_stereo(image)
    keep = np.ones(len(result.left), dtype=bool) if excluded is None else ~excluded
    xyz_limit = float(np.max(np.abs(result.delta_xyz[keep]))) if keep.any() else 0.
    uv_limit = float(np.max(np.abs(result.delta_uv[keep]))) if keep.any() else 0.
    limit = float(max(np.max(np.abs(result.epipolar_correct[keep])),
                      np.max(np.abs(result.epipolar_wrong[keep])))) if keep.any() else 0.
    combined_values = error_values(result)
    combined_limits = np.array([xyz_limit] * 3 + [uv_limit] * 2 + [limit] * 2)
    combined = cv2.resize(left, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    draw_values(combined, result.left * 4, combined_values, combined_limits)
    if excluded is not None:
        for point in result.left[excluded] * 4:
            cv2.drawMarker(
                combined, tuple(np.rint(point).astype(int)), (255, 0, 255),
                cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA,
            )
    exclusion_note = (
        f"；剔除 {int(excluded.sum())}/{len(keep)}（紫色叉）；色标依据保留点"
        if excluded is not None else ""
    )
    statistics = []
    if keep.any():
        for indices in ((0, 1, 2), (3, 4), (5, 6)):
            labels = ("dx", "dy", "dz", "duL", "dvL", "dy'_epiC", "dy'_epiW")
            statistics.append("；".join(
                f"{labels[i]}：{mean_std_text(combined_values[keep, i])}" for i in indices
            ))
    else:
        statistics.append("无保留角点，均值和标准差不可计算")
    combined = add_title(combined, (
        *(source_lines(sources, image_name=name) if sources is not None else ()),
        *statistics,
        "左目原图放大 4 倍；角点依次为 (dx, dy, dz)、(du, dv)、(dy'_epiC, dy'_epiW)",
        "dx/dy/dz = 错误三角化 - 正确三角化；单位：棋盘格 size",
        "du/dv = 错误投影 - 原图检测角点（像素）；dy'_epiC/W = 正确/错误参数校正后的右目纵坐标 - 左目纵坐标（像素）",
        f"按绝对值着色：绿=0，黄=一半，红=最大；最大值 XYZ={xyz_limit:.4g}，UV={uv_limit:.4g}，极线={limit:.4g}"
        + exclusion_note,
    ))
    path = output / f"{name}_3d.png"
    if not cv2.imwrite(str(path), combined):
        raise OSError(f"写入失败: {path}")


def write_corner_csv(
    path: Path, result: Comparison, cols: int, triggered: np.ndarray | None = None,
) -> None:
    groups = (
        (("u", "v"), result.left),
        (("right_u", "right_v"), result.right),
        (("x_correct", "y_correct", "z_correct"), result.xyz_correct),
        (("x_correct_right", "y_correct_right", "z_correct_right"), result.xyz_correct_right),
        (("x_wrong", "y_wrong", "z_wrong"), result.xyz_wrong),
        (("x_wrong_right", "y_wrong_right", "z_wrong_right"), result.xyz_wrong_right),
        (("x_triangulated_correct", "y_triangulated_correct", "z_triangulated_correct"),
         result.xyz_triangulated_correct),
        (("x_triangulated_wrong", "y_triangulated_wrong", "z_triangulated_wrong"),
         result.xyz_triangulated_wrong),
        (("dx", "dy", "dz"), result.delta_xyz),
        (("u_projected_wrong", "v_projected_wrong"), result.projected_wrong),
        (("right_u_projected_wrong", "right_v_projected_wrong"), result.projected_wrong_right),
        (("du_left", "dv_left"), result.delta_uv),
        (("du_right", "dv_right"), result.delta_uv_right),
        (("epipolar_dy_correct",), result.epipolar_correct[:, None]),
        (("epipolar_dy_wrong",), result.epipolar_wrong[:, None]),
        (ERROR_NAMES[9:12], result.stereo_pnp_correct),
        (ERROR_NAMES[12:15], result.stereo_pnp_wrong),
        (("pnp_lrC_dx", "pnp_lrC_dy", "pnp_lrC_dz"), result.pnp_consistency_correct),
        (("pnp_lrW_dx", "pnp_lrW_dy", "pnp_lrW_dz"), result.pnp_consistency_wrong),
    )
    data = np.column_stack([values for _, values in groups])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["corner_id", "row", "col"] + [key for keys, _ in groups for key in keys]
            + ["excluded", "outlier_metrics"]
        )
        for i, values in enumerate(data):
            metrics = [] if triggered is None else [
                name for name, flag in zip(ERROR_NAMES, triggered[i]) if flag
            ]
            writer.writerow(
                [i, i // cols, i % cols] + values.tolist() + [int(bool(metrics)), ";".join(metrics)]
            )


def summarize(values: np.ndarray) -> dict | None:
    if len(values) == 0:
        return None
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "mean_abs": np.mean(np.abs(values), axis=0).tolist(),
        "max_abs": np.max(np.abs(values), axis=0).tolist(),
    }


def error_values(result: Comparison) -> np.ndarray:
    return np.column_stack([
        result.delta_xyz, result.delta_uv, result.epipolar_correct, result.epipolar_wrong
    ])


def heatmap_values(result: Comparison) -> np.ndarray:
    return np.column_stack([
        result.delta_xyz, result.delta_uv, result.delta_uv_right,
        result.epipolar_correct, result.epipolar_wrong,
        result.stereo_pnp_correct, result.stereo_pnp_wrong,
    ])


def identify_outliers(errors: np.ndarray) -> tuple[np.ndarray, dict]:
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 2 or errors.shape[1] != len(ERROR_NAMES) or len(errors) == 0 or not np.isfinite(
        errors
    ).all():
        raise ValueError(f"离群判定需要非空、有限的 Nx{len(ERROR_NAMES)} 误差")
    q1, q3 = np.percentile(errors, [25, 75], axis=0, method="linear")
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    triggered = (errors < lower) | (errors > upper)
    return triggered, {
        name: {
            "q1": float(q1[i]), "q3": float(q3[i]), "iqr": float(iqr[i]),
            "lower": float(lower[i]), "upper": float(upper[i]),
            "n_triggered": int(triggered[:, i].sum()),
        }
        for i, name in enumerate(ERROR_NAMES)
    }


def retained_pnp_rms(
    result: Comparison, correct: dict, keep: np.ndarray, side: str,
) -> float | None:
    if not keep.any():
        return None
    index = 1 if side == "left" else 2
    xyz = result.xyz_correct if side == "left" else result.xyz_correct_right
    raw = result.left if side == "left" else result.right
    projected, _ = cv2.projectPoints(
        xyz[keep] @ correct[f"R{index}"].T, np.zeros(3), np.zeros(3),
        correct[f"P{index}"][:, :3], None,
    )
    residual = projected.reshape(-1, 2) - rectify_corners(raw[keep], correct, side)
    return float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))


def build_error_heatmaps(
    points: np.ndarray, right_points: np.ndarray, errors: np.ndarray,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w, h = image_size
    points = np.asarray(points, dtype=np.float64)
    right_points = np.asarray(right_points, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or errors.shape != (
        len(points), len(ERROR_NAMES)
    ) or right_points.shape != points.shape:
        raise ValueError(f"热图需要非空的左右 Nx2 原图角点及 Nx{len(ERROR_NAMES)} 误差")
    if w <= 0 or h <= 0 or not all(np.isfinite(array).all() for array in (
        points, right_points, errors
    )):
        raise ValueError("热图尺寸、角点或误差无效")
    for side, coordinates in (("left", points), ("right", right_points)):
        if np.any(coordinates < 0) or np.any(coordinates[:, 0] >= w) or np.any(
            coordinates[:, 1] >= h
        ):
            raise ValueError(f"{side}: 热图角点超出未校正图像范围")
    x_edges = np.append(np.arange(0, w, 32, dtype=np.float64), float(w))
    y_edges = np.append(np.arange(0, h, 32, dtype=np.float64), float(h))
    bins = (y_edges, x_edges)
    coordinates = [
        right_points if i in (5, 6) else points for i in range(len(ERROR_NAMES))
    ]
    counts = np.stack([
        np.histogram2d(coords[:, 1], coords[:, 0], bins=bins)[0] for coords in coordinates
    ], axis=-1)
    sums = np.stack([
        np.histogram2d(coords[:, 1], coords[:, 0], bins=bins, weights=errors[:, i])[0]
        for i, coords in enumerate(coordinates)
    ], axis=-1)
    means = np.full(sums.shape, np.nan)
    np.divide(sums, counts, out=means, where=counts > 0)
    return x_edges, y_edges, counts.astype(np.int64), means


def intrinsics_changes(correct: dict, wrong: dict) -> dict:
    distortion_names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6",
                        "s1", "s2", "s3", "s4", "tauX", "tauY")
    changes = {}
    for side in ("left", "right"):
        camera_delta = wrong[f"{side}K"] - correct[f"{side}K"]
        correct_d = correct[f"{side}D"].ravel()
        wrong_d = wrong[f"{side}D"].ravel()
        n = max(len(correct_d), len(wrong_d))
        distortion_delta = np.pad(wrong_d, (0, n - len(wrong_d))) - np.pad(
            correct_d, (0, n - len(correct_d))
        )
        changes[side] = {
            "fx": float(camera_delta[0, 0]), "fy": float(camera_delta[1, 1]),
            "cx": float(camera_delta[0, 2]), "cy": float(camera_delta[1, 2]),
            "distortion": dict(zip(distortion_names[:n], distortion_delta.tolist())),
        }
    return changes


def intrinsics_influence(
    left_points: np.ndarray, right_points: np.ndarray, correct: dict, wrong: dict,
) -> dict:
    left_points = np.asarray(left_points, dtype=np.float64)
    right_points = np.asarray(right_points, dtype=np.float64)
    if left_points.ndim != 2 or left_points.shape[1] != 2 or len(left_points) == 0 or (
        right_points.shape != left_points.shape
    ) or not np.isfinite(left_points).all() or not np.isfinite(right_points).all():
        raise ValueError("单项参数实验需要非空、有限的左右 Nx2 原图角点")
    baseline = triangulate_camera_model(left_points, right_points, correct)

    def effect(error):
        return {"mean": error.mean(axis=0).tolist()}

    try:
        wrong_error = triangulate_camera_model(left_points, right_points, wrong) - baseline
    except (ValueError, cv2.error) as exception:
        raise ValueError(f"全错误参数三角化实验失败: {exception}") from exception
    indices = {"cx": (0, 2), "cy": (1, 2), "fx": (0, 0), "fy": (1, 1)}
    parameters = {}
    for side in ("left", "right"):
        parameters[side] = {}
        for name in (*indices, "D"):
            trial = correct.copy()
            if name == "D":
                trial[f"{side}D"] = wrong[f"{side}D"]
                unchanged = np.array_equal(
                    correct[f"{side}D"].ravel(), wrong[f"{side}D"].ravel()
                )
            else:
                camera = correct[f"{side}K"].copy()
                camera[indices[name]] = wrong[f"{side}K"][indices[name]]
                trial[f"{side}K"] = camera
                unchanged = camera[indices[name]] == correct[f"{side}K"][indices[name]]
            if unchanged:
                error = np.zeros_like(baseline)
            else:
                try:
                    error = triangulate_camera_model(left_points, right_points, trial) - baseline
                except (ValueError, cv2.error) as exception:
                    raise ValueError(f"{side} {name}: 单项内参实验失败: {exception}") from exception
            parameters[side][name] = effect(error)
    extrinsics = {}
    for name in ("R", "t"):
        trial = correct.copy()
        trial[name] = wrong[name]
        if np.array_equal(np.asarray(correct[name]).reshape(-1), np.asarray(wrong[name]).reshape(-1)):
            error = np.zeros_like(baseline)
        else:
            try:
                error = triangulate_camera_model(left_points, right_points, trial) - baseline
            except (ValueError, cv2.error) as exception:
                raise ValueError(f"{name}: 单项外参实验失败: {exception}") from exception
        extrinsics[name] = effect(error)
    return {
        "definition": (
            "same detected raw stereo corners; replace one side's cx/cy/fx/fy/D or stereo R/t "
            "with wrong value; triangulate with hybrid parameters minus correct triangulation"
        ),
        "units": "chessboard.size unit", "axes": ["dx", "dy", "dz"],
        "n_corners": len(left_points), "filter": "same final global IQR retained observations",
        "all_wrong_calibration": summarize(wrong_error),
        "all_wrong_definition": (
            "same raw corners triangulated with wrong K/D/R/t minus correct K/D/R/t"
        ),
        "parameters": parameters, "extrinsics": extrinsics,
        "extrinsics_definition": "replace R or t independently; other parameters correct",
        "interpretation": "one-at-a-time effects, not additive or percentage contributions",
    }


def parameter_comparison_table(
    correct: dict, wrong: dict, correct_name: str, wrong_name: str,
    influence: dict | None = None,
) -> dict:
    rows = []

    def add_row(name, note, camera, baseline, current, delta):
        rows.append({
            "parameter": name, "note": note, "camera": camera,
            "baseline": np.asarray(baseline).tolist(), "wrong": np.asarray(current).tolist(),
            "delta": np.asarray(delta).tolist(),
            "bold": bool(np.any(np.abs(delta) > .3)),
        })

    notes = {
        "cx": ("水平主点，px", (0, 2)), "cy": ("垂直主点，px", (1, 2)),
        "fx": ("水平像素焦距，px", (0, 0)), "fy": ("垂直像素焦距，px", (1, 1)),
    }
    for name, (note, index) in notes.items():
        for side, camera in (("left", "左"), ("right", "右")):
            baseline = correct[f"{side}K"][index]
            current = wrong[f"{side}K"][index]
            add_row(name, note, camera, baseline, current, current - baseline)
    for side, camera in (("left", "左"), ("right", "右")):
        baseline = correct[f"{side}D"].ravel()
        current = wrong[f"{side}D"].ravel()
        n = max(len(baseline), len(current))
        baseline = np.pad(baseline, (0, n - len(baseline)))
        current = np.pad(current, (0, n - len(current)))
        add_row("D", f"畸变系数，{n} 项", camera, baseline, current, current - baseline)
    baseline_r = np.rad2deg(cv2.Rodrigues(correct["R"])[0].ravel())
    current_r = np.rad2deg(cv2.Rodrigues(wrong["R"])[0].ravel())
    delta_r = np.rad2deg(cv2.Rodrigues(wrong["R"] @ correct["R"].T)[0].ravel())
    add_row("R", "双目相对旋转，度", "双目", baseline_r, current_r, delta_r)
    baseline_t, current_t = correct["t"].ravel(), wrong["t"].ravel()
    add_row("t", "双目平移，size 单位", "双目", baseline_t, current_t, current_t - baseline_t)
    if influence is not None:
        for row in rows:
            side = {"左": "left", "右": "right"}.get(row["camera"])
            row["influence"] = (
                influence["parameters"][side][row["parameter"]] if side is not None
                else influence["extrinsics"][row["parameter"]]
            )
    return {
        "baseline_file": correct_name, "wrong_file": wrong_name,
        "direction": "wrong - correct; R uses Rodrigues(wrong_R @ correct_R.T) in degrees",
        "bold_threshold": .3, "rows": rows,
        "influence": influence,
    }


def write_error_heatmaps(
    points: np.ndarray, right_points: np.ndarray, errors: np.ndarray,
    image_size: tuple[int, int],
    output: Path, n_images: int, n_excluded: int = 0,
    z_correct: np.ndarray | None = None,
    calibration_changes: dict | None = None,
    parameter_table: dict | None = None,
    sources: ImageSources | None = None,
    pnp_reprojection: np.ndarray | None = None,
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    configure_plot_font()
    x_edges, y_edges, counts, means = build_error_heatmaps(points, right_points, errors, image_size)
    names = ERROR_NAMES
    if pnp_reprojection is not None:
        pnp_reprojection = np.asarray(pnp_reprojection, dtype=np.float64)
        if pnp_reprojection.shape != (len(points), 4) or not np.isfinite(pnp_reprojection).all():
            raise ValueError("PnP 重投影热图需要与保留角点对应的有限 Nx4 残差")
        sums = np.stack([
            np.histogram2d(points[:, 1], points[:, 0], bins=(y_edges, x_edges),
                           weights=pnp_reprojection[:, i])[0]
            for i in range(4)
        ], axis=-1)
        extra_counts = np.repeat(counts[:, :, :1], 4, axis=-1)
        extra_means = np.full(sums.shape, np.nan)
        np.divide(sums, extra_counts, out=extra_means, where=extra_counts > 0)
        counts = np.concatenate((counts, extra_counts), axis=-1)
        means = np.concatenate((means, extra_means), axis=-1)
        errors = np.column_stack((errors, pnp_reprojection))
        names = ERROR_NAMES + PNP_REPROJECTION_NAMES
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    depth = None
    depth_field = None
    if z_correct is not None:
        z_correct = np.asarray(z_correct, dtype=np.float64)
        if z_correct.shape != (len(points),) or not np.isfinite(z_correct).all() or np.any(
            z_correct <= 0
        ):
            raise ValueError("Z 距离图需要与保留角点一一对应的有限正 Z 值")
        depth_sums = np.histogram2d(
            points[:, 1], points[:, 0], bins=(y_edges, x_edges), weights=z_correct,
        )[0]
        depth_means = np.full(depth_sums.shape, np.nan)
        np.divide(depth_sums, counts[:, :, 0], out=depth_means, where=counts[:, :, 0] > 0)
        depth_field = np.ma.masked_invalid(depth_means)
        depth = {
            "name": "zC", "definition": "correct stereo triangulation Z in original left camera frame",
            "coordinate_camera": "left", "units": "chessboard.size unit",
            "aggregation": "mean of retained correct stereo triangulation Z per cell",
            "color_limits": [float(z_correct.min()), float(z_correct.max())],
            "color": "viridis sequential, near to far",
            "occupied_cells": int(np.count_nonzero(counts[:, :, 0])),
        }
    occupied = counts > 0
    ranges = np.column_stack([np.min(errors, axis=0), np.max(errors, axis=0)])
    depth_cmap = plt.get_cmap("viridis").with_extremes(bad="#d9d9d9")
    color_limits = {}
    contour_levels = {}
    filename = "error_heatmaps.png"
    nrows = 6 if pnp_reprojection is not None else 5
    fig, axes = plt.subplots(nrows, 4, figsize=(24, (36 if parameter_table else 27)
                                               + (5 if nrows == 6 else 0)))
    positions = (
        (0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (1, 1), (1, 3), (2, 0), (2, 1),
        (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2),
    )
    if pnp_reprojection is not None:
        positions += ((5, 0), (5, 1), (5, 2), (5, 3))
    panels = list(zip(names, positions))
    if depth is not None:
        panels.append(("zC", (0, 3)))
    try:
        for i, (name, position) in enumerate(panels):
            ax = axes[position]
            is_depth = name == "zC"
            unit = "棋盘格 size 单位" if i < 3 or 9 <= i < 15 else "像素"
            if is_depth:
                assert depth is not None and depth_field is not None
                field = depth_field
                color_min, color_max = depth["color_limits"]
                has_colorbar = color_min < color_max
                cmap, norm = depth_cmap, matplotlib.colors.Normalize(color_min, color_max)
            else:
                color_min, color_max = (float(value) for value in ranges[i])
                field = np.ma.masked_where(~occupied[:, :, i], means[:, :, i])
                has_colorbar = color_min < color_max
                cmap, norm = error_colormap(color_min, color_max)
            ax.set_facecolor("#d9d9d9")
            mesh = ax.pcolormesh(
                x_edges, y_edges, field, cmap=cmap, norm=norm, shading="flat",
            )
            levels = []
            if min(field.shape) >= 2:
                quads = np.ma.stack([
                    field[:-1, :-1], field[:-1, 1:], field[1:, :-1], field[1:, 1:]
                ])
                covered = ~np.ma.getmaskarray(quads).any(axis=0)
                if covered.any():
                    low = float(field.min())
                    high = float(field.max())
                    if low < high:
                        quad_min = quads.min(axis=0).filled(np.nan)
                        quad_max = quads.max(axis=0).filled(np.nan)
                        levels = [
                            float(level) for level in MaxNLocator(nbins=7).tick_values(low, high)
                            if low < level < high and np.any(
                                covered & (quad_min <= level) & (quad_max >= level)
                                & (quad_min < quad_max)
                            )
                        ]
            if levels:
                contours = ax.contour(
                    x_centers, y_centers, field, levels=levels, colors="#333333",
                    linewidths=.7, alpha=.8, corner_mask=False,
                )
                labels = ax.clabel(contours, fmt="%.3g", fontsize=9, inline=True)
                for label in labels:
                    label.set_bbox(dict(facecolor="white", edgecolor="none", alpha=.8, pad=.3))
            if is_depth:
                depth["contour_levels"] = levels
            else:
                contour_levels[name] = levels
            ax.set_xlim(0, 1280)
            ax.set_ylim(1024, 0)
            ax.set_xticks(np.linspace(0, 1280, 6))
            ax.set_yticks(np.linspace(0, 1024, 5))
            ax.set_aspect("equal")
            side = "right" if i in (5, 6) else "left"
            camera_label = "右" if side == "right" else "左"
            ax.set_xlabel(f"u（{camera_label}目原图像素）")
            ax.set_ylabel(f"v（{camera_label}目原图像素）")
            ax.set_title(
                f"zC 正确双目深度 [{color_min:.4g}, {color_max:.4g}]"
                if is_depth else
                f"{display_error_name(name)} [{color_min:.4g}, {color_max:.4g}]"
                + f"\n{mean_std_text(errors[:, i])}"
            )
            if is_depth:
                ax.set_title(ax.get_title() + f"\n{mean_std_text(z_correct)}")
            if has_colorbar:
                add_colorbar(fig, ax, mesh, unit, color_min, color_max)
            else:
                ax.text(
                    .03, .97, f"数值恒定：{color_min:.4g}",
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8),
                )
            if not is_depth:
                color_limits[name] = [color_min, color_max]
        axes[2, 2].axis("off")
        axes[2, 2].text(
            .05, .9,
            ("各行：\n(dx, dy, dz, zC)\n" if depth is not None else "各行：\n(dx, dy, dz)\n")
            + "(duL, duR, dvL, dvR)\n(dy'_epiC, dy'_epiW)\n\n"
            "(dx_pnpC, dy_pnpC, dz_pnpC)\n"
            "(dx_pnpW, dy_pnpW, dz_pnpW)\n\n"
            + ("第六行：原图 PnP 重投影 du/dv；\n"
               "正确/错误参数各自拟合，投影减观测。\n\n"
               if pnp_reprojection is not None else "")
            + "duL/dvL 使用左目原图位置；\n"
            "duR/dvR 使用右目原图位置。\n\n"
            "每格为保留观测的有符号均值。\n"
            "标题和色标为保留观测的最小、最大值。\n"
            "每幅图独立定标；跨零时零为白色。\n"
            "全正为浅到深红，全负为深到浅蓝。\n"
            "灰色为无观测；不插值。\n"
            "细等高线为均值，仅连接完整邻格。",
            transform=axes[2, 2].transAxes, va="top", fontsize=11,
        )
        if depth is None:
            axes[0, 3].axis("off")
        axes[2, 3].axis("off")
        for row, label in ((3, "正确"), (4, "错误")):
            axes[row, 3].axis("off")
            axes[row, 3].text(
                .05, .9, f"{label}参数：双目三角化与左目 PnP\n"
                "两者使用同一批原图角点及该套参数。\n\n"
                "误差 = 双目三角化 - 左目 PnP。\n"
                "单位：棋盘格 size；位置：左目原图。\n\n"
                "15 个误差共用全局 IQR 离群并集。\n"
                "反映整体标定一致性，而非仅内参漂移。",
                transform=axes[row, 3].transAxes, va="top", fontsize=11,
            )
        if depth is not None:
            axes[2, 3].text(
                .05, .98, "zC = 正确双目深度 Z，不是 dz。\n"
                "紫色近，黄色远；使用同一保留角点，\n不对 Z 额外筛选。",
                transform=axes[2, 3].transAxes, va="top", fontsize=11,
            )
        source_text = "\n".join(source_lines(sources)) if sources is not None else ""
        title = (f"全部照片误差热图：{n_images} 张，保留 {len(points)} 个角点，"
                 f"剔除 {n_excluded} 个；32 像素网格，原图坐标")
        fig.suptitle(f"{source_text}\n{title}" if source_text else title, fontsize=16)
        top = .96 - (len(source_text.splitlines()) * 20 / (72 * fig.get_figheight())
                     if source_text else 0)
        fig.tight_layout(rect=(0, .29 if parameter_table else 0, 1, top))
        if parameter_table is not None:
            from matplotlib.font_manager import FontProperties

            def format_value(value, signed=False):
                if isinstance(value, list):
                    parts = [format(number, "+.6f" if signed else ".6f") for number in value]
                    return "[" + ",\n ".join(
                        ", ".join(parts[i:i + 2]) for i in range(0, len(parts), 2)
                    ) + "]"
                return format(value, "+.3f" if signed else ".3f")

            has_influence = parameter_table.get("influence") is not None
            cells = []
            for row in parameter_table["rows"]:
                values = [
                    row["parameter"], row["note"], row["camera"],
                    format_value(row["baseline"]), format_value(row["wrong"]),
                    format_value(row["delta"], signed=True),
                ]
                if has_influence:
                    effect = row["influence"]
                    values.extend(
                        f"{effect['mean'][i]:+.4g}"
                        if effect is not None else "不适用"
                        for i in range(3)
                    )
                cells.append(values)
            if has_influence:
                for label, key in (("全错误参数重建", "all_wrong_calibration"),):
                    summary = parameter_table["influence"][key]
                    cells.append([
                        "整体", label, "双目", "—", "—", "—",
                        *[f"{summary['mean'][i]:+.4g}" for i in range(3)],
                    ])
            labels = ["参数", "含义", "相机", "基准值（正确）",
                      "错误参数值", "变化量（错误 − 正确）"]
            if has_influence:
                labels.extend(f"{axis} 均值" for axis in ("dx", "dy", "dz"))
            renderer = fig.canvas.get_renderer()
            font = FontProperties(family=matplotlib.rcParams["font.family"], size=9, weight="bold")
            widths = [
                max(renderer.get_text_width_height_descent(line, font, ismath=False)[0]
                    for value in [labels[col], *(row[col] for row in cells)]
                    for line in value.split("\n")) / .8
                for col in range(len(labels))
            ]
            table_width = sum(widths) / fig.bbox.width
            table_ax = fig.add_axes(((1 - table_width) / 2, .025, table_width, .205))
            table_ax.axis("off")
            table = table_ax.table(
                cellText=cells, colLabels=labels,
                colWidths=[width / sum(widths) for width in widths],
                cellLoc="center", bbox=(0, 0, 1, 1),
            )
            table.auto_set_font_size(False)
            row_weights = [1] + [max(value.count("\n") + 1 for value in row) for row in cells]
            for (row_index, _), cell in table.get_celld().items():
                summary_row = row_index > len(parameter_table["rows"])
                bold = row_index == 0 or summary_row or parameter_table["rows"][row_index - 1]["bold"]
                cell.set_height(row_weights[row_index] / sum(row_weights))
                cell.get_text().set_fontsize(9)
                cell.get_text().set_fontweight("bold" if bold else "normal")
                cell.set_facecolor("#e8edf3" if row_index == 0 or summary_row else
                                   "#fff1db" if bold else "#ffffff")
                cell.set_edgecolor("#999999")
            fig.text(
                .035, .282 if source_text else .255,
                (source_text + "\n" if source_text else
                 f"基准（正确）：{parameter_table['baseline_file']}    "
                 f"错误：{parameter_table['wrong_file']}\n")
                + "任一分量 |变化量| > 0.3：整行加粗。R 值为旋转向量（度），"
                "R 变化为相对旋转向量；cx/cy 是成像主点，不是物理光心。"
                + ("\n单项：同一原图角点，仅该重建参数换为错误值；单项三角化减正确三角化。"
                   "表中为有符号均值；全体使用同一保留点集，不计算绝对值均值贡献度。"
                   "\nR/t 各自单独替换，其余参数保持正确；整体行使用全部错误参数。"
                   if has_influence else ""),
                fontsize=10 if source_text else 12, va="top" if source_text else "baseline",
            )
        fig.savefig(output / filename, dpi=150)
    finally:
        plt.close(fig)
    return {
        "plane": "unrectified_camera_image_pixels",
        "coordinate_camera": {
            name: "right" if i in (5, 6) else "left" for i, name in enumerate(names)
        },
        "aggregation": "signed mean of all corner observations per cell",
        "cell_size_px": 32,
        "n_images": n_images,
        "n_corners": len(points),
        "n_excluded": n_excluded,
        "grid_shape": list(counts.shape[:2]),
        "occupied_cells": {
            name: int(np.count_nonzero(occupied[:, :, i])) for i, name in enumerate(names)
        },
        "empty_cells": "gray, no interpolation",
        "color": "per-panel actual range; diverging around zero or sequential for single-sign values",
        "color_scale_source": "minimum and maximum retained raw corner error per variable, before cell averaging",
        "color_limits": color_limits,
        "value_ranges": {name: ranges[i].tolist() for i, name in enumerate(names)},
        "pnp_reprojection_definition": (
            "left raw image PnP, projected minus observed pixels; fit all board corners; "
            "signed component means of existing IQR-retained observations"
            if pnp_reprojection is not None else None
        ),
        "calibration_changes": calibration_changes,
        "parameter_table": parameter_table,
        "contour_levels": contour_levels,
        "depth": depth,
        "u_limits": [0, 1280],
        "v_limits": [0, 1024],
        "file": filename,
    }


def projection_simulation_fields(
    correct: dict, wrong: dict, depths: tuple[float, ...] = (300., 400., 500.),
) -> tuple[dict, dict]:
    """Compare K/D at every integer pixel, for planes of constant left-camera Z."""
    validate_stereo_extrinsics(correct)
    if correct["imgsz"] != wrong["imgsz"]:
        raise ValueError("两份参数的 imgsz 不一致，不能直接比较")
    if not depths or not np.isfinite(depths).all() or min(depths) <= 0:
        raise ValueError("模拟深度必须为非空、有限正数")
    width, height = correct["imgsz"]
    fields = {}
    masks = {}
    center_z = float((-correct["t"].reshape(3) @ correct["R"])[2])
    for side in ("left", "right"):
        delta = np.empty((height, width, 2), dtype=np.float64)
        direction_z = np.empty((height, width), dtype=np.float64)
        for start in range(0, height, 64):
            stop = min(start + 64, height)
            u, v = np.meshgrid(np.arange(width), np.arange(start, stop))
            pixels = np.column_stack((u.ravel(), v.ravel())).astype(np.float64)
            normalized = undistort_points(pixels, correct[f"{side}K"], correct[f"{side}D"])
            rays = np.column_stack((normalized, np.ones(len(normalized))))
            correct_pixels = project_camera_points(rays, correct, side)
            wrong_pixels = project_camera_points(rays, wrong, side)
            if not np.isfinite(normalized).all() or not np.isfinite(wrong_pixels).all() or not (
                np.isfinite(correct_pixels).all()
            ):
                raise ValueError(f"{side}: 模拟投影产生非有限值")
            if np.max(np.linalg.norm(correct_pixels - pixels, axis=1)) > 1e-3:
                raise ValueError(f"{side}: 模拟去畸变未收敛，投影往返残差超过 0.001 px")
            delta[start:stop] = (wrong_pixels - correct_pixels).reshape(stop - start, width, 2)
            direction_z[start:stop] = (
                rays[:, 2] if side == "left" else (rays @ correct["R"])[:, 2]
            ).reshape(stop - start, width)
        fields[side] = delta
        masks[side] = []
        for depth in depths:
            origin_z = 0. if side == "left" else center_z
            forward = (np.abs(direction_z) > 1e-12) & (
                (depth - origin_z) * direction_z > 0
            )
            if not forward.any():
                raise ValueError(f"{side}: Z={depth:g} 平面不在相机前方视野内")
            masks[side].append(forward)
    return fields, masks


def triangulation_simulation_fields(
    correct: dict, wrong: dict, depths: tuple[float, ...] = DEFAULT_SIMULATION_DEPTHS,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    validate_stereo_extrinsics(correct)
    validate_stereo_extrinsics(wrong)
    if correct["imgsz"] != wrong["imgsz"]:
        raise ValueError("两份参数的 imgsz 不一致，不能直接比较")
    if not depths or not np.isfinite(depths).all() or min(depths) <= 0:
        raise ValueError("模拟深度必须为非空、有限正数")
    width, height = correct["imgsz"]
    errors = [np.full((height, width, 3), np.nan) for _ in depths]
    masks = [np.zeros((height, width), dtype=bool) for _ in depths]
    for start in range(0, height, 64):
        stop = min(start + 64, height)
        u, v = np.meshgrid(np.arange(width), np.arange(start, stop))
        pixels = np.column_stack((u.ravel(), v.ravel())).astype(np.float64)
        normalized = undistort_points(pixels, correct["leftK"], correct["leftD"])
        rays = np.column_stack((normalized, np.ones(len(normalized))))
        left_projection = project_camera_points(rays, correct, "left")
        if not np.isfinite(rays).all() or not np.isfinite(left_projection).all() or np.max(
            np.linalg.norm(left_projection - pixels, axis=1)
        ) > 1e-3:
            raise ValueError("左目模拟去畸变未收敛，投影往返残差超过 0.001 px")
        for i, depth in enumerate(depths):
            reference = rays * depth
            right_reference = reference @ correct["R"].T + correct["t"].reshape(1, 3)
            right_projection = project_camera_points(right_reference, correct, "right")
            if not np.isfinite(right_projection).all():
                raise ValueError(f"Z={depth:g}: 右目模拟投影产生非有限值")
            valid = (
                (right_reference[:, 2] > 0) & (right_projection[:, 0] >= 0)
                & (right_projection[:, 0] < width) & (right_projection[:, 1] >= 0)
                & (right_projection[:, 1] < height)
            )
            masks[i][start:stop] = valid.reshape(stop - start, width)
            if valid.any():
                try:
                    reconstructed = triangulate_camera_model(
                        left_projection[valid], right_projection[valid], wrong,
                    )
                except (ValueError, cv2.error) as error:
                    raise ValueError(f"Z={depth:g} 模拟三角化失败: {error}") from error
                block = errors[i][start:stop].reshape(-1, 3)
                block[valid] = reconstructed - reference[valid]
    for depth, mask in zip(depths, masks):
        if not mask.any():
            raise ValueError(f"Z={depth:g}: 左右相机没有共同可见的模拟像素")
    return errors, masks


def draw_simulation_contours(
    ax, values: np.ndarray, valid: np.ndarray,
    x_coords: np.ndarray | None = None, y_coords: np.ndarray | None = None,
) -> list[float]:
    from matplotlib.ticker import MaxNLocator

    if min(values.shape) < 2 or not (
        valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    ).any():
        return []
    data = values[valid]
    minimum, maximum = float(data.min()), float(data.max())
    if minimum == maximum:
        return []
    low, high = np.percentile(data, [5, 95])
    if low == high:
        low, high = minimum, maximum
    levels = [
        float(level) for level in MaxNLocator(nbins=4).tick_values(low, high)
        if minimum < level < maximum
    ]
    if not levels:
        levels = [(minimum + maximum) / 2]
    contours = ax.contour(
        np.arange(values.shape[1]) if x_coords is None else x_coords,
        np.arange(values.shape[0]) if y_coords is None else y_coords,
        np.ma.masked_where(~valid, values), levels=levels,
        colors="#333333", linewidths=.65, alpha=.8, corner_mask=False,
    )
    drawn = []
    for level, segments in zip(contours.levels, contours.allsegs):
        segments = [segment for segment in segments if len(segment) > 1]
        if not segments:
            continue
        drawn.append(float(level))
        segment = max(segments, key=len)
        if len(segment) >= 10:
            labels = ax.clabel(
                contours, levels=[level], manual=[tuple(segment[len(segment) // 2])],
                fmt="%.3g", fontsize=8, inline=True,
            )
            for label in labels:
                label.set_bbox(dict(facecolor="white", edgecolor="none", alpha=.8, pad=.3))
    return drawn


def pnp_reprojection_simulation_fields(
    correct: dict, wrong: dict, rows: int, cols: int, size: float,
    depths: tuple[float, ...] = DEFAULT_SIMULATION_DEPTHS,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return raw-image PnP residual components at each virtual board anchor."""
    if correct["imgsz"] != wrong["imgsz"]:
        raise ValueError("两份参数的 imgsz 不一致，不能直接比较")
    if rows < 2 or cols < 2 or not np.isfinite(size) or size <= 0:
        raise ValueError("棋盘格 rows/cols 至少为 2，size 必须为有限正数")
    if not depths or not np.isfinite(depths).all() or min(depths) <= 0:
        raise ValueError("模拟深度必须为非空、有限正数")
    width, height = correct["imgsz"]
    x_edges = np.append(np.arange(0, width, 32, dtype=np.float64), float(width))
    y_edges = np.append(np.arange(0, height, 32, dtype=np.float64), float(height))
    x = (x_edges[:-1] + x_edges[1:]) / 2
    y = (y_edges[:-1] + y_edges[1:]) / 2
    u, v = np.meshgrid(x, y)
    pixels = np.column_stack((u.ravel(), v.ravel()))
    normalized = undistort_points(pixels, correct["leftK"], correct["leftD"])
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    projected = project_camera_points(rays, correct, "left")
    if not np.isfinite(rays).all() or not np.isfinite(projected).all() or np.max(
        np.linalg.norm(projected - pixels, axis=1)
    ) > 1e-3:
        raise ValueError("PnP 重投影模拟去畸变未收敛，往返残差超过 0.001 px")
    objects = np.zeros((rows * cols, 3), dtype=np.float64)
    objects[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * size
    anchor = (rows // 2) * cols + cols // 2
    offsets = objects - objects[anchor]
    fields, masks = [], []
    for depth in depths:
        reference = rays[:, None, :] * depth + offsets[None, :, :]
        observations = project_camera_points(
            reference.reshape(-1, 3), correct, "left"
        ).reshape(len(pixels), len(objects), 2)
        if not np.isfinite(observations).all():
            raise ValueError(f"Z={depth:g}: PnP 重投影模拟产生非有限值")
        visible = (
            (observations[:, :, 0] >= 0) & (observations[:, :, 0] < width)
            & (observations[:, :, 1] >= 0) & (observations[:, :, 1] < height)
        ).all(axis=1)
        field = np.full((len(pixels), 4), np.nan)
        for index in np.flatnonzero(visible):
            try:
                for col, params in enumerate((correct, wrong)):
                    residual = pnp_reprojection_residuals(objects, observations[index], params)
                    field[index, 2 * col:2 * col + 2] = residual[anchor]
            except (ValueError, cv2.error) as error:
                raise ValueError(
                    f"Z={depth:g}, 原图锚点 ({pixels[index, 0]:g},{pixels[index, 1]:g}) "
                    f"的 PnP 重投影模拟失败: {error}"
                ) from error
        fields.append(field.reshape(len(y), len(x), 4))
        masks.append(visible.reshape(len(y), len(x)))
    return x_edges, y_edges, fields, masks


def write_projection_simulation(
    correct: dict, wrong: dict, output: Path, depths: tuple[float, ...] = DEFAULT_SIMULATION_DEPTHS,
    sources: ImageSources | None = None,
) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_plot_font()
    fields, masks = projection_simulation_fields(correct, wrong, (400.,))
    xyz_errors, xyz_masks = triangulation_simulation_fields(correct, wrong, depths)
    width, height = correct["imgsz"]
    fig, axes = plt.subplots(
        len(depths) + 1, 4,
        figsize=(24, 5 * (len(depths) + 1) + (2 if sources else 0)), squeeze=False,
    )
    projection = {"z_left": 400., "panels": {}}
    rows = []

    def plot_panel(ax, values, valid, title, side, unit):
        low, high = float(values[valid].min()), float(values[valid].max())
        cmap, norm = error_colormap(low, high)
        mesh = ax.imshow(
            np.ma.masked_where(~valid, values), origin="upper", cmap=cmap,
            norm=norm, interpolation="nearest",
            extent=(-.5, width - .5, height - .5, -.5),
        )
        contour_levels = draw_simulation_contours(ax, values, valid)
        ax.set_title(f"{title} [{low:.4g}, {high:.4g}]\n{mean_std_text(values[valid])}")
        ax.set_xlabel(f"u（{'左' if side == 'left' else '右'}目原图像素）")
        ax.set_ylabel("v（原图像素）")
        if low < high:
            add_colorbar(fig, ax, mesh, unit, low, high)
        else:
            ax.text(.03, .97, f"数值恒定：{low:.4g}", transform=ax.transAxes, va="top",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
        return {
            "min": low, "max": high,
            "mean": float(values[valid].mean()),
            "std": float(values[valid].std()),
            "mean_abs": float(np.abs(values[valid]).mean()),
            "valid_pixels": int(valid.sum()), "invalid_pixels": int(valid.size - valid.sum()),
            "color_limits": [low, high], "contour_levels": contour_levels,
        }

    try:
        for j, (side, component, name) in enumerate((
            ("left", 0, "duL"), ("right", 0, "duR"),
            ("left", 1, "dvL"), ("right", 1, "dvR"),
        )):
            valid = masks[side][0]
            values = fields[side][:, :, component]
            projection["panels"][name] = plot_panel(
                axes[0, j], values, valid, f"Z=400 {name}（像素）", side, "像素",
            )
        for i, depth in enumerate(depths):
            details = {"z_left": float(depth), "panels": {}}
            for j, name in enumerate(("dx", "dy", "dz")):
                details["panels"][name] = plot_panel(
                    axes[i + 1, j], xyz_errors[i][:, :, j], xyz_masks[i],
                    f"Z={depth:g} {name}", "left", "棋盘格 size 单位",
                )
            axes[i + 1, 3].axis("off")
            panel = details["panels"]["dx"]
            axes[i + 1, 3].text(
                .05, .75, f"Z={depth:g}（左目坐标系）\n"
                "正确 K/D/R/t 将同一 3D 点投影到双目原图。\n"
                "使用错误 K/D 和错误 R/t 三角化。\n"
                "误差 = 重建点 - 参考点。\n\n"
                f"共同视野：{panel['valid_pixels']} 像素\n"
                f"视野外：{panel['invalid_pixels']} 像素（灰色）\n"
                "不做 IQR 筛选。",
                transform=axes[i + 1, 3].transAxes, va="top", fontsize=11,
            )
            rows.append(details)
        source_text = "\n".join(source_lines(sources, simulated=True)) if sources is not None else ""
        fig.suptitle(
            (source_text + "\n" if source_text else "")
            + "2D：Z=400 时错误 K/D 投影 - 正确 K/D 投影；"
            "3D：错误 K/D/R/t 三角化 - 参考点\n"
            "2D 固定正确 R/t；Z 为左目坐标系深度；每幅图独立定标",
            fontsize=14,
        )
        top = .95 - (len(source_text.splitlines()) * 18 / (72 * fig.get_figheight())
                     if source_text else 0)
        fig.tight_layout(rect=(0, 0, 1, top))
        filename = "projection_simulation.png"
        fig.savefig(output / filename, dpi=150)
    finally:
        plt.close(fig)
    for name, panel in projection["panels"].items():
        if panel["invalid_pixels"]:
            print(
                f"[警告] Z=400 {name}: {panel['invalid_pixels']} 像素射线"
                "未在相机前方与平面相交，显示为灰色",
                file=sys.stderr,
            )
    return {
        "file": filename, "image_size": [width, height], "pixel_step": 1,
        "projection_definition": "wrong K/D projection minus correct K/D projection of the same 3D point",
        "triangulation_definition": (
            "triangulate correct K/D/R/t left/right projections with wrong K/D/R/t, "
            "minus reference 3D point in original left camera frame"
        ),
        "planes": "constant Z in original left camera frame; chessboard.size unit",
        "extrinsics": "2D projection uses correct R/t; 3D triangulation uses wrong R/t",
        "projection_visibility": "each panel uses its own camera's correct raw pixel grid",
        "triangulation_visibility": (
            "left raw pixel grid; only points visible in both correct cameras; "
            "gray elsewhere; invalid wrong-model triangulation fails explicitly"
        ),
        "filter": "none; no image observations or IQR filtering",
        "projection_2d": projection, "triangulation_3d": rows,
    }


def pnp_stereo_simulation_fields(
    correct: dict, wrong: dict, rows: int, cols: int, size: float,
    depths: tuple[float, ...] = DEFAULT_SIMULATION_DEPTHS,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    validate_stereo_extrinsics(correct)
    validate_stereo_extrinsics(wrong)
    if correct["imgsz"] != wrong["imgsz"]:
        raise ValueError("两份参数的 imgsz 不一致，不能直接比较")
    if rows < 2 or cols < 2 or not np.isfinite(size) or size <= 0:
        raise ValueError("棋盘格 rows/cols 至少为 2，size 必须为有限正数")
    if not depths or not np.isfinite(depths).all() or min(depths) <= 0:
        raise ValueError("模拟深度必须为非空、有限正数")
    width, height = correct["imgsz"]
    x_edges = np.append(np.arange(0, width, 32, dtype=np.float64), float(width))
    y_edges = np.append(np.arange(0, height, 32, dtype=np.float64), float(height))
    x, y = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
    u, v = np.meshgrid(x, y)
    pixels = np.column_stack((u.ravel(), v.ravel()))
    normalized = undistort_points(pixels, correct["leftK"], correct["leftD"])
    rays = np.column_stack((normalized, np.ones(len(normalized))))
    projected = project_camera_points(rays, correct, "left")
    if not np.isfinite(rays).all() or not np.isfinite(projected).all() or np.max(
        np.linalg.norm(projected - pixels, axis=1)
    ) > 1e-3:
        raise ValueError("PnP 模拟左目去畸变未收敛，投影往返残差超过 0.001 px")
    objects = np.zeros((rows * cols, 3), dtype=np.float64)
    objects[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * size
    anchor = (rows // 2) * cols + cols // 2
    offsets = objects - objects[anchor]
    fields, masks = [], []
    for depth in depths:
        reference = rays[:, None, :] * depth + offsets[None, :, :]
        right_reference = reference @ correct["R"].T + correct["t"].reshape(1, 1, 3)
        left_pixels = project_camera_points(reference.reshape(-1, 3), correct, "left").reshape(
            len(pixels), len(objects), 2
        )
        right_pixels = project_camera_points(
            right_reference.reshape(-1, 3), correct, "right"
        ).reshape(len(pixels), len(objects), 2)
        if not np.isfinite(left_pixels).all() or not np.isfinite(right_pixels).all():
            raise ValueError(f"Z={depth:g}: PnP 模拟投影产生非有限值")
        visible = (
            (right_reference[:, :, 2] > 0) & (left_pixels[:, :, 0] >= 0)
            & (left_pixels[:, :, 0] < width) & (left_pixels[:, :, 1] >= 0)
            & (left_pixels[:, :, 1] < height) & (right_pixels[:, :, 0] >= 0)
            & (right_pixels[:, :, 0] < width) & (right_pixels[:, :, 1] >= 0)
            & (right_pixels[:, :, 1] < height)
        ).all(axis=1)
        field = np.full((len(pixels), 6), np.nan)
        indices = np.flatnonzero(visible)
        if len(indices):
            try:
                tri_correct = triangulate_camera_model(
                    left_pixels[indices, anchor], right_pixels[indices, anchor], correct,
                )
                tri_wrong = triangulate_camera_model(
                    left_pixels[indices, anchor], right_pixels[indices, anchor], wrong,
                )
            except (ValueError, cv2.error) as error:
                raise ValueError(f"Z={depth:g} PnP 模拟三角化失败: {error}") from error
            for j, index in enumerate(indices):
                try:
                    pnp_correct, _ = solve_camera_pnp(
                        objects, rectify_corners(left_pixels[index], correct, "left"),
                        correct, "left",
                    )
                    pnp_wrong, _ = solve_camera_pnp(
                        objects, rectify_corners(left_pixels[index], wrong, "left"),
                        wrong, "left",
                    )
                except (ValueError, cv2.error) as error:
                    raise ValueError(
                        f"Z={depth:g}, 原图角点 ({pixels[index, 0]:g},{pixels[index, 1]:g}) "
                        f"的 PnP 模拟失败: {error}"
                    ) from error
                field[index, :3] = tri_correct[j] - pnp_correct[anchor]
                field[index, 3:] = tri_wrong[j] - pnp_wrong[anchor]
        fields.append(field.reshape(len(y), len(x), 6))
        masks.append(visible.reshape(len(y), len(x)))
    return x_edges, y_edges, fields, masks


def write_pnp_stereo_simulation(
    correct: dict, wrong: dict, output: Path, rows: int, cols: int, size: float,
    depths: tuple[float, ...] = DEFAULT_SIMULATION_DEPTHS,
    sources: ImageSources | None = None,
) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_plot_font()
    x_edges, y_edges, fields, masks = pnp_stereo_simulation_fields(
        correct, wrong, rows, cols, size, depths,
    )
    reproj_x, reproj_y, reproj_fields, reproj_masks = pnp_reprojection_simulation_fields(
        correct, wrong, rows, cols, size, depths,
    )
    if not np.array_equal(x_edges, reproj_x) or not np.array_equal(y_edges, reproj_y):
        raise ValueError("PnP 重投影与三角化模拟网格不一致")
    x, y = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
    names = ERROR_NAMES[9:] + PNP_REPROJECTION_NAMES
    numerical_floor = max(depths) * 1e-6
    fig, axes = plt.subplots(
        2 * len(depths), 6, figsize=(34.5, 10 * len(depths) + (2 if sources else 0)),
        squeeze=False,
    )
    metadata = []
    try:
        for row, (depth, field, valid, reproj_field, reproj_valid) in enumerate(
            zip(depths, fields, masks, reproj_fields, reproj_masks)
        ):
            details = {"z_left": float(depth), "valid_positions": int(valid.sum()),
                       "invalid_positions": int(valid.size - valid.sum()),
                       "reprojection_valid_positions": int(reproj_valid.sum()), "panels": {}}
            if not valid.any():
                print(f"[警告] Z={depth:g}: 没有左右目均完整可见的虚拟棋盘格", file=sys.stderr)
            for col, name in enumerate(names):
                ax = axes[2 * row + (col >= 6), col if col < 6 else col - 6]
                panel_valid = valid if col < 6 else reproj_valid
                values = field[:, :, col] if col < 6 else reproj_field[:, :, col - 6]
                if panel_valid.any():
                    data = values[panel_valid]
                    low, high = float(data.min()), float(data.max())
                    floor = numerical_floor if col < 6 else 1e-6
                    near_zero = (col < 3 or col in (6, 7)) and max(abs(low), abs(high)) < floor
                    cmap, norm = error_colormap(low, high)
                    mesh = ax.pcolormesh(
                        x_edges, y_edges, np.ma.masked_where(~panel_valid, values),
                        cmap=cmap, norm=norm, shading="flat",
                    )
                    levels = (
                        draw_simulation_contours(ax, values, panel_valid, x, y)
                        if low < high and not near_zero else []
                    )
                    ax.set_title(
                        f"Z={depth:g} {display_error_name(name)} [{low:.3g}, {high:.3g}]\n"
                        f"{mean_std_text(data)}",
                        fontsize=9,
                    )
                    if low < high:
                        add_colorbar(fig, ax, mesh, "棋盘格 size 单位" if col < 6 else "px",
                                     low, high)
                    if near_zero or low == high:
                        message = (f"数值接近零（<{floor:.2g}）"
                                   if near_zero else f"数值恒定：{low:.3g}")
                        ax.text(.03, .97, message, transform=ax.transAxes, va="top",
                                fontsize=8, bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
                    details["panels"][name] = {
                        "min": low, "max": high, "mean": float(data.mean()),
                        "std": float(data.std()),
                        "mean_abs": float(np.abs(data).mean()),
                        "color_limits": [low, high],
                        "numerically_near_zero": near_zero, "contour_levels": levels,
                    }
                else:
                    ax.set_facecolor("#d9d9d9")
                    ax.set_title(f"Z={depth:g} {display_error_name(name)}：无完整棋盘可见")
                    details["panels"][name] = None
                ax.set_xlim(x_edges[0], x_edges[-1])
                ax.set_ylim(y_edges[-1], y_edges[0])
                ax.set_aspect("equal")
                ax.set_xlabel("u（左目原图像素）")
                ax.set_ylabel("v（左目原图像素）")
            for ax in axes[2 * row + 1, 4:]:
                ax.axis("off")
            metadata.append(details)
        source_text = "\n".join(source_lines(sources, simulated=True)) if sources is not None else ""
        fig.suptitle(
            (source_text + "\n" if source_text else "")
            + "虚拟棋盘格：双目三角化 - 左目 PnP；正确与错误参数对比\n"
            "32 像素锚点网格；棋盘平行成像平面；三角化需双目完整可见\n"
            "每个深度的第二行为 PnP 重投影 du/dv：左目原图，投影减观测；仅需左目完整可见",
            fontsize=15,
        )
        top = .95 - (len(source_text.splitlines()) * 19 / (72 * fig.get_figheight())
                     if source_text else 0)
        fig.tight_layout(rect=(0, 0, 1, top))
        filename = "projection_pnp_comparison.png"
        fig.savefig(output / filename, dpi=150)
    finally:
        plt.close(fig)
    return {
        "file": filename,
        "definition": "stereo triangulation minus left PnP, each with its own K/D/R/t",
        "projection": "noiseless correct K/D/R/t; fronto-parallel virtual chessboard",
        "chessboard": {"rows": rows, "cols": cols, "size": size,
                       "anchor_row": rows // 2, "anchor_col": cols // 2},
        "pixel_step": 32, "visibility": "all board corners must be visible in both correct cameras",
        "coordinates": "original left camera frame; chessboard.size unit",
        "filter": "none; no IQR filtering",
        "pnp_reprojection_definition": (
            "signed raw left image PnP projected minus observed at the board anchor; "
            "fit all board corners; only left visibility required; units px"
        ),
        "correct_numerical_display_floor": numerical_floor,
        "depths": metadata,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        correct = load_triangulation_params(args.correct_param.resolve())
        wrong = load_triangulation_params(args.wrong_param.resolve())
        validate_params(correct)
        validate_params(wrong)
        if correct["imgsz"] != wrong["imgsz"]:
            raise ValueError("两份参数的 imgsz 不一致，不能直接比较")
        board_path = resolve_chessboard_path(args.chessboard, Path(__file__)).resolve()
        rows, cols, size = load_chessboard_config(board_path)
        sources = ImageSources(args.correct_param.resolve(), args.wrong_param.resolve(),
                               board_path, args.img_dir.resolve())
        if rows < 2 or cols < 2 or not np.isfinite(size) or size <= 0:
            raise ValueError("棋盘格 rows/cols 至少为 2，size 必须为有限正数")
        images = list_top_images(args.img_dir.resolve())
        if not images:
            raise ValueError("输入目录没有顶层图像")
        output = unique_output_dir(args.output.resolve() if args.output else
                                   Path(f"{args.img_dir.resolve()}_intrinsics_comparison"))
        output.mkdir(parents=True, exist_ok=False)
        objects = np.zeros((rows * cols, 3), dtype=np.float64)
        objects[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * size
        report = {
            "schema_version": 13,
            "correct_param": str(args.correct_param.resolve()),
            "wrong_param": str(args.wrong_param.resolve()),
            "image_dir": str(sources.image_dir),
            "chessboard_config": str(sources.chessboard),
            "camera": "left_original_camera_frame",
            "definitions": {
                "delta_xyz": "X_triangulated_wrong - X_triangulated_correct, original left camera frame",
                "csv_xyz": (
                    "x/y/z_correct and x/y/z_wrong: left-camera PnP; "
                    "x/y/z_triangulated_correct and x/y/z_triangulated_wrong: stereo triangulation"
                ),
                "pnp_left_vs_stereo": (
                    "pnpC/pnpW = stereo triangulation - left PnP, each using its own calibration"
                ),
                "pnp_lr_consistency": (
                    "(X_pnp_right - t) @ R - X_pnp_left, row vectors; "
                    "each calibration's own K/D/R1/R2/P1/P2/R/t; original left camera frame"
                ),
                "reconstruction": (
                    "same detected raw stereo corners -> each calibration's own K/D undistortion "
                    "-> triangulation with its own K_left[I|0], K_right[R|t]"
                ),
                "interpretation": (
                    "3D triangulation uses real detected correspondences; left-frame results "
                    "compared assuming the same physical left camera frame; not independent ground truth"
                ),
                "delta_uv": (
                    "project(left wrong K/D, X_triangulated_correct) - detected_left_raw"
                ),
                "delta_uv_right": (
                    "project(right wrong K/D, R_correct X_triangulated_correct + t_correct) "
                    "- detected_right_raw"
                ),
                "epipolar_dy": "rectified_y_right - rectified_y_left",
                "units": "XYZ: chessboard.size unit; UV/epipolar: pixel",
                "rectification": "each parameter file's own R1/R2/P1/P2; raw corners mapped analytically",
                "color": "absolute component; per-image scales, shared correct/wrong epipolar scale",
            },
            "chessboard": {"rows": rows, "cols": cols, "size": size},
            "images": [],
            "skipped": [],
        }
        w, h = correct["imgsz"]
        comparisons = []
        for path in images:
            try:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("图像无法读取")
                if image.shape[:2] != (h, 2 * w):
                    raise ValueError(f"尺寸应为 {2*w}x{h}，实际 {image.shape[1]}x{image.shape[0]}")
                left, right = split_stereo(image)
                corners = []
                for label, half in (("left", left), ("right", right)):
                    found, points = detect_chessboard_corners(
                        cv2.cvtColor(half, cv2.COLOR_BGR2GRAY), (cols, rows)
                    )
                    if not found or points is None:
                        raise ValueError(f"{label} 棋盘格角点检测失败")
                    corners.append(points.reshape(-1, 2))
                matched_right = align_right_corners(corners[0], corners[1], rows, cols)
                result = compare_corners(corners[0], matched_right, objects, correct, wrong)
            except (ValueError, cv2.error) as error:
                print(f"[警告] {path.name}: {error}，跳过", file=sys.stderr)
                report["skipped"].append({"file": path.name, "reason": str(error)})
                continue
            comparisons.append((path, result))
        retained_count = 0
        if comparisons:
            all_errors = np.vstack([heatmap_values(result) for _, result in comparisons])
            triggered, bounds = identify_outliers(all_errors)
            excluded = triggered.any(axis=1)
            retained_count = int((~excluded).sum())
            details = []
            offset = 0
            for path, result in comparisons:
                for corner_id in np.flatnonzero(excluded[offset:offset + len(result.left)]):
                    i = offset + int(corner_id)
                    details.append({
                        "file": path.name, "corner_id": int(corner_id),
                        "row": int(corner_id) // cols, "col": int(corner_id) % cols,
                        "u": float(result.left[corner_id, 0]),
                        "v": float(result.left[corner_id, 1]),
                        "right_u": float(result.right[corner_id, 0]),
                        "right_v": float(result.right[corner_id, 1]),
                        **dict(zip(ERROR_NAMES, all_errors[i].tolist())),
                        "outlier_metrics": [
                            name for name, flag in zip(ERROR_NAMES, triggered[i]) if flag
                        ],
                    })
                offset += len(result.left)
            report["outliers"] = {
                "method": "global single-pass per-variable Q1-1.5*IQR / Q3+1.5*IQR; union",
                "percentile_method": "linear",
                "zero_iqr": "retain only values equal to Q1=Q3",
                "n_input": len(all_errors), "n_excluded": int(excluded.sum()),
                "n_retained": retained_count, "bounds": bounds, "points": details,
                "file": "outliers.csv",
            }
            with (output / "outliers.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "file", "corner_id", "row", "col", "u", "v", "right_u", "right_v",
                    *ERROR_NAMES, "outlier_metrics",
                ])
                writer.writeheader()
                for point in details:
                    writer.writerow({**point, "outlier_metrics": ";".join(point["outlier_metrics"])})
            print(f"[剔除] {int(excluded.sum())}/{len(all_errors)} 个角点，保留 {retained_count}")
            for point in details:
                values = ", ".join(f"{name}={point[name]:+.6g}" for name in ERROR_NAMES)
                print(
                    f"[离群] {point['file']} #{point['corner_id']} "
                    f"L=({point['u']:.6f},{point['v']:.6f}) "
                    f"R=({point['right_u']:.6f},{point['right_v']:.6f}); {values}; "
                    f"触发={','.join(point['outlier_metrics'])}"
                )
            offset = 0
        for path, result in comparisons:
            image_triggered = triggered[offset:offset + len(result.left)]
            image_excluded = image_triggered.any(axis=1)
            keep = ~image_excluded
            offset += len(result.left)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (h, 2 * w):
                raise ValueError(f"{path.name}: 输出标注时原图无法读取或尺寸已改变")
            write_visualizations(image, result, output, path.name, image_excluded, sources)
            write_corner_csv(output / f"{path.name}_corners.csv", result, cols, image_triggered)
            report["images"].append({
                "file": path.name,
                "corners": len(result.left),
                "n_excluded": int(image_excluded.sum()), "n_retained": int(keep.sum()),
                "delta_xyz": summarize(result.delta_xyz[keep]),
                "delta_uv": summarize(result.delta_uv[keep]),
                "delta_uv_right": summarize(result.delta_uv_right[keep]),
                "epipolar_correct": summarize(result.epipolar_correct[keep]),
                "epipolar_wrong": summarize(result.epipolar_wrong[keep]),
                "pnp_consistency_correct": summarize(result.pnp_consistency_correct[keep]),
                "pnp_consistency_wrong": summarize(result.pnp_consistency_wrong[keep]),
                "stereo_pnp_correct": summarize(result.stereo_pnp_correct[keep]),
                "stereo_pnp_wrong": summarize(result.stereo_pnp_wrong[keep]),
                "correct_rectified_pnp_rms_px": {
                    side: retained_pnp_rms(result, correct, keep, side)
                    for side in ("left", "right")
                },
            })
            if not keep.any():
                print(f"[警告] {path.name}: 所有角点被剔除，统计为 null", file=sys.stderr)
            print(f"[完成] {path.name}")
        if retained_count:
            all_points = np.vstack([result.left for _, result in comparisons])
            all_right_points = np.vstack([result.right for _, result in comparisons])
            reprojection_errors = np.vstack([
                np.column_stack([
                    pnp_reprojection_residuals(objects, result.left, params)
                    for params in (correct, wrong)
                ])
                for _, result in comparisons
            ])[~excluded]
            report["statistics"] = {
                name: summarize(all_errors[~excluded, i])
                for i, name in enumerate(ERROR_NAMES)
            }
            influence = intrinsics_influence(
                all_points[~excluded], all_right_points[~excluded],
                correct, wrong,
            )
            print("[完成] 10 项单项内参及 R/t 双目三角化实验与整体误差统计")
            report["heatmaps"] = write_error_heatmaps(
                all_points[~excluded], all_right_points[~excluded], all_errors[~excluded],
                correct["imgsz"], output,
                sum(item["n_retained"] > 0 for item in report["images"]), int(excluded.sum()),
                z_correct=np.concatenate([
                    result.xyz_triangulated_correct[:, 2] for _, result in comparisons
                ])[~excluded],
                calibration_changes=intrinsics_changes(correct, wrong),
                parameter_table=parameter_comparison_table(
                    correct, wrong, args.correct_param.name, args.wrong_param.name,
                    influence=influence,
                ),
                sources=sources,
                pnp_reprojection=reprojection_errors,
            )
            print(f"[完成] {len(ERROR_NAMES)} 个误差热图及正确双目 Z 距离图已合并为 error_heatmaps.png")
        elif comparisons:
            print("[错误] 全部角点被剔除，未生成热图；原始数据和剔除明细已保留", file=sys.stderr)
        if comparisons:
            report["projection_simulation"] = write_projection_simulation(
                correct, wrong, output, sources=sources,
            )
            print("[完成] Z=400 内参投影差异及 Z=300/400/500/600/700 双目三角化误差图")
            report["pnp_stereo_simulation"] = write_pnp_stereo_simulation(
                correct, wrong, output, rows, cols, size, sources=sources,
            )
            print("[完成] 虚拟棋盘格双目三角化与左目 PnP 对比图")
            print("[完成] 已在现有误差图中加入原图 PnP 重投影 du/dv")
        with (output / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"输出目录: {output}")
        print(f"成功 {len(report['images'])} 张，跳过 {len(report['skipped'])} 张")
        return 0 if retained_count else 1
    except (OSError, KeyError, ValueError, RuntimeError, cv2.error) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
