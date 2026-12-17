#!/usr/bin/env python3
"""Visualize intrinsic projection differences without stereo images."""

import argparse
import json
import sys
from pathlib import Path

import cv2

from compare_intrinsics import (
    DEFAULT_SIMULATION_DEPTHS,
    ImageSources,
    load_triangulation_params,
    validate_params,
    write_pnp_stereo_simulation,
    write_projection_simulation,
)
from stereo_utils import load_chessboard_config, resolve_chessboard_path, unique_output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="模拟内参投影差异和指定深度的双目三角化误差")
    parser.add_argument("--correct_param", required=True, type=Path)
    parser.add_argument("--wrong_param", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chessboard", type=Path, default=Path("chessboard/basic.yml"))
    parser.add_argument(
        "--depths", nargs="+", type=float, default=DEFAULT_SIMULATION_DEPTHS,
        help="双目三角化深度（默认 300 400 500 600 700）；2D 投影固定 Z=400",
    )
    args = parser.parse_args(argv)
    try:
        correct = load_triangulation_params(args.correct_param.resolve())
        wrong = load_triangulation_params(args.wrong_param.resolve())
        validate_params(correct)
        validate_params(wrong)
        board_path = resolve_chessboard_path(args.chessboard, Path(__file__)).resolve()
        rows, cols, size = load_chessboard_config(board_path)
        sources = ImageSources(args.correct_param.resolve(), args.wrong_param.resolve(), board_path)
        output = unique_output_dir(args.output.resolve())
        output.mkdir(parents=True, exist_ok=False)
        result = write_projection_simulation(correct, wrong, output, tuple(args.depths), sources)
        result["pnp_stereo_simulation"] = write_pnp_stereo_simulation(
            correct, wrong, output, rows, cols, size, tuple(args.depths), sources,
        )
        result["correct_param"] = str(args.correct_param.resolve())
        result["wrong_param"] = str(args.wrong_param.resolve())
        result["chessboard_config"] = str(board_path)
        with (output / "projection_simulation.json").open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"输出目录: {output}")
        return 0
    except (OSError, KeyError, ValueError, RuntimeError, cv2.error) as error:
        print(f"[错误] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
