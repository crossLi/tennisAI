#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


PHASE_SPECS: Sequence[Tuple[str, str, float]] = (
    ("01_yinpai", "引拍关键帧", -0.67),
    ("02_qianhui", "前挥关键帧", -0.20),
    ("03_chuqiu", "触球关键帧", 0.0),
    ("04_suihui", "随挥关键帧", 0.54),
    ("05_huanyuan", "还原关键帧", 1.07),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从网球视频中抽取一次击打的 5 个关键帧")
    parser.add_argument("input", help="输入视频路径")
    parser.add_argument(
        "--output-dir",
        default="",
        help="输出目录，默认写入 analysis_outputs/<视频名>/five_keyframes",
    )
    parser.add_argument(
        "--clip-start-sec",
        type=float,
        default=None,
        help="手动指定击打片段起始时间（秒）",
    )
    parser.add_argument(
        "--clip-end-sec",
        type=float,
        default=None,
        help="手动指定击打片段结束时间（秒）",
    )
    parser.add_argument(
        "--clip-half-window",
        type=float,
        default=1.2,
        help="自动定位击打时，围绕动作峰值向前后各截取多少秒，默认 1.2",
    )
    parser.add_argument(
        "--peak-rank",
        type=int,
        default=1,
        help="自动定位时选择第几个动作峰值，按强度从高到低计数，默认 1",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=4.0,
        help="整段视频找动作峰值时的采样帧率，默认 4",
    )
    return parser.parse_args()


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def output_dir_for(video_path: Path, custom_output_dir: str) -> Path:
    if custom_output_dir:
        return Path(custom_output_dir).expanduser().resolve()
    root = Path(__file__).resolve().parent / "analysis_outputs" / video_path.stem / "five_keyframes"
    return root


def load_video_meta(video_path: Path) -> Dict[str, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration_sec = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def smooth_scores(values: np.ndarray) -> np.ndarray:
    if len(values) < 5:
        return values.copy()
    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    kernel = kernel / kernel.sum()
    return np.convolve(values, kernel, mode="same")


def sample_motion_scores(video_path: Path, fps: float, sample_fps: float) -> List[Dict[str, float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {video_path}")

    step = max(1, int(round(fps / sample_fps))) if fps > 0 else 5
    prev_small = None
    sampled: List[Dict[str, float]] = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if frame_idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.shape[1] > 160:
                gray = cv2.resize(gray, (160, int(gray.shape[0] * 160 / gray.shape[1])))
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            score = 0.0 if prev_small is None else float(np.mean(cv2.absdiff(gray, prev_small)))
            sampled.append(
                {
                    "frame_idx": frame_idx,
                    "time_sec": frame_idx / fps if fps > 0 else 0.0,
                    "score": score,
                }
            )
            prev_small = gray
        frame_idx += 1

    cap.release()
    if not sampled:
        raise SystemExit("视频中没有可分析的帧")

    smooth = smooth_scores(np.array([item["score"] for item in sampled], dtype=np.float32))
    for item, score in zip(sampled, smooth.tolist()):
        item["smooth_score"] = float(score)
    return sampled


def select_peak(sampled: Sequence[Dict[str, float]], peak_rank: int, sample_fps: float) -> Dict[str, float]:
    smooth = np.array([item["smooth_score"] for item in sampled], dtype=np.float32)
    mean = float(np.mean(smooth))
    std = float(np.std(smooth))
    threshold = mean + 0.85 * std
    min_gap_samples = max(1, int(round(0.8 * sample_fps)))

    candidates: List[Tuple[float, int]] = []
    for idx in range(1, len(sampled) - 1):
        current = sampled[idx]["smooth_score"]
        if (
            current >= threshold
            and current >= sampled[idx - 1]["smooth_score"]
            and current >= sampled[idx + 1]["smooth_score"]
        ):
            candidates.append((current, idx))

    candidates.sort(reverse=True)
    picked: List[Tuple[float, int]] = []
    used: List[int] = []
    for score, idx in candidates:
        if any(abs(idx - prev_idx) <= min_gap_samples for prev_idx in used):
            continue
        used.append(idx)
        picked.append((score, idx))

    if not picked:
        best_idx = int(np.argmax(smooth))
        return dict(sampled[best_idx])

    rank = clamp(float(peak_rank), 1.0, float(len(picked)))
    _, peak_idx = picked[int(rank) - 1]
    return dict(sampled[peak_idx])


def resolve_clip_bounds(
    duration_sec: float,
    peak_time_sec: float,
    clip_half_window: float,
    clip_start_sec: Optional[float],
    clip_end_sec: Optional[float],
) -> Tuple[float, float]:
    if clip_start_sec is not None and clip_end_sec is not None:
        start = clamp(clip_start_sec, 0.0, duration_sec)
        end = clamp(clip_end_sec, 0.0, duration_sec)
        if end <= start:
            raise SystemExit("--clip-end-sec 必须大于 --clip-start-sec")
        return start, end

    start = clamp(peak_time_sec - clip_half_window, 0.0, duration_sec)
    end = clamp(peak_time_sec + clip_half_window, 0.0, duration_sec)
    if end <= start:
        raise SystemExit("自动计算的击打时间窗无效，请手动传入 --clip-start-sec / --clip-end-sec")
    return start, end


def detect_contact_frame(
    video_path: Path,
    fps: float,
    start_sec: float,
    end_sec: float,
) -> Tuple[int, float, int, List[float]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {video_path}")

    start_frame = max(0, int(round(start_sec * fps))) if fps > 0 else 0
    end_frame = max(start_frame, int(round(end_sec * fps))) if fps > 0 else start_frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    prev_gray = None
    frame_offsets: List[int] = []
    scores: List[float] = []
    frame_offset = 0
    while start_frame + frame_offset <= end_frame:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] > 192:
            gray = cv2.resize(gray, (192, int(gray.shape[0] * 192 / gray.shape[1])))
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        score = 0.0 if prev_gray is None else float(np.mean(cv2.absdiff(gray, prev_gray)))
        frame_offsets.append(frame_offset)
        scores.append(score)
        prev_gray = gray
        frame_offset += 1

    cap.release()
    if not scores:
        raise SystemExit("未能在击打时间窗里读取到视频帧")

    smooth = smooth_scores(np.array(scores, dtype=np.float32))
    local_start = int(len(smooth) * 0.2)
    local_end = max(local_start + 1, int(len(smooth) * 0.8))
    if local_end - local_start < 3:
        local_start = 0
        local_end = len(smooth)
    contact_local_idx = int(np.argmax(smooth[local_start:local_end])) + local_start
    contact_global_frame = start_frame + frame_offsets[contact_local_idx]
    contact_time_sec = contact_global_frame / fps if fps > 0 else 0.0
    last_readable_frame = start_frame + frame_offsets[-1]
    return contact_global_frame, contact_time_sec, last_readable_frame, smooth.tolist()


def read_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {video_path}")
    ok = False
    frame = None
    for candidate_idx in range(frame_idx, max(-1, frame_idx - 4), -1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, candidate_idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            break
    cap.release()
    if not ok or frame is None:
        raise SystemExit(f"无法读取第 {frame_idx} 帧")
    return frame


def export_phase_frames(
    video_path: Path,
    output_dir: Path,
    fps: float,
    frame_count: int,
    clip_start_sec: float,
    clip_end_sec: float,
    last_readable_frame: int,
    contact_frame_idx: int,
    contact_time_sec: float,
) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clip_start_frame = max(0, int(round(clip_start_sec * fps))) if fps > 0 else 0
    clip_end_frame = min(frame_count - 1, int(round(clip_end_sec * fps))) if frame_count > 0 else clip_start_frame
    clip_end_frame = min(clip_end_frame, last_readable_frame)

    items: List[Dict[str, object]] = []
    for phase_code, phase_name, offset_sec in PHASE_SPECS:
        target_frame = contact_frame_idx + int(round(offset_sec * fps))
        target_frame = int(clamp(float(target_frame), float(clip_start_frame), float(clip_end_frame)))
        frame = read_frame(video_path, target_frame)
        output_path = output_dir / f"{phase_code}.jpg"
        cv2.imwrite(str(output_path), frame)
        items.append(
            {
                "phase_code": phase_code,
                "phase_name": phase_name,
                "frame_idx": target_frame,
                "video_time_sec": round(target_frame / fps if fps > 0 else 0.0, 3),
                "offset_from_contact_sec": round((target_frame - contact_frame_idx) / fps if fps > 0 else 0.0, 3),
                "path": str(output_path),
            }
        )

    for item in items:
        item["contact_time_sec"] = round(contact_time_sec, 3)
    return items


def create_sheet(output_dir: Path, items: Sequence[Dict[str, object]]) -> Path:
    from PIL import Image, ImageDraw, ImageOps

    thumb_w, thumb_h = 260, 462
    margin, label_h = 18, 48
    sheet = Image.new(
        "RGB",
        (len(items) * (thumb_w + margin) + margin, thumb_h + label_h + margin * 2),
        (245, 245, 245),
    )

    for idx, item in enumerate(items):
        path = Path(str(item["path"]))
        image = Image.open(path).convert("RGB")
        image = ImageOps.contain(image, (thumb_w, thumb_h))
        cell = Image.new("RGB", (thumb_w, thumb_h), "white")
        cell.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))

        x = margin + idx * (thumb_w + margin)
        y = margin
        sheet.paste(cell, (x, y))

        label = f"{item['phase_name']} {item['video_time_sec']}s"
        ImageDraw.Draw(sheet).text((x, y + thumb_h + 10), label, fill=(30, 30, 30))

    output_path = output_dir / "five_keyframes_sheet.jpg"
    sheet.save(output_path, quality=90)
    return output_path


def build_summary(
    video_path: Path,
    meta: Dict[str, float],
    clip_start_sec: float,
    clip_end_sec: float,
    motion_peak: Optional[Dict[str, float]],
    contact_frame_idx: int,
    contact_time_sec: float,
    items: Sequence[Dict[str, object]],
    sheet_path: Path,
) -> Dict[str, object]:
    return {
        "video_path": str(video_path),
        "fps": round(meta["fps"], 3),
        "frame_count": int(meta["frame_count"]),
        "duration_sec": round(meta["duration_sec"], 3),
        "clip_start_sec": round(clip_start_sec, 3),
        "clip_end_sec": round(clip_end_sec, 3),
        "motion_peak": motion_peak,
        "contact_frame_idx": int(contact_frame_idx),
        "contact_time_sec": round(contact_time_sec, 3),
        "sheet_path": str(sheet_path),
        "phases": list(items),
    }


def main() -> None:
    args = parse_args()
    video_path = Path(args.input).expanduser().resolve()
    if not video_path.exists():
        raise SystemExit(f"输入视频不存在: {video_path}")
    if (args.clip_start_sec is None) != (args.clip_end_sec is None):
        raise SystemExit("--clip-start-sec 和 --clip-end-sec 需要一起传入")

    meta = load_video_meta(video_path)
    if meta["frame_count"] <= 0 or meta["fps"] <= 0:
        raise SystemExit("视频帧数或 FPS 无效，无法分析")

    motion_peak: Optional[Dict[str, float]] = None
    if args.clip_start_sec is None or args.clip_end_sec is None:
        sampled = sample_motion_scores(video_path, meta["fps"], args.sample_fps)
        motion_peak = select_peak(sampled, args.peak_rank, args.sample_fps)

    peak_time_sec = motion_peak["time_sec"] if motion_peak else float(args.clip_start_sec or 0.0)
    clip_start_sec, clip_end_sec = resolve_clip_bounds(
        meta["duration_sec"],
        peak_time_sec,
        args.clip_half_window,
        args.clip_start_sec,
        args.clip_end_sec,
    )

    contact_frame_idx, contact_time_sec, last_readable_frame, _ = detect_contact_frame(
        video_path,
        meta["fps"],
        clip_start_sec,
        clip_end_sec,
    )

    output_dir = output_dir_for(video_path, args.output_dir)
    items = export_phase_frames(
        video_path,
        output_dir,
        meta["fps"],
        int(meta["frame_count"]),
        clip_start_sec,
        clip_end_sec,
        last_readable_frame,
        contact_frame_idx,
        contact_time_sec,
    )
    sheet_path = create_sheet(output_dir, items)

    summary = build_summary(
        video_path,
        meta,
        clip_start_sec,
        clip_end_sec,
        motion_peak,
        contact_frame_idx,
        contact_time_sec,
        items,
        sheet_path,
    )
    summary_path = output_dir / "five_keyframes.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"已输出到: {output_dir}")


if __name__ == "__main__":
    main()
