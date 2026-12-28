from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2

from tennis_coach.kimi_client import (
    DEFAULT_HTTP_TIMEOUT_SEC,
    DEFAULT_LLM_TEMPERATURE,
    MAX_INLINE_VIDEO_BYTES,
    _thinking_extra_body,
    build_client,
    encode_video_as_data_url,
    normalize_provider,
    parse_json_from_text,
    resolve_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use a video-level VLM flow to locate the tennis contact frame."
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--provider", default="", help="LLM provider, e.g. moonshot/dashscope/token_plan.")
    parser.add_argument("--model", default="", help="Model name. Use provider default when omitted.")
    parser.add_argument("--api-key", default="", help="Optional API key override.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Optional clip start time in seconds.")
    parser.add_argument("--end-sec", type=float, default=0.0, help="Optional clip end time in seconds.")
    parser.add_argument(
        "--output-dir",
        default="",
        help="Optional output directory. Defaults to <video>_video_vlm_contact.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_LLM_TEMPERATURE,
        help="Sampling temperature passed to the multimodal model.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT_SEC,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--export-frame",
        action="store_true",
        help="Export the predicted contact frame as a JPEG image.",
    )
    return parser.parse_args()


def require_file(path_str: str, label: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def load_video_meta(video_path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()
    duration_sec = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def trim_video_segment(
    src_path: Path,
    dst_path: Path,
    *,
    start_sec: float,
    end_sec: float,
) -> Path:
    if end_sec <= start_sec:
        raise ValueError("end-sec must be greater than start-sec")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    duration = end_sec - start_sec
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(src_path),
        "-t",
        f"{duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dst_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    if result.returncode != 0 or not dst_path.exists():
        raise RuntimeError(f"ffmpeg trim failed: {result.stderr.strip() or result.stdout.strip()}")
    return dst_path


def build_contact_prompt(video_duration_sec: float) -> str:
    return f"""
You are a tennis contact locator.
You are given ONE short tennis video clip. Judge the racket-ball contact timing directly from the video itself.

Rules:
1. Return the single best contact moment for the main visible swing in this clip.
2. The target is the ball-racket meeting moment, or the nearest visible swing-contact moment when the ball is blurred or invisible.
3. Prefer the lowest, most forward racket position near the strike zone rather than a later follow-through moment.
4. Do not return backswing or follow-through unless the true contact is impossible to see.
5. Output strict JSON only.

Video duration reference:
{video_duration_sec:.3f}

JSON schema:
{{
  "contact_time_sec": 1.467,
  "confidence": 0.85,
  "reason": "short reason"
}}
""".strip()


def call_video_vlm(
    *,
    video_path: Path,
    provider: str | None,
    model: str | None,
    api_key: str | None,
    temperature: float,
    timeout_sec: float,
) -> dict[str, Any]:
    current_provider = normalize_provider(provider)
    resolved_model = resolve_model(model, current_provider)
    client = build_client(api_key=api_key or None, provider=current_provider)
    meta = load_video_meta(video_path)
    file_size = video_path.stat().st_size if video_path.exists() else 0
    if file_size <= 0:
        raise RuntimeError(f"Video file is empty: {video_path}")
    if file_size > MAX_INLINE_VIDEO_BYTES:
        raise RuntimeError(
            f"Video is too large for direct inline upload ({file_size} bytes). "
            f"Please trim it with --start-sec/--end-sec first."
        )

    prompt = build_contact_prompt(float(meta["duration_sec"]))
    messages = [
        {"role": "system", "content": "You must output valid JSON only."},
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": encode_video_as_data_url(video_path)}},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    extra_body = _thinking_extra_body(current_provider)
    content = ""
    parsed: dict[str, Any] | None = None
    for _ in range(2):
        completion = client.chat.completions.create(
            model=resolved_model,
            extra_body=extra_body,
            temperature=temperature,
            timeout=timeout_sec,
            messages=messages,
        )
        content = completion.choices[0].message.content or ""
        parsed = parse_json_from_text(content)
        if isinstance(parsed, dict) and parsed.get("contact_time_sec") is not None:
            break

    if not isinstance(parsed, dict) or parsed.get("contact_time_sec") is None:
        raise RuntimeError(f"Model response is not valid JSON: {content[:500]}")

    contact_time_sec = float(parsed["contact_time_sec"])
    confidence = float(parsed.get("confidence", 0.0) or 0.0)
    reason = str(parsed.get("reason", "")).strip()
    fps = float(meta["fps"] or 0.0)
    frame_count = int(meta["frame_count"] or 0)
    if fps <= 0.0 or frame_count <= 0:
        raise RuntimeError(f"Invalid video metadata: {video_path}")

    clamped_time_sec = max(0.0, min(contact_time_sec, float(meta["duration_sec"])))
    contact_frame_index = max(0, min(int(round(clamped_time_sec * fps)), frame_count - 1))
    snapped_time_sec = contact_frame_index / fps

    return {
        "provider": current_provider,
        "model": resolved_model,
        "video_path": str(video_path),
        "video_duration_sec": round(float(meta["duration_sec"]), 3),
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "width": int(meta["width"]),
        "height": int(meta["height"]),
        "contact_time_sec": round(contact_time_sec, 3),
        "contact_time_sec_snapped": round(snapped_time_sec, 3),
        "contact_frame_index_0based": int(contact_frame_index),
        "contact_frame_number_1based": int(contact_frame_index + 1),
        "confidence": round(confidence, 4),
        "reason": reason,
        "raw_response": content,
    }


def export_frame(video_path: Path, frame_index: int, output_path: Path) -> None:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video for frame export: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), frame):
        raise RuntimeError(f"Failed to write frame image: {output_path}")


def main() -> None:
    args = parse_args()
    original_video_path = require_file(args.video, "input video")
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else original_video_path.parent / f"{original_video_path.stem}_video_vlm_contact"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    start_sec = max(0.0, float(args.start_sec or 0.0))
    end_sec = float(args.end_sec or 0.0)
    analyzed_video_path = original_video_path
    clip_offset_sec = 0.0

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if end_sec > start_sec:
            temp_dir = tempfile.TemporaryDirectory(prefix="video_vlm_contact_")
            analyzed_video_path = trim_video_segment(
                original_video_path,
                Path(temp_dir.name) / f"{original_video_path.stem}_clip.mp4",
                start_sec=start_sec,
                end_sec=end_sec,
            )
            clip_offset_sec = start_sec

        result = call_video_vlm(
            video_path=analyzed_video_path,
            provider=args.provider or None,
            model=args.model or None,
            api_key=args.api_key or None,
            temperature=float(args.temperature),
            timeout_sec=float(args.timeout_sec),
        )
        original_meta = load_video_meta(original_video_path)
        abs_time_sec = clip_offset_sec + float(result["contact_time_sec_snapped"])
        abs_fps = float(original_meta["fps"] or 0.0)
        abs_frame_count = int(original_meta["frame_count"] or 0)
        if abs_fps <= 0.0 or abs_frame_count <= 0:
            raise RuntimeError(f"Invalid original video metadata: {original_video_path}")
        abs_frame_idx = max(0, min(int(round(abs_time_sec * abs_fps)), abs_frame_count - 1))

        result["original_video_path"] = str(original_video_path)
        result["analyzed_video_path"] = str(analyzed_video_path)
        result["clip_offset_sec"] = round(clip_offset_sec, 3)
        result["absolute_contact_time_sec"] = round(abs_frame_idx / abs_fps, 3)
        result["absolute_contact_frame_index_0based"] = abs_frame_idx
        result["absolute_contact_frame_number_1based"] = abs_frame_idx + 1

        result_path = output_dir / "video_vlm_contact_result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.export_frame:
            export_frame(
                original_video_path,
                int(result["absolute_contact_frame_index_0based"]),
                output_dir / "predicted_contact_frame.jpg",
            )

        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"\nSaved result to: {result_path}")
        if args.export_frame:
            print(f"Saved frame to: {output_dir / 'predicted_contact_frame.jpg'}")
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
