from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from extract_five_keyframes import (
    PHASE_SPECS,
    detect_contact_frame,
    load_video_meta,
    resolve_clip_bounds,
    sample_motion_scores,
    select_peak,
)
from tennis_coach.kimi_client import (
    DEFAULT_LLM_TEMPERATURE,
    build_client,
    build_video_content_items,
    classify_tennis_video,
    get_video_duration_sec,
    normalize_provider,
    parse_json_from_text,
    resolve_model,
)
from tennis_coach.logging_utils import ensure_logging_configured, get_app_logger

ensure_logging_configured(os.getenv("TENNIS_LOG_LEVEL", "INFO"))
agent_logger = get_app_logger("tennis_video_agent")

KEYFRAME_PHASE_DEFS = [
    {"phase_code": code, "phase_name": name, "fallback_offset_sec": offset}
    for code, name, offset in PHASE_SPECS
]

ALLOWED_STROKE_TYPES = {
    "serve",
    "forehand",
    "backhand",
    "volley",
    "smash",
    "slice",
    "lob",
    "return",
    "unknown",
}


@dataclass
class TennisVideoAgent:
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    export_clips: bool = True
    max_analyze_duration_sec: float = 5.0
    min_segment_duration_sec: float = 1.8
    padding_before_hit_sec: float = 1.2
    padding_after_hit_sec: float = 2.0
    extract_llm_keyframes: bool = True

    def analyze(self, video_path: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
        start_ts = time.perf_counter()
        resolved_video_path = Path(video_path).expanduser().resolve()
        if not resolved_video_path.exists():
            raise FileNotFoundError(f"输入视频不存在: {resolved_video_path}")

        duration_sec = round(get_video_duration_sec(resolved_video_path), 3)

        target_output_dir: Path | None = None
        if output_dir is not None:
            target_output_dir = Path(output_dir).expanduser().resolve()
            target_output_dir.mkdir(parents=True, exist_ok=True)

        analyzed_video_path = resolved_video_path
        sampled_video_path = ""
        if self.max_analyze_duration_sec > 0.0:
            sample_output_dir = target_output_dir or resolved_video_path.parent
            sample_tag = str(self.max_analyze_duration_sec).rstrip("0").rstrip(".").replace(".", "_")
            sample_output_path = sample_output_dir / f"{resolved_video_path.stem}_sampled_first_{sample_tag}s.mp4"
            analyzed_video_path = sample_video_segment(
                resolved_video_path,
                sample_output_path,
                max_duration_sec=self.max_analyze_duration_sec,
            )
            if analyzed_video_path != resolved_video_path:
                sampled_video_path = str(analyzed_video_path)

        analyzed_duration_sec = round(get_video_duration_sec(analyzed_video_path), 3)
        classification = classify_tennis_video(
            video_path=analyzed_video_path,
            model=self.model,
            provider=self.provider,
            api_key=self.api_key,
        )
        result: dict[str, Any] = {
            "video_path": str(resolved_video_path),
            "video_duration_sec": duration_sec,
            "analyzed_video_path": str(analyzed_video_path),
            "analyzed_video_duration_sec": analyzed_duration_sec,
            "sampled_video_path": sampled_video_path,
            "segmentation_video_path": str(analyzed_video_path),
            "provider": normalize_provider(self.provider),
            "model": resolve_model(self.model, self.provider),
            "classification": classification,
            "is_tennis_video": bool(classification.get("is_tennis_video")),
            "stroke_style": classification.get("stroke_style") or "unknown",
            "stroke_style_label": classification.get("stroke_style_label") or "未知",
            "reason": classification.get("reason") or "",
            "segments": [],
            "clips": [],
            "clips_dir": "",
            "raw_segmentation_response": "",
            "llm_keyframes": [],
            "llm_keyframes_dir": "",
        }

        if not result["is_tennis_video"]:
            result["elapsed_ms"] = round((time.perf_counter() - start_ts) * 1000, 1)
            if target_output_dir is not None:
                self._write_result_json(result, target_output_dir)
            return result

        segmentation = segment_tennis_shots(
            video_path=analyzed_video_path,
            model=self.model,
            provider=self.provider,
            api_key=self.api_key,
            min_segment_duration_sec=self.min_segment_duration_sec,
            padding_before_hit_sec=self.padding_before_hit_sec,
            padding_after_hit_sec=self.padding_after_hit_sec,
        )
        result["raw_segmentation_response"] = segmentation["raw_response"]
        result["segments"] = segmentation["segments"]
        result["segmentation_reason"] = segmentation["reason"]
        result["summary"] = segmentation["summary"]

        needs_clips = bool(result["segments"]) and (self.export_clips or self.extract_llm_keyframes)
        if needs_clips:
            clips_dir = (
                (target_output_dir / "clips")
                if target_output_dir is not None
                else analyzed_video_path.parent / f"{analyzed_video_path.stem}_clips"
            )
            result["clips"] = export_segments_to_clips(
                analyzed_video_path,
                result["segments"],
                clips_dir,
            )
            result["clips_dir"] = str(clips_dir)
            for segment, clip_info in zip(result["segments"], result["clips"]):
                segment["clip_path"] = clip_info["clip_path"]

        if self.extract_llm_keyframes and result["segments"]:
            keyframes_dir = (
                (target_output_dir / "llm_keyframes")
                if target_output_dir is not None
                else analyzed_video_path.parent / f"{analyzed_video_path.stem}_llm_keyframes"
            )
            keyframe_results = extract_keyframes_for_segments_with_llm(
                result["segments"],
                analyzed_video_path=analyzed_video_path,
                output_dir=keyframes_dir,
                stroke_style_label=result["stroke_style_label"],
                model=self.model,
                provider=self.provider,
                api_key=self.api_key,
            )
            result["llm_keyframes"] = keyframe_results
            result["llm_keyframes_dir"] = str(keyframes_dir)
            for segment in result["segments"]:
                matched = next((item for item in keyframe_results if item["segment_id"] == segment["segment_id"]), None)
                if matched:
                    segment["keyframes"] = matched.get("keyframes", [])
                    segment["keyframes_dir"] = matched.get("output_dir", "")
                    segment["raw_keyframe_response"] = matched.get("raw_response", "")

        result["elapsed_ms"] = round((time.perf_counter() - start_ts) * 1000, 1)
        if target_output_dir is not None:
            self._write_result_json(result, target_output_dir)
        return result

    @staticmethod
    def _write_result_json(result: dict[str, Any], output_dir: Path) -> None:
        output_path = output_dir / "tennis_video_agent_result.json"
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def sample_video_segment(
    video_path: Path,
    output_path: Path,
    *,
    max_duration_sec: float,
) -> Path:
    duration_sec = get_video_duration_sec(video_path)
    if duration_sec <= 0.0 or duration_sec <= max_duration_sec:
        return video_path

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"视频尺寸无效，无法采样前 {max_duration_sec:.1f} 秒: {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"无法创建采样视频: {output_path}")

    max_frames = max(1, int(math.ceil(max_duration_sec * fps)))
    written_frames = 0
    t0 = time.perf_counter()
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while written_frames < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            writer.write(frame)
            written_frames += 1
    finally:
        writer.release()
        capture.release()

    if written_frames == 0:
        raise RuntimeError(f"未能从视频中写出前 {max_duration_sec:.1f} 秒采样片段: {video_path}")

    agent_logger.info(
        "[video_sampled] src=%s dst=%s requested_sec=%.2f written_frames=%s elapsed_ms=%.0fms",
        video_path.name,
        output_path.name,
        max_duration_sec,
        written_frames,
        (time.perf_counter() - t0) * 1000,
    )
    return output_path


def build_segmentation_prompt(video_duration_sec: float) -> str:
    return f"""
You are a tennis video temporal segmentation assistant.
Your job is to detect hit timestamps in a tennis video.

Important rules:
1. Output one hit point per single tennis hit or complete swing attempt.
2. hit_time_sec should be the ball-contact moment, or the nearest visible swing-contact moment when the ball is unclear.
3. Hit points must be ordered by time.
4. If the video shows rallies or repeated feeds, output one hit point for each hit in chronological order.
5. If a stroke type is unclear, use "unknown".
6. Return at most 8 hit points.
7. Return strict JSON only. The "reason" field must be a short sentence in Simplified Chinese.

Stroke type enum:
["serve", "forehand", "backhand", "volley", "smash", "slice", "lob", "return", "unknown"]

Video duration reference:
{video_duration_sec:.3f}

JSON schema:
{{
  "reason": "short reason in Simplified Chinese",
  "hit_points": [
    {{
      "hit_time_sec": 1.88,
      "stroke_type": "forehand",
      "confidence": 0.92
    }}
  ]
}}
""".strip()


def segment_tennis_shots(
    *,
    video_path: Path,
    model: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    min_segment_duration_sec: float = 0.8,
    padding_before_hit_sec: float = 0.6,
    padding_after_hit_sec: float = 0.8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    meta = load_video_meta(video_path)
    duration_sec = float(meta["duration_sec"])
    if duration_sec <= 0.0 or meta["fps"] <= 0.0 or meta["frame_count"] <= 0:
        raise RuntimeError(f"视频元信息无效，无法做动作切分: {video_path}")

    sampled = sample_motion_scores(video_path, float(meta["fps"]), sample_fps=4.0)
    motion_peak = select_peak(sampled, peak_rank=1, sample_fps=4.0)
    clip_start_sec, clip_end_sec = estimate_action_window_from_motion(
        sampled,
        motion_peak,
        duration_sec=duration_sec,
        min_segment_duration_sec=min_segment_duration_sec,
        padding_before_hit_sec=padding_before_hit_sec,
        padding_after_hit_sec=padding_after_hit_sec,
    )
    contact_frame_idx, contact_time_sec, _, _ = detect_contact_frame(
        video_path,
        float(meta["fps"]),
        clip_start_sec,
        clip_end_sec,
    )
    peak_time_sec = float(motion_peak["time_sec"])
    if contact_time_sec < peak_time_sec - 0.35 or contact_time_sec > clip_end_sec:
        contact_time_sec = peak_time_sec
        contact_frame_idx = int(round(peak_time_sec * float(meta["fps"])))

    payload = {
        "reason": "已通过本地运动峰值检测定位一次完整击球动作",
        "hit_points": [
            {
                "hit_time_sec": round(contact_time_sec, 3),
                "stroke_type": "unknown",
                "confidence": 0.9,
            }
        ],
    }
    normalized = normalize_segmentation_payload(
        payload,
        duration_sec=duration_sec,
        min_segment_duration_sec=min_segment_duration_sec,
        padding_before_hit_sec=padding_before_hit_sec,
        padding_after_hit_sec=padding_after_hit_sec,
    )
    if normalized["segments"]:
        normalized["segments"][0]["start_time_sec"] = round(clip_start_sec, 3)
        normalized["segments"][0]["hit_time_sec"] = round(contact_time_sec, 3)
        normalized["segments"][0]["end_time_sec"] = round(clip_end_sec, 3)
        normalized["segments"][0]["duration_sec"] = round(clip_end_sec - clip_start_sec, 3)
        normalized["segments"][0]["contact_frame_idx"] = int(contact_frame_idx)
        normalized["segments"][0]["motion_peak_time_sec"] = round(float(motion_peak["time_sec"]), 3)
        normalized["segments"][0]["motion_peak_score"] = round(float(motion_peak["smooth_score"]), 4)

    normalized["summary"]["segment_strategy"] = "local_motion_window"
    normalized["summary"]["motion_peak_time_sec"] = round(float(motion_peak["time_sec"]), 3)
    normalized["summary"]["contact_time_sec"] = round(contact_time_sec, 3)
    agent_logger.info(
        "[local_segment_result] segments=%s motion_peak=%.3fs contact_time=%.3fs total_ms=%.0fms path=%s",
        len(normalized["segments"]),
        float(motion_peak["time_sec"]),
        contact_time_sec,
        (time.perf_counter() - t0) * 1000,
        video_path.name,
    )
    return {
        "reason": normalized["reason"],
        "segments": normalized["segments"],
        "summary": normalized["summary"],
        "raw_response": json.dumps(payload, ensure_ascii=False, indent=2),
    }


def estimate_action_window_from_motion(
    sampled: list[dict[str, float]],
    motion_peak: dict[str, float],
    *,
    duration_sec: float,
    min_segment_duration_sec: float,
    padding_before_hit_sec: float,
    padding_after_hit_sec: float,
) -> tuple[float, float]:
    if not sampled:
        peak_time_sec = float(motion_peak["time_sec"])
        return resolve_clip_bounds(
            duration_sec,
            peak_time_sec,
            max(padding_before_hit_sec, padding_after_hit_sec),
            None,
            None,
        )

    scores = np.array([float(item.get("smooth_score", item.get("score", 0.0))) for item in sampled], dtype=np.float32)
    times = [float(item["time_sec"]) for item in sampled]
    peak_time_sec = float(motion_peak["time_sec"])
    peak_idx = min(range(len(sampled)), key=lambda idx: abs(times[idx] - peak_time_sec))
    peak_score = float(scores[peak_idx])

    baseline = float(np.percentile(scores, 35))
    threshold = baseline + max(0.15 * max(peak_score - baseline, 0.0), 0.10)

    left_idx = peak_idx
    quiet_count = 0
    for idx in range(peak_idx - 1, -1, -1):
        if float(scores[idx]) <= threshold:
            quiet_count += 1
        else:
            quiet_count = 0
        left_idx = idx
        if quiet_count >= 2:
            break

    right_idx = peak_idx
    quiet_count = 0
    for idx in range(peak_idx + 1, len(sampled)):
        if float(scores[idx]) <= threshold:
            quiet_count += 1
        else:
            quiet_count = 0
        right_idx = idx
        if quiet_count >= 3:
            break

    dynamic_start = max(0.0, times[left_idx] - 0.35)
    dynamic_end = min(duration_sec, times[right_idx] + 0.9)

    start_sec = min(dynamic_start, max(0.0, peak_time_sec - padding_before_hit_sec))
    end_sec = max(dynamic_end, min(duration_sec, peak_time_sec + padding_after_hit_sec))

    if end_sec - start_sec < min_segment_duration_sec:
        expand = (min_segment_duration_sec - (end_sec - start_sec)) / 2.0
        start_sec = max(0.0, start_sec - expand)
        end_sec = min(duration_sec, end_sec + expand)

    if end_sec <= start_sec:
        end_sec = min(duration_sec, start_sec + min_segment_duration_sec)

    return round(start_sec, 3), round(end_sec, 3)


def normalize_segmentation_payload(
    payload: dict[str, Any],
    *,
    duration_sec: float,
    min_segment_duration_sec: float,
    padding_before_hit_sec: float,
    padding_after_hit_sec: float,
) -> dict[str, Any]:
    hit_points = collect_hit_points(payload)
    non_overlapping = build_segments_from_hit_points(
        hit_points,
        duration_sec=duration_sec,
        min_segment_duration_sec=min_segment_duration_sec,
        padding_before_hit_sec=padding_before_hit_sec,
        padding_after_hit_sec=padding_after_hit_sec,
    )

    summary = {
        "total_hits": len(non_overlapping),
        "video_duration_sec": round(duration_sec, 3),
        "segment_strategy": "full_action_window",
    }
    return {
        "reason": str(payload.get("reason") or "已完成逐次击球切分").strip(),
        "segments": non_overlapping,
        "summary": summary,
    }


def collect_hit_points(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_hit_points = payload.get("hit_points")
    if isinstance(raw_hit_points, list):
        points: list[dict[str, Any]] = []
        for item in raw_hit_points:
            if isinstance(item, dict):
                points.append(item)
            else:
                hit_time = _safe_float(item)
                if hit_time is not None:
                    points.append({"hit_time_sec": hit_time})
        return points

    # Backward compatibility: still accept older "segments" payloads.
    raw_segments = payload.get("segments")
    if isinstance(raw_segments, list):
        return [item for item in raw_segments if isinstance(item, dict)]

    return []


def build_segments_from_hit_points(
    hit_points: list[dict[str, Any]],
    *,
    duration_sec: float,
    min_segment_duration_sec: float,
    padding_before_hit_sec: float,
    padding_after_hit_sec: float,
) -> list[dict[str, Any]]:
    normalized_points: list[dict[str, Any]] = []
    for index, item in enumerate(hit_points, start=1):
        normalized = normalize_hit_point(item, index=index, duration_sec=duration_sec)
        if normalized is not None:
            normalized_points.append(normalized)

    normalized_points.sort(key=lambda item: item["hit_time_sec"])
    deduped_points: list[dict[str, Any]] = []
    for item in normalized_points:
        if deduped_points and abs(item["hit_time_sec"] - deduped_points[-1]["hit_time_sec"]) < 0.12:
            if item["confidence"] > deduped_points[-1]["confidence"]:
                deduped_points[-1] = item
            continue
        deduped_points.append(item)

    segments: list[dict[str, Any]] = []
    for index, point in enumerate(deduped_points, start=1):
        hit_time = point["hit_time_sec"]
        prev_hit = deduped_points[index - 2]["hit_time_sec"] if index > 1 else None
        next_hit = deduped_points[index]["hit_time_sec"] if index < len(deduped_points) else None

        start_time = max(0.0, hit_time - padding_before_hit_sec)
        end_time = hit_time + padding_after_hit_sec

        if prev_hit is not None:
            previous_midpoint = (prev_hit + hit_time) / 2.0
            start_time = max(start_time, previous_midpoint)
        if next_hit is not None:
            next_midpoint = (hit_time + next_hit) / 2.0
            end_time = min(end_time, next_midpoint)
        if duration_sec > 0.0:
            end_time = min(end_time, duration_sec)

        if end_time - start_time < min_segment_duration_sec:
            missing = min_segment_duration_sec - (end_time - start_time)
            start_time = max(0.0, start_time - missing / 2.0)
            end_time = end_time + missing / 2.0
            if prev_hit is not None:
                start_time = max(start_time, (prev_hit + hit_time) / 2.0)
            if next_hit is not None:
                end_time = min(end_time, (hit_time + next_hit) / 2.0)
            if duration_sec > 0.0:
                end_time = min(end_time, duration_sec)
                start_time = min(start_time, end_time)

        start_time = min(start_time, hit_time)
        end_time = max(end_time, hit_time)
        if end_time - start_time <= 0.0:
            continue

        segments.append(
            {
                "segment_id": index,
                "segment_type": "full_action",
                "start_time_sec": round(start_time, 3),
                "hit_time_sec": round(hit_time, 3),
                "end_time_sec": round(end_time, 3),
                "duration_sec": round(end_time - start_time, 3),
                "stroke_type": point["stroke_type"],
                "confidence": point["confidence"],
            }
        )
    return segments


def normalize_hit_point(
    item: dict[str, Any],
    *,
    index: int,
    duration_sec: float,
) -> dict[str, Any] | None:
    hit_time = _safe_float(item.get("hit_time_sec"), _safe_float(item.get("contact_time_sec")))

    if hit_time is None:
        return None

    if duration_sec > 0.0:
        hit_time = min(max(hit_time, 0.0), duration_sec)

    confidence = _normalize_confidence(item.get("confidence"))
    stroke_type = str(item.get("stroke_type") or "unknown").strip().lower()
    if stroke_type not in ALLOWED_STROKE_TYPES:
        stroke_type = "unknown"

    return {
        "segment_id": index,
        "hit_time_sec": round(hit_time, 3),
        "stroke_type": stroke_type,
        "confidence": confidence,
    }


def build_llm_keyframe_prompt(
    *,
    video_duration_sec: float,
    stroke_style_label: str,
    hit_time_sec: float | None,
) -> str:
    hit_hint = (
        f"已知这段动作的参考触球时刻约为 {hit_time_sec:.3f}s，请在此附近定位真正的触球关键帧。"
        if hit_time_sec is not None
        else "如果能观察到触球，请尽量准确给出触球关键帧。"
    )
    return f"""
你是网球动作关键帧抽取助手。
请针对这段已经切好的完整击球视频，抽取 5 张最有代表性的关键帧，覆盖完整动作过程。

动作类型参考：{stroke_style_label}
视频时长参考：{video_duration_sec:.3f} 秒
{hit_hint}

请按时间顺序输出以下 5 个阶段，每个阶段只保留 1 张最合适的关键帧：
1. 01_yinpai: 引拍关键帧
2. 02_qianhui: 前挥关键帧
3. 03_chuqiu: 触球关键帧
4. 04_suihui: 随挥关键帧
5. 05_huanyuan: 还原关键帧

规则：
1. timestamp_sec 必须落在视频时间范围内。
2. 5 个关键帧必须按时间递增。
3. 如果某个阶段不够清晰，也要给出最接近该阶段的时间点，不要缺项。
4. 只输出严格 JSON，不要输出 markdown。
5. reason 字段使用简体中文短句。

JSON schema:
{{
  "reason": "简短说明",
  "keyframes": [
    {{
      "phase_code": "01_yinpai",
      "phase_name": "引拍关键帧",
      "timestamp_sec": 0.82,
      "confidence": 0.90
    }}
  ]
}}
""".strip()


def extract_keyframes_for_segments_with_llm(
    segments: list[dict[str, Any]],
    *,
    analyzed_video_path: Path,
    output_dir: Path,
    stroke_style_label: str,
    model: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for segment in segments:
        segment_id = int(segment["segment_id"])
        segment_output_dir = output_dir / f"segment_{segment_id:02d}"
        clip_path = Path(str(segment.get("clip_path") or ""))
        if not clip_path.exists():
            agent_logger.warning(
                "[llm_keyframes_skip] segment_id=%s reason=no_clip path=%s",
                segment_id,
                analyzed_video_path.name,
            )
            continue
        try:
            keyframe_result = extract_llm_keyframes_for_clip(
                clip_path,
                output_dir=segment_output_dir,
                stroke_style_label=stroke_style_label,
                hit_time_sec=_relative_hit_time_for_clip(segment),
                model=model,
                provider=provider,
                api_key=api_key,
            )
        except Exception as exc:
            agent_logger.warning(
                "[llm_keyframes_error] segment_id=%s error_type=%s error=%s",
                segment_id,
                exc.__class__.__name__,
                str(exc)[:200],
            )
            results.append(
                {
                    "segment_id": segment_id,
                    "clip_path": str(clip_path),
                    "output_dir": str(segment_output_dir),
                    "error": str(exc),
                    "keyframes": [],
                    "raw_response": "",
                }
            )
            continue

        keyframe_result["segment_id"] = segment_id
        keyframe_result["clip_path"] = str(clip_path)
        results.append(keyframe_result)
    return results


def extract_llm_keyframes_for_clip(
    video_path: Path,
    *,
    output_dir: Path,
    stroke_style_label: str,
    hit_time_sec: float | None,
    model: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    current_provider = normalize_provider(provider)
    resolved_model = resolve_model(model, current_provider)
    client = build_client(api_key, current_provider)
    duration_sec = round(get_video_duration_sec(video_path), 3)
    prompt = build_llm_keyframe_prompt(
        video_duration_sec=duration_sec,
        stroke_style_label=stroke_style_label,
        hit_time_sec=hit_time_sec,
    )
    visual_content = build_video_content_items(
        video_path,
        label="完整动作切分视频",
        provider=current_provider,
    )
    visual_mode = "frames" if any(item.get("type") == "image_url" for item in visual_content) else "video_inline"
    agent_logger.info(
        "[llm_keyframes_start] provider=%s model=%s visual_mode=%s path=%s",
        current_provider,
        resolved_model,
        visual_mode,
        video_path.name,
    )
    completion = client.chat.completions.create(
        model=resolved_model,
        temperature=DEFAULT_LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": "You are a strict tennis keyframe extractor that must output valid JSON only."},
            {
                "role": "user",
                "content": [
                    *visual_content,
                    {"type": "text", "text": prompt},
                ],
            },
        ],
    )
    content = completion.choices[0].message.content or ""
    parsed = parse_json_from_text(content)
    normalized = normalize_llm_keyframe_payload(
        parsed or {},
        duration_sec=duration_sec,
        hit_time_sec=hit_time_sec,
    )
    exported_keyframes = export_llm_keyframes_to_images(
        video_path,
        normalized["keyframes"],
        output_dir=output_dir,
    )
    summary = {
        "video_path": str(video_path),
        "video_duration_sec": duration_sec,
        "reason": normalized["reason"],
        "provider": current_provider,
        "model": resolved_model,
        "keyframes": exported_keyframes,
        "raw_response": content,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    (output_dir / "llm_keyframes.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "llm_keyframes_raw_response.txt").write_text(content, encoding="utf-8")
    agent_logger.info(
        "[llm_keyframes_result] path=%s keyframes=%s total_ms=%.0fms",
        video_path.name,
        len(exported_keyframes),
        (time.perf_counter() - t0) * 1000,
    )
    return {
        "output_dir": str(output_dir),
        "reason": normalized["reason"],
        "keyframes": exported_keyframes,
        "raw_response": content,
    }


def normalize_llm_keyframe_payload(
    payload: dict[str, Any],
    *,
    duration_sec: float,
    hit_time_sec: float | None,
) -> dict[str, Any]:
    raw_items = payload.get("keyframes")
    items_by_phase: dict[str, dict[str, Any]] = {}
    if isinstance(raw_items, list):
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            phase_code = normalize_keyframe_phase_code(item.get("phase_code"), item.get("phase_name"))
            if not phase_code:
                continue
            items_by_phase[phase_code] = item

    normalized_items: list[dict[str, Any]] = []
    previous_time = 0.0
    for phase_def in KEYFRAME_PHASE_DEFS:
        phase_code = str(phase_def["phase_code"])
        raw_item = items_by_phase.get(phase_code, {})
        fallback_time = resolve_fallback_keyframe_time(
            duration_sec=duration_sec,
            hit_time_sec=hit_time_sec,
            fallback_offset_sec=float(phase_def["fallback_offset_sec"]),
        )
        timestamp_sec = _safe_float(raw_item.get("timestamp_sec"), fallback_time)
        if timestamp_sec is None:
            timestamp_sec = fallback_time
        timestamp_sec = min(max(timestamp_sec, 0.0), duration_sec if duration_sec > 0 else timestamp_sec)
        timestamp_sec = max(timestamp_sec, previous_time)
        previous_time = timestamp_sec
        normalized_items.append(
            {
                "phase_code": phase_code,
                "phase_name": str(phase_def["phase_name"]),
                "timestamp_sec": round(timestamp_sec, 3),
                "confidence": _normalize_confidence(raw_item.get("confidence")),
                "source": "llm" if raw_item else "fallback",
            }
        )

    return {
        "reason": str(payload.get("reason") or "已完成大模型关键帧抽取").strip(),
        "keyframes": normalized_items,
    }


def normalize_keyframe_phase_code(phase_code: Any, phase_name: Any) -> str | None:
    text = f"{phase_code or ''} {phase_name or ''}".strip().lower()
    alias_map = {
        "01_yinpai": "01_yinpai",
        "引拍": "01_yinpai",
        "引拍关键帧": "01_yinpai",
        "02_qianhui": "02_qianhui",
        "前挥": "02_qianhui",
        "前挥关键帧": "02_qianhui",
        "03_chuqiu": "03_chuqiu",
        "触球": "03_chuqiu",
        "触球关键帧": "03_chuqiu",
        "04_suihui": "04_suihui",
        "随挥": "04_suihui",
        "随挥关键帧": "04_suihui",
        "05_huanyuan": "05_huanyuan",
        "还原": "05_huanyuan",
        "还原关键帧": "05_huanyuan",
    }
    for alias, normalized in alias_map.items():
        if alias.lower() in text:
            return normalized
    return None


def resolve_fallback_keyframe_time(
    *,
    duration_sec: float,
    hit_time_sec: float | None,
    fallback_offset_sec: float,
) -> float:
    if hit_time_sec is None:
        center = duration_sec / 2.0 if duration_sec > 0 else 0.0
        return round(min(max(center + fallback_offset_sec, 0.0), duration_sec if duration_sec > 0 else center), 3)
    return round(min(max(hit_time_sec + fallback_offset_sec, 0.0), duration_sec if duration_sec > 0 else hit_time_sec), 3)


def export_llm_keyframes_to_images(
    video_path: Path,
    keyframes: list[dict[str, Any]],
    *,
    output_dir: Path,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = load_video_meta(video_path)
    fps = float(meta["fps"])
    frame_count = int(meta["frame_count"])
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开关键帧源视频: {video_path}")

    exported: list[dict[str, Any]] = []
    try:
        for keyframe in keyframes:
            timestamp_sec = float(keyframe["timestamp_sec"])
            frame_idx = int(round(timestamp_sec * fps)) if fps > 0 else 0
            if frame_count > 0:
                frame_idx = min(max(frame_idx, 0), frame_count - 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            output_path = output_dir / f"{keyframe['phase_code']}.jpg"
            cv2.imwrite(str(output_path), frame)
            exported.append(
                {
                    **keyframe,
                    "frame_idx": frame_idx,
                    "path": str(output_path),
                }
            )
    finally:
        capture.release()
    return exported


def _relative_hit_time_for_clip(segment: dict[str, Any]) -> float | None:
    hit_time = _safe_float(segment.get("hit_time_sec"))
    start_time = _safe_float(segment.get("start_time_sec"))
    if hit_time is None or start_time is None:
        return None
    return max(0.0, round(hit_time - start_time, 3))


def export_segments_to_clips(video_path: Path, segments: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"视频尺寸无效，无法裁剪子视频: {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    clip_results: list[dict[str, Any]] = []
    try:
        for segment in segments:
            segment_id = int(segment["segment_id"])
            start_frame = max(0, int(math.floor(float(segment["start_time_sec"]) * fps)))
            end_frame = max(start_frame + 1, int(math.ceil(float(segment["end_time_sec"]) * fps)))
            clip_name = (
                f"shot_{segment_id:02d}_"
                f"{float(segment['start_time_sec']):06.3f}s_"
                f"{float(segment['end_time_sec']):06.3f}s.mp4"
            )
            clip_path = output_dir / clip_name
            writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"无法创建裁剪视频: {clip_path}")
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                for _ in range(start_frame, end_frame):
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        break
                    writer.write(frame)
            finally:
                writer.release()

            clip_results.append(
                {
                    "segment_id": segment_id,
                    "clip_path": str(clip_path),
                }
            )
    finally:
        capture.release()
    return clip_results


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_confidence(value: Any) -> float:
    confidence = _safe_float(value, 0.7)
    if confidence is None:
        return 0.7
    if confidence > 1.0:
        confidence = confidence / 100.0
    return round(min(max(confidence, 0.0), 1.0), 3)
