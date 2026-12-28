"""视频切分与关键帧抽取(自 tennis-analysis 移植,自包含无项目内依赖)。

流程位置:网球判定之后 → 运动能量切分 → 选最完整的一次击球 → 导出 best clip
→ 以触球时刻为锚抽取 5 个相位关键帧(准备/前挥/触球/随挥/回复)。
后续姿态/特征/LLM 分析均只处理 best clip。
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage
from scipy.signal import find_peaks

# ---------- 参数(可通过环境变量覆盖) ----------
CLIP_BEFORE = float(os.getenv("SEG_CLIP_BEFORE", "1.2"))    # 击球前秒数(覆盖准备)
CLIP_AFTER = float(os.getenv("SEG_CLIP_AFTER", "1.5"))     # 击球后秒数(覆盖随挥+还原)
MIN_STROKE_INTERVAL = float(os.getenv("SEG_MIN_INTERVAL", "1.5"))  # 两次击球最小间隔
MAX_CLIPS = int(os.getenv("SEG_MAX_CLIPS", "50"))
KEYFRAME_ANCHORS: list[tuple[str, float]] = [  # 相位名 → 相对触球秒数
    ("准备", -1.0),
    ("前挥", -0.3),
    ("触球", 0.0),
    ("随挥", 0.4),
    ("回位", 1.2),
]
SMOOTH_WINDOW_S = 0.15
BASELINE_WINDOW_S = 3.0
RATIO_THRESHOLD = 1.8
MIN_ENERGY = 250.0
FALLBACK_RATIO_THRESHOLD = float(os.getenv("SEG_FALLBACK_RATIO_THRESHOLD", "1.3"))
FALLBACK_MIN_INTERVAL = float(os.getenv("SEG_FALLBACK_MIN_INTERVAL", "0.8"))
FALLBACK_PROMINENCE = float(os.getenv("SEG_FALLBACK_PROMINENCE", "0.15"))
RESCUE_RATIO_THRESHOLD = float(os.getenv("SEG_RESCUE_RATIO_THRESHOLD", "1.18"))
RESCUE_MIN_INTERVAL = float(os.getenv("SEG_RESCUE_MIN_INTERVAL", "0.6"))
RESCUE_PROMINENCE = float(os.getenv("SEG_RESCUE_PROMINENCE", "0.08"))
RESCUE_MERGE_GAP = float(os.getenv("SEG_RESCUE_MERGE_GAP", "0.75"))
PREFER_FFMPEG_CAPTURE = os.getenv("SEG_PREFER_FFMPEG_CAPTURE", "1").strip().lower() not in ("0", "false", "no", "off")
USE_FFMPEG_EXACT_KEYFRAMES = os.getenv("SEG_USE_FFMPEG_EXACT_KEYFRAMES", "1").strip().lower() not in ("0", "false", "no", "off")


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration: float


def open_video_capture(path: str | Path) -> cv2.VideoCapture:
    """Linux 部署优先固定走 FFMPEG backend，减少随机 seek 的后端差异。"""
    if PREFER_FFMPEG_CAPTURE and platform.system() == "Linux" and hasattr(cv2, "CAP_FFMPEG"):
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(str(path))


def _clamp_frame_index(frame_idx: int, frame_count: int) -> int:
    if frame_count > 0:
        return max(0, min(int(frame_idx), frame_count - 1))
    return max(0, int(frame_idx))


def _resolve_frame_index(time_sec: float, fps: float, frame_count: int) -> int:
    if fps <= 0:
        return 0
    return _clamp_frame_index(int(round(float(time_sec) * float(fps))), frame_count)


def _frame_time_sec(frame_idx: int, fps: float) -> float:
    return float(frame_idx) / float(fps) if fps > 0 else 0.0


def probe_video(path: str | Path) -> VideoInfo:
    cap = open_video_capture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    # #region debug-point A:probe-video
    try:
        _env_path = Path(".dbg/mov-mp4-segmentation.env")
        _url = "http://host.docker.internal:7777/event"
        _session = "mov-mp4-segmentation"
        _run_id = "pre-fix"
        if _env_path.exists():
            _content = _env_path.read_text(encoding="utf-8")
            for _line in _content.splitlines():
                if _line.startswith("DEBUG_SERVER_URL="):
                    _url = _line.split("=", 1)[1].strip() or _url
                elif _line.startswith("DEBUG_SESSION_ID="):
                    _session = _line.split("=", 1)[1].strip() or _session
                elif _line.startswith("DEBUG_RUN_ID="):
                    _run_id = _line.split("=", 1)[1].strip() or _run_id
        urllib.request.urlopen(
            urllib.request.Request(
                _url,
                data=json.dumps(
                    {
                        "sessionId": _session,
                        "runId": _run_id,
                        "hypothesisId": "A",
                        "location": "tennis_coach/segmentation.py:probe_video",
                        "msg": "[DEBUG] probe_video metadata",
                        "data": {
                            "path": str(path),
                            "fps": round(float(fps), 3),
                            "frame_count": int(frame_count),
                            "width": int(width),
                            "height": int(height),
                            "duration_sec": round(float(duration), 3),
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            ),
            timeout=1.5,
        ).read()
    except Exception:
        pass
    # #endregion
    return VideoInfo(str(path), fps, frame_count, width, height, duration)


def compute_motion_energy(path: str | Path, min_side: int = 360, step: int = 1) -> np.ndarray:
    """逐帧差分运动能量(保持宽高比缩放)。挥拍是画面中最剧烈运动 → 能量峰≈击球时刻。"""
    cap = open_video_capture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_w and src_h:
        scale = min_side / min(src_w, src_h)
        resize = (max(1, round(src_w * scale)), max(1, round(src_h * scale)))
    else:
        resize = (640, 360)
    prev: np.ndarray | None = None
    energies: list[float] = []
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, resize)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            if prev is None:
                energies.append(0.0)
            else:
                diff = cv2.absdiff(gray, prev)
                _, bw = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                energies.append(float(bw.sum() / 255.0))
            prev = gray
        idx += 1
    cap.release()
    energies_arr = np.asarray(energies, dtype=np.float32)
    # #region debug-point B:motion-energy
    try:
        _env_path = Path(".dbg/mov-mp4-segmentation.env")
        _url = "http://host.docker.internal:7777/event"
        _session = "mov-mp4-segmentation"
        _run_id = "pre-fix"
        if _env_path.exists():
            _content = _env_path.read_text(encoding="utf-8")
            for _line in _content.splitlines():
                if _line.startswith("DEBUG_SERVER_URL="):
                    _url = _line.split("=", 1)[1].strip() or _url
                elif _line.startswith("DEBUG_SESSION_ID="):
                    _session = _line.split("=", 1)[1].strip() or _session
                elif _line.startswith("DEBUG_RUN_ID="):
                    _run_id = _line.split("=", 1)[1].strip() or _run_id
        _top_idx = np.argsort(energies_arr)[-5:][::-1].tolist() if len(energies_arr) else []
        urllib.request.urlopen(
            urllib.request.Request(
                _url,
                data=json.dumps(
                    {
                        "sessionId": _session,
                        "runId": _run_id,
                        "hypothesisId": "B",
                        "location": "tennis_coach/segmentation.py:compute_motion_energy",
                        "msg": "[DEBUG] motion energy summary",
                        "data": {
                            "path": str(path),
                            "step": int(step),
                            "source_width": int(src_w),
                            "source_height": int(src_h),
                            "resize_width": int(resize[0]),
                            "resize_height": int(resize[1]),
                            "energy_count": int(len(energies_arr)),
                            "energy_max": round(float(energies_arr.max()), 3) if len(energies_arr) else 0.0,
                            "energy_mean": round(float(energies_arr.mean()), 3) if len(energies_arr) else 0.0,
                            "energy_median": round(float(np.median(energies_arr)), 3) if len(energies_arr) else 0.0,
                            "top_energy_points": [
                                {"frame": int(i), "energy": round(float(energies_arr[i]), 3)}
                                for i in _top_idx
                            ],
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            ),
            timeout=1.5,
        ).read()
    except Exception:
        pass
    # #endregion
    return energies_arr


def _detect_peak_times(
    ratio: np.ndarray,
    sm: np.ndarray,
    fps: float,
    step: int,
    *,
    height: float,
    distance: int,
    prominence: float,
    abs_gate: float,
) -> tuple[np.ndarray, list[float]]:
    peaks, _ = find_peaks(ratio, height=height, distance=distance, prominence=prominence)
    times = [round(float(p) * step / fps, 3) for p in peaks if sm[p] >= abs_gate]
    return peaks, times


def _stroke_window_complete(stroke_time: float, duration: float, edge_margin: float = 0.05) -> bool:
    start = max(0.0, float(stroke_time) - CLIP_BEFORE)
    end = min(float(duration), float(stroke_time) + CLIP_AFTER)
    return end - start >= 1.0 and start > edge_margin and end < duration - edge_margin


def _merge_stroke_times(times: list[float], merge_gap_s: float, duration: float | None = None) -> list[float]:
    if not times:
        return []
    merged: list[float] = []
    for t in sorted(float(x) for x in times):
        if not merged or t - merged[-1] > merge_gap_s:
            merged.append(round(t, 3))
            continue
        prev = merged[-1]
        if duration is not None:
            prev_complete = _stroke_window_complete(prev, float(duration))
            cur_complete = _stroke_window_complete(t, float(duration))
            if prev_complete != cur_complete:
                merged[-1] = round(prev if prev_complete else t, 3)
                continue
        merged[-1] = round(min(prev, t), 3)
    return merged


def detect_stroke_times(energies: np.ndarray, fps: float, step: int, duration: float | None = None) -> list[float]:
    """滚动基线相对倍数峰值检测,返回击球时刻(秒)。"""
    if len(energies) < 10:
        return []
    ws = max(1, int(round(SMOOTH_WINDOW_S * fps / step)))
    sm = np.convolve(energies, np.ones(ws) / ws, mode="same") if ws > 1 else energies.astype(np.float64)
    wb = max(3, int(round(BASELINE_WINDOW_S * fps / step)))
    if wb % 2 == 0:
        wb += 1
    baseline = scipy.ndimage.median_filter(sm, size=wb)
    ratio = sm / np.maximum(baseline, 50.0)
    abs_gate = max(float(np.median(sm)) * 1.2, MIN_ENERGY)
    distance = max(1, int(MIN_STROKE_INTERVAL * fps / step))
    peaks, times = _detect_peak_times(
        ratio,
        sm,
        fps,
        step,
        height=RATIO_THRESHOLD,
        distance=distance,
        prominence=0.3,
        abs_gate=abs_gate,
    )
    fallback_distance = max(1, int(min(MIN_STROKE_INTERVAL, FALLBACK_MIN_INTERVAL) * fps / step))
    fallback_peaks = np.asarray([], dtype=np.int64)
    fallback_times: list[float] = []
    rescue_peaks = np.asarray([], dtype=np.int64)
    rescue_times: list[float] = []
    detection_strategy = "strict_ratio"
    if not times:
        fallback_peaks, fallback_times = _detect_peak_times(
            ratio,
            sm,
            fps,
            step,
            height=min(FALLBACK_RATIO_THRESHOLD, RATIO_THRESHOLD),
            distance=fallback_distance,
            prominence=FALLBACK_PROMINENCE,
            abs_gate=abs_gate,
        )
        if fallback_times:
            times = fallback_times
            detection_strategy = "fallback_ratio"
    needs_rescue = bool(duration) and (
        not times or not any(_stroke_window_complete(t, float(duration)) for t in times)
    )
    if needs_rescue:
        rescue_distance = max(1, int(min(MIN_STROKE_INTERVAL, RESCUE_MIN_INTERVAL) * fps / step))
        rescue_peaks, rescue_times = _detect_peak_times(
            ratio,
            sm,
            fps,
            step,
            height=min(RESCUE_RATIO_THRESHOLD, RATIO_THRESHOLD),
            distance=rescue_distance,
            prominence=RESCUE_PROMINENCE,
            abs_gate=abs_gate,
        )
        merged_times = _merge_stroke_times(times + rescue_times, RESCUE_MERGE_GAP, duration)
        if merged_times and any(_stroke_window_complete(t, float(duration)) for t in merged_times):
            times = merged_times
            detection_strategy = "rescue_complete_clip"
    # #region debug-point B:detect-stroke-times
    try:
        _env_path = Path(".dbg/missed-hit-detection.env")
        _url = "http://host.docker.internal:7777/event"
        _session = "missed-hit-detection"
        _run_id = "post-fix"
        if _env_path.exists():
            _content = _env_path.read_text(encoding="utf-8")
            for _line in _content.splitlines():
                if _line.startswith("DEBUG_SERVER_URL="):
                    _url = _line.split("=", 1)[1].strip() or _url
                elif _line.startswith("DEBUG_SESSION_ID="):
                    _session = _line.split("=", 1)[1].strip() or _session
                elif _line.startswith("DEBUG_RUN_ID="):
                    _run_id = _line.split("=", 1)[1].strip() or _run_id
        _top_idx = np.argsort(ratio)[-5:][::-1].tolist() if len(ratio) else []
        urllib.request.urlopen(
            urllib.request.Request(
                _url,
                data=json.dumps(
                    {
                        "sessionId": _session,
                        "runId": _run_id,
                        "hypothesisId": "B",
                        "location": "tennis_coach/segmentation.py:detect_stroke_times",
                        "msg": "[DEBUG] segmentation threshold evaluation",
                        "data": {
                            "frames": int(len(energies)),
                            "fps": round(float(fps), 3),
                            "step": int(step),
                            "smooth_window_frames": int(ws),
                            "baseline_window_frames": int(wb),
                            "abs_gate": round(float(abs_gate), 3),
                            "ratio_threshold": round(float(RATIO_THRESHOLD), 3),
                            "distance_frames": int(distance),
                            "fallback_ratio_threshold": round(float(min(FALLBACK_RATIO_THRESHOLD, RATIO_THRESHOLD)), 3),
                            "fallback_distance_frames": int(fallback_distance),
                            "fallback_prominence": round(float(FALLBACK_PROMINENCE), 3),
                            "rescue_ratio_threshold": round(float(min(RESCUE_RATIO_THRESHOLD, RATIO_THRESHOLD)), 3),
                            "rescue_min_interval_sec": round(float(RESCUE_MIN_INTERVAL), 3),
                            "rescue_prominence": round(float(RESCUE_PROMINENCE), 3),
                            "rescue_merge_gap_sec": round(float(RESCUE_MERGE_GAP), 3),
                            "detection_strategy": detection_strategy,
                            "raw_peak_count": int(len(peaks)),
                            "fallback_peak_count": int(len(fallback_peaks)),
                            "rescue_peak_count": int(len(rescue_peaks)),
                            "accepted_count": int(len(times)),
                            "accepted_times_sec": times,
                            "fallback_times_sec": fallback_times,
                            "rescue_times_sec": rescue_times,
                            "top_ratio_candidates": [
                                {
                                    "frame": int(i),
                                    "time_sec": round(float(i) * step / fps, 3),
                                    "ratio": round(float(ratio[i]), 3),
                                    "smooth": round(float(sm[i]), 3),
                                    "baseline": round(float(baseline[i]), 3),
                                    "energy": round(float(energies[i]), 3),
                                    "passes_abs_gate": bool(sm[i] >= abs_gate),
                                }
                                for i in _top_idx
                            ],
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            ),
            timeout=1.5,
        ).read()
    except Exception:
        pass
    # #endregion
    return times[:MAX_CLIPS]


def build_clips(stroke_times: list[float], duration: float) -> list[dict]:
    clips: list[dict] = []
    for t in stroke_times[:MAX_CLIPS]:
        t = float(t)  # 防 numpy 标量混入(不可 JSON 序列化)
        start = max(0.0, t - CLIP_BEFORE)
        end = min(duration, t + CLIP_AFTER)
        if end - start < 1.0:
            continue
        clips.append(
            {
                "index": len(clips) + 1,
                "stroke_time": t,
                "start": round(start, 3),
                "end": round(end, 3),
            }
        )
    return clips


def select_best_clip(
    clips: list[dict], energies: np.ndarray, fps: float, step: int, duration: float, edge_margin: float = 0.05
) -> dict:
    """确定性评分选出最完整的一次击球:
    窗口未被视频首尾截断 +2.0(主导) + 击球时刻归一化平滑能量 0~1。
    返回 {"clip": 选中项, "reason": 理由, "candidates": 全部候选评分}。"""
    if not clips:
        return {"clip": None, "reason": "未检测到击球动作", "candidates": []}
    ws = max(1, int(round(SMOOTH_WINDOW_S * fps / step)))
    sm = np.convolve(energies, np.ones(ws) / ws, mode="same") if ws > 1 else energies.astype(np.float64)
    emax = float(sm.max()) if len(sm) else 0.0
    candidates: list[dict] = []
    best: dict | None = None
    best_score = -1.0
    for c in clips:
        idx = int(round(c["stroke_time"] * fps / step))
        energy = float(sm[idx]) / emax if 0 <= idx < len(sm) and emax > 0 else 0.0
        complete = c["start"] > edge_margin and c["end"] < duration - edge_margin
        score = (2.0 if complete else 0.0) + energy
        candidates.append(
            {
                "index": int(c["index"]),
                "stroke_time": float(c["stroke_time"]),
                "complete": bool(complete),
                "energy": round(float(energy), 3),
                "score": round(float(score), 3),
            }
        )
        if score > best_score:
            best, best_score = c, score
    assert best is not None
    sel = next(k for k in candidates if k["index"] == best["index"])
    if sel["complete"]:
        reason = f"第 {best['index']} 次击球窗口完整(动作全程未被视频首尾截断),挥拍能量归一化 {sel['energy']}"
    else:
        reason = f"候选窗口均被视频边界截断,取挥拍能量最强的一次(第 {best['index']} 次,能量 {sel['energy']})"
    return {"clip": best, "reason": reason, "candidates": candidates}


# ---------- 触球精化 ----------
# 能量峰常由大幅引拍/步法造成,系统性偏早 0.2~0.9s;腕速峰(原精化准则)则系统性
# 偏晚——挥拍最快的一瞬多出现在触球后紧接着的随挥环绕加速段,对环绕随挥明显的
# 动作(典型:业余双反)会直接选到随挥帧。故:
#   1) 腕速峰仅作"挥拍中心"圈定候选窗 [t_peak-0.21, t_peak+0.09];
#   2) 候选窗交由 keyframe_picker(可选,VLM 按相位规则裁决)选触球/前挥帧;
#   3) 无 picker 或失败时,触球 = t_peak - 0.05s(抵消系统性偏晚),前挥 = -0.15s。

CONTACT_CANDIDATE_BEFORE_S = 0.45
CONTACT_CANDIDATE_AFTER_S = 0.3
CONTACT_FALLBACK_EARLIER_S = 0.05
PRESWING_FALLBACK_OFFSET_S = 0.15
CONTACT_PICK_MODE = (os.getenv("TENNIS_CONTACT_PICK_MODE", "fusion").strip().lower() or "fusion")
CONTACT_FUSION_SIGMA_S = float(os.getenv("SEG_CONTACT_FUSION_SIGMA_S", "0.06"))
CONTACT_FUSION_WEIGHT_POSE = float(os.getenv("SEG_CONTACT_FUSION_WEIGHT_POSE", "0.30"))
CONTACT_FUSION_WEIGHT_EXTENSION = float(os.getenv("SEG_CONTACT_FUSION_WEIGHT_EXTENSION", "0.22"))
CONTACT_FUSION_WEIGHT_SPEED = float(os.getenv("SEG_CONTACT_FUSION_WEIGHT_SPEED", "0.18"))
CONTACT_FUSION_WEIGHT_ENERGY = float(os.getenv("SEG_CONTACT_FUSION_WEIGHT_ENERGY", "0.15"))
CONTACT_FUSION_WEIGHT_PLANT = float(os.getenv("SEG_CONTACT_FUSION_WEIGHT_PLANT", "0.07"))
CONTACT_FUSION_WEIGHT_VLM = float(os.getenv("SEG_CONTACT_FUSION_WEIGHT_VLM", "0.22"))
CONTACT_FUSION_POST_PEAK_PENALTY = float(os.getenv("SEG_CONTACT_FUSION_POST_PEAK_PENALTY", "0.35"))
VLM_CONTACT_CONFIDENCE_TRUST_THRESHOLD = float(os.getenv("TENNIS_VLM_CONTACT_CONFIDENCE_TRUST_THRESHOLD", "0.85"))
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_ANKLE, RIGHT_ANKLE = 15, 16  # COCO 关键点索引


def normalize_contact_pick_mode(mode: str | None = None) -> str:
    raw = (mode or CONTACT_PICK_MODE).strip().lower()
    aliases = {
        "fusion": "fusion",
        "default": "fusion",
        "pure_vlm": "pure_vlm",
        "vlm": "pure_vlm",
        "vlm_only": "pure_vlm",
        "vlm_priority": "vlm_priority",
        "prefer_vlm": "vlm_priority",
    }
    return aliases.get(raw, "fusion")


def collect_pose_points(video_path: str | Path, times: list[float]) -> dict[float, dict]:
    """对给定时刻逐帧跑 YOLO-pose,返回候选窗姿态信息。

    wrist 用于给 VLM 候选帧生成"以手腕为中心"的放大裁剪(整帧里拍头仅 ~40px,
    相位不可判;腕心裁剪后拍头放大 3~4 倍);ankles 用于前脚踩地检测。
    shoulders/hips/wrists 用于多信号融合触球时刻。
    检测失败的时刻缺项。
    """
    model = _get_yolo_pose_model()
    cap = open_video_capture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: dict[float, dict] = {}
    for t in times:
        frame_idx = _resolve_frame_index(t, fps, frame_count)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        res = model.predict(frame, imgsz=640, verbose=False, device="cpu")[0]
        if res.keypoints is not None and len(res.keypoints.data) > 0:
            areas = (
                [(b[2] - b[0]) * (b[3] - b[1]) for b in res.boxes.xyxy.cpu().numpy()]
                if res.boxes is not None and len(res.boxes)
                else [0] * len(res.keypoints.data)
            )
            pi = int(np.argmax(areas))
            kp = res.keypoints.data[pi].cpu().numpy()
            left_wrist = kp[LEFT_WRIST][:2]
            right_wrist = kp[RIGHT_WRIST][:2]
            wrist = (left_wrist + right_wrist) / 2.0
            left_shoulder = kp[LEFT_SHOULDER][:2]
            right_shoulder = kp[RIGHT_SHOULDER][:2]
            left_hip = kp[LEFT_HIP][:2]
            right_hip = kp[RIGHT_HIP][:2]
            out[round(_frame_time_sec(frame_idx, fps), 3)] = {
                "wrist": (float(wrist[0]), float(wrist[1])),
                "wrists": (tuple(left_wrist), tuple(right_wrist)),
                "ankles": (tuple(kp[LEFT_ANKLE][:2]), tuple(kp[RIGHT_ANKLE][:2])),
                "shoulders": (tuple(left_shoulder), tuple(right_shoulder)),
                "hips": (tuple(left_hip), tuple(right_hip)),
            }
    cap.release()
    return out


LEFT_ANKLE, RIGHT_ANKLE = 15, 16


def find_front_foot_plant(
    pose_points: dict[float, dict], t_peak: float, plant_speed_px: float = 6.0
) -> float | None:
    """前脚踩地时刻:挥拍窗内"移动中的那只脚"速度跌破阈值的帧(3 帧平滑)。

    生物力学:分腿踏步击球在前脚制动后 0~2 帧触球,后脚随即释放(随挥开始)。
    比腕速峰(深处随挥段)更贴近真实触球;失败返回 None。
    """
    ts = sorted(pose_points)
    if len(ts) < 6:
        return None
    vel: dict[float, tuple[float, float]] = {}
    for i in range(1, len(ts) - 1):
        p, c, n = pose_points[ts[i - 1]], pose_points[ts[i]], pose_points[ts[i + 1]]
        if "ankles" not in c or "ankles" not in p or "ankles" not in n:
            continue
        vL = np.linalg.norm((np.array(c["ankles"][0]) - np.array(p["ankles"][0]))) + np.linalg.norm(
            (np.array(n["ankles"][0]) - np.array(c["ankles"][0]))
        )
        vR = np.linalg.norm((np.array(c["ankles"][1]) - np.array(p["ankles"][1]))) + np.linalg.norm(
            (np.array(n["ankles"][1]) - np.array(c["ankles"][1]))
        )
        vel[ts[i]] = (float(vL), float(vR))
    if not vel:
        return None
    # 移动幅度大的脚视为前脚(踏步脚)
    front_is_left = sum(v[0] for v in vel.values()) >= sum(v[1] for v in vel.values())
    series = [(t, (v[0] if front_is_left else v[1])) for t, v in sorted(vel.items())]
    # 找"先高速移动(>2×阈值)后跌破阈值"的最后一次降速,且发生在 t_peak 前
    moved = [i for i, (_t, v) in enumerate(series) if v > 2 * plant_speed_px]
    if not moved:
        return None
    last_move_end = moved[-1]
    for t, v in series[last_move_end + 1:]:
        if v < plant_speed_px and t < t_peak:
            return round(float(t), 3)
    return None


def _normalize_scores(values: list[float]) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return [0.0] * len(values)
    valid = arr[finite]
    lo = float(valid.min())
    hi = float(valid.max())
    if hi - lo < 1e-6:
        out = np.zeros_like(arr, dtype=np.float32)
        out[finite] = 1.0 if hi > 0 else 0.0
        return [float(x) for x in out]
    out = np.zeros_like(arr, dtype=np.float32)
    out[finite] = (arr[finite] - lo) / (hi - lo)
    return [float(x) for x in out]


def _gaussian_time_score(time_sec: float, anchor: float | None, sigma: float) -> float:
    if anchor is None or sigma <= 0:
        return 0.0
    delta = (float(time_sec) - float(anchor)) / float(sigma)
    return float(np.exp(-0.5 * delta * delta))


def fuse_contact_time(
    cand_times: list[float],
    pose_points: dict[float, dict],
    fps: float,
    raw_stroke_time: float,
    swing_peak_time: float,
    plant_time: float | None = None,
    vlm_contact_time: float | None = None,
) -> tuple[float | None, dict]:
    """多信号融合触球时刻。

    将能量峰(raw)、腕速峰(pose)、脚步制动、手臂伸展和可选 VLM 结果统一为帧级分数。
    """
    times = sorted(round(float(t), 3) for t in cand_times)
    if not times:
        return None, {"reason": "empty_candidate_window"}

    wrist_speed_raw: list[float] = []
    extension_raw: list[float] = []
    prev_wrist: np.ndarray | None = None
    prev_time: float | None = None
    for t in times:
        point = pose_points.get(t) or {}
        wrist_center = point.get("wrist")
        if wrist_center is not None and prev_wrist is not None and prev_time is not None and t > prev_time:
            dt = max(float(t - prev_time), 1.0 / max(float(fps), 1.0))
            speed = float(np.linalg.norm(np.asarray(wrist_center) - prev_wrist) / dt)
        else:
            speed = 0.0
        wrist_speed_raw.append(speed)
        prev_wrist = np.asarray(wrist_center, dtype=np.float32) if wrist_center is not None else None
        prev_time = t

        shoulders = point.get("shoulders")
        hips = point.get("hips")
        if wrist_center is not None and shoulders is not None and hips is not None:
            shoulder_mid = (np.asarray(shoulders[0], dtype=np.float32) + np.asarray(shoulders[1], dtype=np.float32)) / 2.0
            hip_mid = (np.asarray(hips[0], dtype=np.float32) + np.asarray(hips[1], dtype=np.float32)) / 2.0
            torso_len = max(float(np.linalg.norm(shoulder_mid - hip_mid)), 1.0)
            extension = float(np.linalg.norm(np.asarray(wrist_center, dtype=np.float32) - hip_mid) / torso_len)
        else:
            extension = 0.0
        extension_raw.append(extension)

    wrist_speed = _normalize_scores(wrist_speed_raw)
    extension = _normalize_scores(extension_raw)

    pose_anchor = round(max(0.0, float(swing_peak_time) - CONTACT_FALLBACK_EARLIER_S), 3)
    plant_anchor = None
    if plant_time is not None:
        plant_anchor = round(min(float(swing_peak_time), float(plant_time) + 1.0 / max(float(fps), 1.0)), 3)

    candidates: list[dict] = []
    best_time: float | None = None
    best_score = -1.0
    for idx, t in enumerate(times):
        penalty = 0.0
        if t > swing_peak_time:
            span = max(times[-1] - swing_peak_time, 1.0 / max(float(fps), 1.0))
            penalty = min(1.0, (t - swing_peak_time) / span) * CONTACT_FUSION_POST_PEAK_PENALTY

        signal_parts = {
            "pose_anchor": _gaussian_time_score(t, pose_anchor, CONTACT_FUSION_SIGMA_S),
            "extension": extension[idx] if idx < len(extension) else 0.0,
            "prepeak_speed": max(0.0, (wrist_speed[idx] if idx < len(wrist_speed) else 0.0) - penalty),
            "energy_anchor": _gaussian_time_score(t, raw_stroke_time, CONTACT_FUSION_SIGMA_S * 1.35),
        }
        weights = {
            "pose_anchor": CONTACT_FUSION_WEIGHT_POSE,
            "extension": CONTACT_FUSION_WEIGHT_EXTENSION,
            "prepeak_speed": CONTACT_FUSION_WEIGHT_SPEED,
            "energy_anchor": CONTACT_FUSION_WEIGHT_ENERGY,
        }
        if plant_anchor is not None:
            signal_parts["footplant_anchor"] = _gaussian_time_score(t, plant_anchor, CONTACT_FUSION_SIGMA_S)
            weights["footplant_anchor"] = CONTACT_FUSION_WEIGHT_PLANT
        if vlm_contact_time is not None:
            signal_parts["vlm_anchor"] = _gaussian_time_score(t, vlm_contact_time, CONTACT_FUSION_SIGMA_S * 0.85)
            weights["vlm_anchor"] = CONTACT_FUSION_WEIGHT_VLM

        total_weight = sum(weights.values()) or 1.0
        score = sum(signal_parts[name] * weights[name] for name in weights) / total_weight
        candidate = {
            "time": round(float(t), 3),
            "score": round(float(score), 4),
            "signals": {name: round(float(value), 4) for name, value in signal_parts.items()},
        }
        candidates.append(candidate)
        if score > best_score:
            best_score = float(score)
            best_time = round(float(t), 3)

    return best_time, {
        "reason": "pose_extension_speed_energy_fusion",
        "pose_anchor": pose_anchor,
        "raw_anchor": round(float(raw_stroke_time), 3),
        "swing_peak_time": round(float(swing_peak_time), 3),
        "plant_anchor": plant_anchor,
        "vlm_anchor": round(float(vlm_contact_time), 3) if vlm_contact_time is not None else None,
        "candidates": candidates,
    }

_yolo_pose_model = None
LEFT_WRIST, RIGHT_WRIST = 9, 10  # COCO 关键点索引


def _get_yolo_pose_model():
    global _yolo_pose_model
    if _yolo_pose_model is None:
        from ultralytics import YOLO

        candidates = [
            Path(os.getenv("POSE_YOLO_WEIGHTS", "")) if os.getenv("POSE_YOLO_WEIGHTS") else None,
            Path(__file__).resolve().parent.parent / "models" / "yolo11n-pose.pt",
            Path(__file__).resolve().parent.parent.parent / "yolo11n-pose.pt",
        ]
        weights = next((p for p in candidates if p and p.is_file()), None)
        if weights is None:
            raise FileNotFoundError("未找到 yolo11n-pose.pt 权重")
        _yolo_pose_model = YOLO(str(weights))
        _yolo_pose_model.to("cpu")
    return _yolo_pose_model


def refine_contact_by_pose(
    video_path: str | Path, t_center: float, after_s: float = 0.75, min_score: float = 8.0
) -> float | None:
    """挥拍中心 = t_center 之后 [0, after_s] 内双手腕速度之和最大的时刻;失败返回 None。

    注意:返回的是"挥拍中心"(≈随挥初段加速点),通常比真实触球晚 0.05~0.1s,
    触球帧需由 run_segmentation 在其前方候选窗内进一步裁决。
    """
    model = _get_yolo_pose_model()
    cap = open_video_capture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t0, t1 = max(0.0, t_center - 0.1), t_center + after_s
    times: list[float] = []
    wrists: list[tuple[np.ndarray, np.ndarray] | None] = []
    idx = 0
    while True:
        if not cap.grab():
            break
        t = idx / fps
        if t0 <= t <= t1:
            ok, frame = cap.retrieve()
            if not ok:
                break
            res = model.predict(frame, imgsz=640, verbose=False, device="cpu")[0]
            wrist = None
            if res.keypoints is not None and len(res.keypoints.data) > 0:
                areas = (
                    [(b[2] - b[0]) * (b[3] - b[1]) for b in res.boxes.xyxy.cpu().numpy()]
                    if res.boxes is not None and len(res.boxes)
                    else [0] * len(res.keypoints.data)
                )
                pi = int(np.argmax(areas))
                kp = res.keypoints.data[pi].cpu().numpy()  # (17,3)
                wrist = (kp[LEFT_WRIST][:2], kp[RIGHT_WRIST][:2])
            times.append(t)
            wrists.append(wrist)
        if t > t1:
            break
        idx += 1
    cap.release()

    n = len(times)
    if n < 6:
        return None
    score = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        prev, cur = wrists[i - 1], wrists[i]
        if prev is None or cur is None:
            continue
        score[i] = np.linalg.norm(cur[0] - prev[0]) + np.linalg.norm(cur[1] - prev[1])
    w = max(1, int(round(0.15 * fps)))
    if w > 1:
        score = np.convolve(score, np.ones(w) / w, mode="same")
    if float(score.max()) < min_score:
        return None
    return round(float(times[int(np.argmax(score))]), 3)


def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def _export_exact_frame_with_ffmpeg(video_path: str | Path, frame_idx: int, out_path: Path) -> bool:
    if not USE_FFMPEG_EXACT_KEYFRAMES:
        return False
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"select=eq(n\\,{int(frame_idx)})",
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        return result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
    except Exception:  # noqa: BLE001
        return False


def export_clip(video_path: str | Path, clip: dict, out_path: Path) -> str | None:
    """导出 best clip 为 H.264 mp4;无 ffmpeg 时用 OpenCV mp4v 兜底。"""
    start, end = clip["start"], clip["end"]
    duration = max(0.2, end - start)
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-an", "-movflags", "+faststart",
            str(out_path),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=180)
            return str(out_path)
        except (subprocess.SubprocessError, OSError):
            pass
    try:
        cap = open_video_capture(video_path)
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        for _ in range(int(duration * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
        writer.release()
        cap.release()
        return str(out_path) if out_path.exists() and out_path.stat().st_size > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _grab_frame(cap: cv2.VideoCapture, fps: float, t: float, frame_count: int):
    target = _resolve_frame_index(t, fps, frame_count)
    tried: set[int] = set()
    for offset in (0, -1, 1, -2, 2):
        candidate = _clamp_frame_index(target + offset, frame_count)
        if candidate in tried:
            continue
        tried.add(candidate)
        cap.set(cv2.CAP_PROP_POS_FRAMES, candidate)
        ok, frame = cap.read()
        if ok and frame is not None:
            return candidate, frame
    return None, None


def extract_five_keyframes(
    video_path: str | Path,
    stroke_time: float,
    out_dir: Path,
    duration: float,
    preswing_time: float | None = None,
) -> list[dict]:
    """以触球时刻为锚取 5 个相位帧,写盘 01_准备.jpg ... 05_回复.jpg。

    preswing_time: 前挥时刻(绝对秒)。快速挥拍的前挥全程可能仅 ~0.15s,固定
    -0.3s 偏移会落回引拍帧,故由调用方按实际挥拍节奏传入;None 时用固定偏移。
    """
    cap = open_video_capture(video_path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_t = max(0.0, duration - 1.0 / fps)
    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes: list[dict] = []
    for i, (phase, offset) in enumerate(KEYFRAME_ANCHORS, start=1):
        if phase == "前挥" and preswing_time is not None:
            t = min(max(float(preswing_time), 0.0), max_t)
        else:
            t = min(max(stroke_time + offset, 0.0), max_t)
        target_frame = _resolve_frame_index(t, fps, frame_count)
        snapped_t = round(_frame_time_sec(target_frame, fps), 3)
        name = f"{i:02d}_{phase}.jpg"
        output_path = out_dir / name
        if _export_exact_frame_with_ffmpeg(video_path, target_frame, output_path):
            keyframes.append({"phase": phase, "time": snapped_t, "frame": int(target_frame), "image": name})
            continue
        fno, frame = _grab_frame(cap, fps, snapped_t, frame_count)
        if frame is None:
            continue
        cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        keyframes.append({"phase": phase, "time": snapped_t, "frame": int(fno or 0), "image": name})
    cap.release()
    return keyframes


def run_segmentation(
    video_path: str | Path, task_dir: Path, keyframe_picker=None
) -> dict:
    """完整切分段:能量 → 击球检测 → 选最完整 → 导出 clip + 5 关键帧。

    keyframe_picker: 可选回调 (video_path, times, wrist_centers=) ->
    {"contact": t, "preswing": t, "confidence": 0..1} | None,
    用于在腕速峰(挥拍中心)前方的候选窗内按相位规则裁决触球/前挥帧
    (tennis-analysis 侧注入 VLM 实现;未注入或失败时用几何兜底)。
    """
    info = probe_video(video_path)
    if info.duration < 2.0:
        raise RuntimeError("视频时长过短(不足 2 秒),无法切分")
    step = 1 if info.fps <= 40 else 2
    energies = compute_motion_energy(video_path, step=step)
    stroke_times = detect_stroke_times(energies, info.fps, step, info.duration)
    clips = build_clips(stroke_times, info.duration)
    sel = select_best_clip(clips, energies, info.fps, step, info.duration)
    # #region debug-point D:segmentation-summary
    try:
        _env_path = Path(".dbg/mov-mp4-segmentation.env")
        _url = "http://host.docker.internal:7777/event"
        _session = "mov-mp4-segmentation"
        _run_id = "pre-fix"
        if _env_path.exists():
            _content = _env_path.read_text(encoding="utf-8")
            for _line in _content.splitlines():
                if _line.startswith("DEBUG_SERVER_URL="):
                    _url = _line.split("=", 1)[1].strip() or _url
                elif _line.startswith("DEBUG_SESSION_ID="):
                    _session = _line.split("=", 1)[1].strip() or _session
                elif _line.startswith("DEBUG_RUN_ID="):
                    _run_id = _line.split("=", 1)[1].strip() or _run_id
        urllib.request.urlopen(
            urllib.request.Request(
                _url,
                data=json.dumps(
                    {
                        "sessionId": _session,
                        "runId": _run_id,
                        "hypothesisId": "D",
                        "location": "tennis_coach/segmentation.py:run_segmentation",
                        "msg": "[DEBUG] segmentation candidate summary",
                        "data": {
                            "path": str(video_path),
                            "fps": round(float(info.fps), 3),
                            "duration_sec": round(float(info.duration), 3),
                            "step": int(step),
                            "stroke_times_sec": [round(float(t), 3) for t in stroke_times],
                            "clip_count": int(len(clips)),
                            "best_reason": str(sel["reason"]),
                            "candidates": [
                                {
                                    "index": int(c.get("index", 0)),
                                    "stroke_time": round(float(c.get("stroke_time", 0.0)), 3),
                                    "complete": bool(c.get("complete", False)),
                                    "energy": round(float(c.get("energy", 0.0)), 3),
                                    "score": round(float(c.get("score", 0.0)), 3),
                                }
                                for c in sel.get("candidates", [])
                            ],
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            ),
            timeout=1.5,
        ).read()
    except Exception:
        pass
    # #endregion
    result: dict = {
        "detected_count": len(clips),
        "reason": sel["reason"],
        "candidates": sel["candidates"],
        "best": None,
        "best_clip": "",
        "keyframes": [],
    }
    best = sel["clip"]
    if best is None:
        # #region debug-point C:no-best-clip
        try:
            _env_path = Path(".dbg/missed-hit-detection.env")
            _url = "http://host.docker.internal:7777/event"
            _session = "missed-hit-detection"
            _run_id = "post-fix"
            if _env_path.exists():
                _content = _env_path.read_text(encoding="utf-8")
                for _line in _content.splitlines():
                    if _line.startswith("DEBUG_SERVER_URL="):
                        _url = _line.split("=", 1)[1].strip() or _url
                    elif _line.startswith("DEBUG_SESSION_ID="):
                        _session = _line.split("=", 1)[1].strip() or _session
                    elif _line.startswith("DEBUG_RUN_ID="):
                        _run_id = _line.split("=", 1)[1].strip() or _run_id
            urllib.request.urlopen(
                urllib.request.Request(
                    _url,
                    data=json.dumps(
                        {
                            "sessionId": _session,
                            "runId": _run_id,
                            "hypothesisId": "B",
                            "location": "tennis_coach/segmentation.py:run_segmentation",
                            "msg": "[DEBUG] segmentation returned no best clip",
                            "data": {
                                "video_path": str(video_path),
                                "duration_sec": round(float(info.duration), 3),
                                "fps": round(float(info.fps), 3),
                                "step": int(step),
                                "detected_count": int(len(clips)),
                                "reason": str(sel["reason"]),
                            },
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=1.5,
            ).read()
        except Exception:
            pass
        # #endregion
        return result
    # 触球精化:能量峰偏早 0.2~0.9s → 腕速峰定挥拍中心 → 候选窗内裁决触球/前挥
    contact_pick_mode = normalize_contact_pick_mode()
    refine_method = None
    t_peak: float | None = None
    t_preswing: float | None = None
    fusion_trace: dict | None = None
    try:
        t_peak = refine_contact_by_pose(video_path, best["stroke_time"])
    except Exception:  # noqa: BLE001 未安装 ultralytics/推理失败时沿用能量峰
        t_peak = None
    if t_peak is not None:
        refine_method = "pose"
        best["stroke_time_raw"] = best["stroke_time"]
        # 候选窗帧时刻(原视频时间轴,帧级);腕速峰深处随挥段,窗口需前移加宽
        t0 = max(0.0, t_peak - CONTACT_CANDIDATE_BEFORE_S)
        t1 = t_peak + CONTACT_CANDIDATE_AFTER_S
        cand_times = [round(i / info.fps, 3) for i in range(int(t0 * info.fps), int(t1 * info.fps) + 1)]
        pose_points: dict = {}
        try:
            pose_points = collect_pose_points(video_path, cand_times)
        except Exception:  # noqa: BLE001 姿态失败时退回整帧
            pose_points = {}
        # 几何兜底锚点:前脚踩地后 1 帧(比腕速峰更贴近触球),再退 t_peak-0.05
        t_plant = None
        try:
            t_plant = find_front_foot_plant(pose_points, t_peak)
        except Exception:  # noqa: BLE001
            t_plant = None
        if t_plant is not None:
            best["foot_plant_time"] = round(float(t_plant), 3)
        if t_plant is not None:
            t_contact = round(min(t_plant + 1.0 / info.fps, t_peak), 3)
            refine_method = "pose+footplant"
        else:
            t_contact = round(max(0.0, t_peak - CONTACT_FALLBACK_EARLIER_S), 3)
        t_vlm_contact: float | None = None
        t_vlm_preswing: float | None = None
        vlm_contact_confidence: float | None = None
        vlm_contact_trusted = False
        t_preswing = None
        if callable(keyframe_picker) and len(cand_times) >= 3:
            wrist_centers = {
                t: (int(v["wrist"][0]), int(v["wrist"][1])) for t, v in pose_points.items() if "wrist" in v
            }
            try:
                picked = keyframe_picker(Path(video_path), cand_times, wrist_centers=wrist_centers)
            except Exception:  # noqa: BLE001 VLM 失败走几何兜底
                picked = None
            if isinstance(picked, dict) and picked.get("contact") is not None:
                try:
                    t_c = float(picked["contact"])
                    t_p = picked.get("preswing")
                    t_p = float(t_p) if t_p is not None else None
                    raw_confidence = picked.get("confidence")
                    vlm_contact_confidence = float(raw_confidence) if raw_confidence is not None else 0.0
                except (TypeError, ValueError):
                    t_c, t_p = None, None
                    vlm_contact_confidence = 0.0
                vlm_contact_confidence = max(0.0, min(1.0, float(vlm_contact_confidence)))
                if t_c is not None and t0 - 0.05 <= t_c <= t1 + 0.05:
                    # VLM 选到候选窗首/尾帧 ⇒ 窗外还有更优解,信号不足,保留几何锚点
                    if abs(t_c - cand_times[0]) < 1e-3 or abs(t_c - cand_times[-1]) < 1e-3:
                        pass
                    elif vlm_contact_confidence >= VLM_CONTACT_CONFIDENCE_TRUST_THRESHOLD:
                        t_vlm_contact = round(t_c, 3)
                        vlm_contact_trusted = True
                        if t_p is not None and 0.0 <= t_p < t_vlm_contact:
                            t_vlm_preswing = round(t_p, 3)
        fused_contact: float | None = None
        if contact_pick_mode in {"fusion", "vlm_priority"}:
            fused_contact, fusion_trace = fuse_contact_time(
                cand_times,
                pose_points,
                info.fps,
                raw_stroke_time=float(best["stroke_time_raw"]),
                swing_peak_time=float(t_peak),
                plant_time=t_plant,
                vlm_contact_time=t_vlm_contact,
            )
        if contact_pick_mode == "pure_vlm":
            if t_vlm_contact is not None:
                t_contact = t_vlm_contact
                refine_method = "pose+pure_vlm"
                if t_vlm_preswing is not None:
                    t_preswing = t_vlm_preswing
            else:
                refine_method = "pose+pure_vlm_fallback"
        elif contact_pick_mode == "vlm_priority":
            if t_vlm_contact is not None:
                t_contact = t_vlm_contact
                refine_method = "pose+vlm_priority"
                if t_vlm_preswing is not None:
                    t_preswing = t_vlm_preswing
            elif fused_contact is not None:
                t_contact = round(float(fused_contact), 3)
                refine_method = "pose+fusion"
        else:
            if fused_contact is not None:
                t_contact = round(float(fused_contact), 3)
                refine_method = "pose+fusion" if t_vlm_contact is None else "pose+fusion+vlm"
            elif t_vlm_contact is not None:
                t_contact = t_vlm_contact
                refine_method = "pose+vlm"
                if t_vlm_preswing is not None:
                    t_preswing = t_vlm_preswing
        if t_preswing is None:
            t_preswing = round(max(0.0, t_contact - PRESWING_FALLBACK_OFFSET_S), 3)
        best["stroke_time"] = t_contact
        best["start"] = round(max(0.0, t_contact - CLIP_BEFORE), 3)
        best["end"] = round(min(info.duration, t_contact + CLIP_AFTER), 3)
    best_path = task_dir / "best_clip.mp4"
    exported = export_clip(video_path, best, best_path)
    # 关键帧从原视频抽(触球锚点时刻在原视频时间轴上,已精化)
    kfs = extract_five_keyframes(
        video_path, best["stroke_time"], task_dir / "five_keyframes", info.duration, preswing_time=t_preswing
    )
    best_out = {
        "index": int(best["index"]),
        "stroke_time": float(best["stroke_time"]),
        "start": float(best["start"]),
        "end": float(best["end"]),
    }
    if refine_method:
        best_out["stroke_time_raw"] = float(best["stroke_time_raw"])
        best_out["refine_method"] = refine_method
        best_out["contact_pick_mode"] = contact_pick_mode
        best_out["vlm_contact_confidence_trust_threshold"] = float(VLM_CONTACT_CONFIDENCE_TRUST_THRESHOLD)
        if t_peak is not None:
            best_out["stroke_time_peak"] = float(t_peak)
        if t_preswing is not None:
            best_out["preswing_time"] = float(t_preswing)
        if "foot_plant_time" in best:
            best_out["foot_plant_time"] = float(best["foot_plant_time"])
        if vlm_contact_confidence is not None:
            best_out["vlm_contact_confidence"] = float(vlm_contact_confidence)
            best_out["vlm_contact_trusted"] = bool(vlm_contact_trusted)
        if t_vlm_contact is not None:
            best_out["vlm_contact_time"] = float(t_vlm_contact)
        if t_vlm_preswing is not None:
            best_out["vlm_preswing_time"] = float(t_vlm_preswing)
        if fusion_trace:
            best_out["fusion"] = fusion_trace
    result["best"] = best_out
    result["best_clip"] = str(exported) if exported else ""
    result["keyframes"] = kfs
    return result
