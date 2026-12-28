import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Play,
  X,
  XCircle,
  ZoomIn,
} from "lucide-react";

import { fetchTextArtifact, resolveArtifactUrl } from "@/lib/api";
import type {
  AnalysisTask,
  CoachAnalysisPayload,
  CoachCheckpoint,
  CoachImprovementSegment,
  CoachSkillStatusItem,
  SummaryPayload,
} from "@/types/analysis";

type ResultPanelProps = {
  task: AnalysisTask;
};

type ScoreLevel = "excellent" | "good" | "average";

type KeyframeItem = {
  phase: string;
  time: number;
  frame?: number;
  image?: string;
};

type KeyframesManifest = {
  detected_count?: number;
  reason?: string;
  best?: { stroke_time?: number; start?: number; end?: number };
  keyframes?: KeyframeItem[];
};

const SKILL_WHITELIST = ["腿部转换", "挥拍完整度", "脚步", "下肢驱动"];

function resolveScoreLevel(score: number): ScoreLevel {
  if (score >= 90) {
    return "excellent";
  }
  if (score >= 60) {
    return "good";
  }
  return "average";
}

const SCORE_LABEL: Record<ScoreLevel, string> = {
  excellent: "优秀",
  good: "良好",
  average: "一般",
};

function parseJsonPayload<T>(text?: string): T | null {
  if (!text) {
    return null;
  }
  try {
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

function formatTimestamp(value?: number): string {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "--";
  }
  return `${value.toFixed(2)}s`;
}

function normalizeSkillName(name: string): string {
  if (/下肢|驱动/.test(name)) {
    return "下肢驱动";
  }
  if (/腿部|蹬转|转换/.test(name)) {
    return "腿部转换";
  }
  if (/挥拍|完整|随挥/.test(name)) {
    return "挥拍完整度";
  }
  if (/脚步|步法|站位|分腿|垫步/.test(name)) {
    return "脚步";
  }
  return name;
}

function CheckpointIcon({ status }: { status?: CoachCheckpoint["status"] }) {
  return status === "good" ? (
    <CheckCircle2 className="size-3.5 md:size-4" />
  ) : (
    <XCircle className="size-3.5 md:size-4" />
  );
}

function KeyframeLightbox({
  taskId,
  keyframes,
  index,
  onClose,
  onNavigate,
}: {
  taskId: string;
  keyframes: KeyframeItem[];
  index: number;
  onClose: () => void;
  onNavigate: (next: number) => void;
}) {
  const kf = keyframes[index];

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      } else if (event.key === "ArrowLeft" && index > 0) {
        onNavigate(index - 1);
      } else if (event.key === "ArrowRight" && index < keyframes.length - 1) {
        onNavigate(index + 1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [index, keyframes.length, onClose, onNavigate]);

  if (!kf) {
    return null;
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm md:p-8"
      onClick={onClose}
    >
      <div
        className="relative flex w-full max-w-3xl flex-col items-center gap-3"
        onClick={(event) => event.stopPropagation()}
      >
        <button
          type="button"
          onClick={onClose}
          className="absolute -top-1 right-0 z-10 flex size-9 items-center justify-center rounded-full bg-white/10 text-white transition hover:bg-white/25 md:-top-2 md:size-10"
          aria-label="关闭大图"
        >
          <X className="size-5 md:size-6" />
        </button>

        <div className="relative flex w-full items-center justify-center">
          {index > 0 ? (
            <button
              type="button"
              onClick={() => onNavigate(index - 1)}
              className="absolute left-0 z-10 flex size-10 items-center justify-center rounded-full bg-white/10 text-white transition hover:bg-white/25 md:size-12"
              aria-label="上一帧"
            >
              <ChevronLeft className="size-6 md:size-7" />
            </button>
          ) : null}
          <img
            src={resolveArtifactUrl(taskId, `keyframe_${index + 1}`)}
            alt={`${kf.phase}关键帧大图`}
            className="max-h-[72vh] w-auto max-w-full rounded-2xl object-contain shadow-2xl"
          />
          {index < keyframes.length - 1 ? (
            <button
              type="button"
              onClick={() => onNavigate(index + 1)}
              className="absolute right-0 z-10 flex size-10 items-center justify-center rounded-full bg-white/10 text-white transition hover:bg-white/25 md:size-12"
              aria-label="下一帧"
            >
              <ChevronRight className="size-6 md:size-7" />
            </button>
          ) : null}
        </div>

        <div className="rounded-full bg-white/10 px-4 py-2 text-center text-sm text-white md:text-base">
          <span className="font-medium">{kf.phase}</span>
          <span className="ml-3 text-white/70">{formatTimestamp(kf.time)}</span>
          <span className="ml-3 text-white/50">
            {index + 1} / {keyframes.length}
          </span>
        </div>
      </div>
    </div>
  );
}

export function ResultPanel({ task }: ResultPanelProps) {
  const [analysisText, setAnalysisText] = useState(task.result.kimiAnalysis || "");
  const [summaryTextRaw, setSummaryTextRaw] = useState(task.result.summaryText || "");
  const [keyframeManifest, setKeyframeManifest] = useState<KeyframesManifest | null>(null);
  const [enlargedKfIndex, setEnlargedKfIndex] = useState<number | null>(null);
  const [loadedVideos, setLoadedVideos] = useState<{ original: boolean; pose: boolean }>({
    original: false,
    pose: false,
  });
  const [expandedVideos, setExpandedVideos] = useState<{ original: boolean; pose: boolean }>({
    original: false,
    pose: false,
  });
  const originalVideoUrl =
    task.artifacts.original_video_mp4
      ? resolveArtifactUrl(task, "original_video_mp4")
      : task.artifacts.original_video
        ? resolveArtifactUrl(task, "original_video")
        : "";
  const poseVideoUrl = task.artifacts.pose_video ? resolveArtifactUrl(task, "pose_video") : "";

  const summaryUrl = resolveArtifactUrl(task, "summary");
  const kimiUrl = resolveArtifactUrl(task, "kimi_result");
  const keyframesUrl = resolveArtifactUrl(task, "five_keyframes");

  const summary = useMemo(
    () => task.result.summaryStructured ?? parseJsonPayload<SummaryPayload>(summaryTextRaw),
    [summaryTextRaw, task.result.summaryStructured],
  );
  const coachAnalysis = useMemo(
    () => task.result.kimiStructured ?? parseJsonPayload<CoachAnalysisPayload>(analysisText),
    [analysisText, task.result.kimiStructured],
  );
  void summary;

  const score = Math.max(0, Math.min(100, Math.round(coachAnalysis?.overview?.score ?? 0)));
  const scoreLevel = resolveScoreLevel(score);
  const coreAdvice = coachAnalysis?.overview?.coach_advice || "模型尚未生成核心建议。";
  const classificationContactTimeSec = task.result.classificationContactTimeSec;
  const classificationContactTimeReason = task.result.classificationContactTimeReason;

  const segments: CoachImprovementSegment[] = useMemo(
    () => coachAnalysis?.improvements?.segments ?? [],
    [coachAnalysis],
  );

  const skillItems: CoachSkillStatusItem[] = useMemo(() => {
    const items = coachAnalysis?.skills_status?.items ?? [];
    const normalized: CoachSkillStatusItem[] = [];
    const used = new Set<string>();
    for (const item of items) {
      const canonicalName = normalizeSkillName(item.name ?? "");
      if (!SKILL_WHITELIST.includes(canonicalName) || used.has(canonicalName)) {
        continue;
      }
      used.add(canonicalName);
      normalized.push({
        ...item,
        name: canonicalName,
      });
    }
    for (const want of SKILL_WHITELIST) {
      if (!used.has(want)) {
        normalized.push({ name: want, status: "needs_work", detail: "当前数据不足，暂未评估。" });
      }
    }
    return normalized.slice(0, 4);
  }, [coachAnalysis]);

  useEffect(() => {
    let cancelled = false;
    async function loadTexts() {
      try {
        const jobs: Promise<void>[] = [];
        if (summaryUrl && !summaryTextRaw) {
          jobs.push(
            fetchTextArtifact(summaryUrl).then((text) => {
              if (!cancelled) {
                setSummaryTextRaw(text);
              }
            }),
          );
        }
        if (kimiUrl && !analysisText) {
          jobs.push(
            fetchTextArtifact(kimiUrl).then((text) => {
              if (!cancelled) {
                setAnalysisText(text);
              }
            }),
          );
        }
        if (keyframesUrl && !keyframeManifest) {
          jobs.push(
            fetchTextArtifact(keyframesUrl).then((text) => {
              if (!cancelled) {
                setKeyframeManifest(parseJsonPayload<KeyframesManifest>(text));
              }
            }),
          );
        }
        await Promise.all(jobs);
      } catch {
        // ignore
      }
    }
    if (["completed", "rejected", "failed"].includes(task.stage)) {
      void loadTexts();
    }
    return () => {
      cancelled = true;
    };
  }, [analysisText, keyframeManifest, keyframesUrl, kimiUrl, summaryTextRaw, summaryUrl, task.stage]);

  if (task.stage === "rejected") {
    return (
      <section className="report-card border-[#FDE68A] bg-[#FFFBEB] text-[#78350F]">
        <div className="mb-3.5 flex items-center gap-2.5 md:mb-4 md:gap-3">
          <AlertTriangle className="size-5 md:size-6" />
          <h2 className="text-lg font-semibold md:text-xl">判断不是网球视频，无法进行分析</h2>
        </div>
        <p className="max-w-3xl text-xs leading-6 text-[#78350F]/90 md:text-sm md:leading-7">
          {task.result.classificationReason ||
            "模型没有识别到“真人正在击打网球”的明确场景，因此系统终止了后续姿态和专项分析。"}
        </p>
        {typeof classificationContactTimeSec === "number" ? (
          <p className="mt-2 text-xs leading-6 text-[#92400E]/85 md:text-sm md:leading-7">
            分类阶段实验触球时刻: {formatTimestamp(classificationContactTimeSec)}
            {classificationContactTimeReason ? `，${classificationContactTimeReason}` : ""}
          </p>
        ) : null}
      </section>
    );
  }

  const overviewClass =
    scoreLevel === "excellent"
      ? "status-excellent"
      : scoreLevel === "good"
        ? "status-good"
        : "status-average";

  return (
    <section className="grid gap-5 md:gap-7">
      {keyframeManifest?.keyframes?.length && enlargedKfIndex != null ? (
        <KeyframeLightbox
          taskId={task.taskId}
          keyframes={keyframeManifest.keyframes}
          index={Math.min(enlargedKfIndex, keyframeManifest.keyframes.length - 1)}
          onClose={() => setEnlargedKfIndex(null)}
          onNavigate={setEnlargedKfIndex}
        />
      ) : null}
      <section
        className="rounded-2xl border border-[#ECECF1] bg-white p-5 shadow-sm md:rounded-[32px] md:p-8"
        style={{
          background:
            "linear-gradient(135deg, #ffffff 0%, #f5f3ff 60%, #fbf7ff 100%)",
        }}
      >
        <div className="flex flex-col gap-5 md:gap-7 md:[flex-direction:row] md:items-stretch md:justify-between">
          <div className="flex flex-col items-start gap-3 md:gap-4">
            <span
              className={`rounded-full px-3 py-1.5 text-xs font-medium md:px-4 md:py-1.5 md:text-sm ${overviewClass}`}
            >
              {SCORE_LABEL[scoreLevel]}
            </span>
            <div className="flex items-end gap-2 md:gap-3">
              <span className="text-[64px] leading-none text-[#333333] md:text-[96px]">
                {score}
              </span>
              <span className="pb-2 text-xs text-[#666666] md:pb-3 md:text-base">/100</span>
            </div>
          </div>
          <div className="min-w-0 flex-1 rounded-2xl border border-[#ECECF1] bg-white/80 p-4 md:min-w-[280px] md:rounded-[24px] md:p-6">
            <p className="mb-2 text-xs font-medium text-[#7F68FF] md:mb-3 md:text-sm">核心建议</p>
            <p className="text-sm leading-7 text-[#333333] md:text-base md:leading-8">
              {coreAdvice}
            </p>
          </div>
        </div>
      </section>

      <section className="report-card">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 md:mb-6">
          <h3 className="text-lg font-semibold text-[#333333] md:text-xl">关键动作</h3>
          <div className="text-right text-xs text-[#666666] md:text-sm">
            {keyframeManifest?.best?.stroke_time != null ? (
              <p>
                触球时刻 {formatTimestamp(keyframeManifest.best.stroke_time)}
                {keyframeManifest.detected_count
                  ? ` · 检测到 ${keyframeManifest.detected_count} 次击球,已选最完整一次`
                  : ""}
              </p>
            ) : null}
            {typeof classificationContactTimeSec === "number" ? (
              <p className="mt-1 text-[#7F68FF]">
                分类阶段实验预估: {formatTimestamp(classificationContactTimeSec)}
                {classificationContactTimeReason ? ` · ${classificationContactTimeReason}` : ""}
              </p>
            ) : null}
          </div>
        </div>

        {keyframeManifest?.keyframes?.length ? (
          <div className="mb-5 grid grid-cols-5 gap-1.5 md:mb-6 md:gap-3">
            {keyframeManifest.keyframes.map((kf, index) => {
              const isContact = kf.phase === "触球";
              return (
                <button
                  key={`kf-${kf.phase}-${index}`}
                  type="button"
                  onClick={() => setEnlargedKfIndex(index)}
                  title={`点击放大:${kf.phase}关键帧`}
                  className={`group overflow-hidden rounded-xl border bg-white text-left transition hover:-translate-y-0.5 hover:shadow-md md:rounded-[22px] ${
                    isContact ? "border-[#7F68FF] ring-2 ring-[#7F68FF]/30" : "border-[#ECECF1]"
                  }`}
                >
                  <span className="relative block">
                    <img
                      src={resolveArtifactUrl(task, `keyframe_${index + 1}`)}
                      alt={`${kf.phase}关键帧`}
                      loading="lazy"
                      className="h-20 w-full cursor-zoom-in object-cover transition group-hover:brightness-105 md:h-40"
                    />
                    <span className="absolute right-1 top-1 flex size-5 items-center justify-center rounded-full bg-black/45 text-white opacity-0 transition group-hover:opacity-100 md:size-6">
                      <ZoomIn className="size-3 md:size-4" />
                    </span>
                  </span>
                  <span className="block border-t border-[#ECECF1] px-1 py-1.5 text-center md:px-2 md:py-2">
                    <span
                      className={`block text-[11px] font-medium md:text-sm ${
                        isContact ? "text-[#7F68FF]" : "text-[#333333]"
                      }`}
                    >
                      {kf.phase}
                    </span>
                    <span className="mt-0.5 block text-[10px] text-[#999999] md:text-xs">
                      {formatTimestamp(kf.time)}
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
        ) : (
          <div className="mb-5 rounded-2xl border border-dashed border-[#D1C9FF] bg-white px-4 py-6 text-center text-xs text-[#666666] md:mb-6 md:rounded-[24px] md:text-sm">
            本次任务未生成 5 帧关键动作数据。
          </div>
        )}

        <div className="space-y-4 md:space-y-5">
          {segments.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-[#D1C9FF] bg-white px-4 py-6 text-center text-xs text-[#666666] md:rounded-[24px] md:text-sm">
              暂无关键动作的教练分析。
            </div>
          ) : (
            segments.map((segment, index) => {
              const goodCheckpoints = (segment.checkpoints ?? []).filter((c) => c.status === "good");
              const improveCheckpoints = (segment.checkpoints ?? []).filter(
                (c) => c.status !== "good",
              );
              return (
                <article
                  key={`${segment.headline}-${index}`}
                  className="rounded-2xl border border-[#ECECF1] bg-white p-4 md:rounded-[28px] md:p-6"
                >
                  <div className="mb-4 flex flex-wrap items-start justify-between gap-3 md:mb-5">
                    <div className="min-w-0 flex-1">
                      <div className="text-xs text-[#7F68FF] md:text-sm">
                        {segment.phase || "动作要点"}
                      </div>
                      <h4 className="mt-1 text-lg font-semibold text-[#333333] md:mt-1.5 md:text-xl">
                        {segment.headline || "该片段存在需要重点打磨的动作问题。"}
                      </h4>
                    </div>
                  </div>

                  {goodCheckpoints.length > 0 ? (
                    <div className="mt-4 md:mt-5">
                      <p className="mb-2.5 text-xs font-medium text-[#7F68FF] md:mb-3 md:text-sm">
                        良好 ({goodCheckpoints.length})
                      </p>
                      <div className="grid gap-2.5 md:gap-3 md:grid-cols-2">
                        {goodCheckpoints.map((checkpoint, checkpointIndex) => (
                          <div
                            key={`good-${checkpoint.name}-${checkpointIndex}`}
                            className="rounded-xl border border-[#D1C9FF]/70 bg-[#F5F3FF] p-3 text-[#4B35C7] md:rounded-[22px] md:p-4"
                          >
                            <div className="flex items-center gap-2 text-xs font-medium md:text-sm">
                              <CheckpointIcon status="good" />
                              <span>{checkpoint.name || "检查点"}</span>
                            </div>
                            <p className="mt-1.5 text-xs leading-6 text-[#4B35C7]/90 md:mt-2 md:text-sm md:leading-7">
                              {checkpoint.detail || "模型未生成说明。"}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : null}

                  {improveCheckpoints.length > 0 ? (
                    <div className="mt-4 md:mt-5">
                      <p className="mb-2.5 text-xs font-medium text-[#725400] md:mb-3 md:text-sm">
                        待提升 ({improveCheckpoints.length})
                      </p>
                      <div className="grid gap-2.5 md:gap-3 md:grid-cols-2">
                        {improveCheckpoints.map((checkpoint, checkpointIndex) => (
                          <div
                            key={`improve-${checkpoint.name}-${checkpointIndex}`}
                            className="rounded-xl border border-[#FFEDAD]/70 bg-[#FFF9E5] p-3 text-[#725400] md:rounded-[22px] md:p-4"
                          >
                            <div className="flex items-center gap-2 text-xs font-medium md:text-sm">
                              <CheckpointIcon status="bad" />
                              <span>{checkpoint.name || "检查点"}</span>
                            </div>
                            <p className="mt-1.5 text-xs leading-6 text-[#725400]/90 md:mt-2 md:text-sm md:leading-7">
                              {checkpoint.detail || "模型未生成说明。"}
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </article>
              );
            })
          )}
        </div>
      </section>

      <section className="report-card">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 md:mb-6">
          <h3 className="text-lg font-semibold text-[#333333] md:text-xl">技术项</h3>
        </div>
        <div className="grid gap-3 md:gap-4 md:grid-cols-3">
          {skillItems.map((item, index) => {
            const isImprove = item.status === "needs_work";
            return (
              <div
                key={`skill-${item.name}-${index}`}
                className={`rounded-2xl border p-4 md:rounded-[26px] md:p-5 ${
                  isImprove
                    ? "border-[#FFEDAD]/70 bg-[#FFF9E5]"
                    : "border-[#C9EF9B]/70 bg-[#F0FFD9]"
                }`}
              >
                <div className="flex items-center justify-between gap-3">
                  <h4 className="text-base font-semibold text-[#333333] md:text-lg">{item.name}</h4>
                  <span
                    className={`rounded-full px-2.5 py-1 text-[10px] md:px-3 md:text-xs ${
                      isImprove ? "status-improve" : "status-average"
                    }`}
                  >
                    {isImprove ? "待提升" : "一般"}
                  </span>
                </div>
                <p
                  className={`mt-2.5 text-xs leading-6 md:mt-3 md:text-sm md:leading-7 ${
                    isImprove ? "text-[#725400]" : "text-[#294C11]"
                  }`}
                >
                  {item.detail || "模型未生成说明。"}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {originalVideoUrl || poseVideoUrl ? (
        <section className="report-card">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 md:mb-6">
            <h3 className="text-lg font-semibold text-[#333333] md:text-xl">视频对照</h3>
            <p className="text-xs text-[#666666] md:text-sm">点击后再加载视频，便于节省首屏等待时间</p>
          </div>
          <div className="grid gap-4 md:gap-5 md:grid-cols-2">
            {originalVideoUrl ? (
              <article className="overflow-hidden rounded-2xl border border-[#ECECF1] bg-white shadow-sm md:rounded-[28px]">
                <button
                  type="button"
                  onClick={() =>
                    setExpandedVideos((prev) => ({ ...prev, original: !prev.original }))
                  }
                  className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-[#FAFAFC] md:px-5"
                >
                  <div>
                    <h4 className="text-base font-semibold text-[#333333] md:text-lg">原视频</h4>
                    <p className="mt-1 text-xs text-[#666666] md:text-sm">点击展开后查看原始击球画面</p>
                  </div>
                  <span className="flex size-8 items-center justify-center rounded-full bg-[#F5F3FF] text-[#7F68FF]">
                    <ChevronDown
                      className={`size-4 transition-transform ${
                        expandedVideos.original ? "rotate-180" : ""
                      }`}
                    />
                  </span>
                </button>
                  {expandedVideos.original ? (
                    <div className="border-t border-[#ECECF1] bg-[radial-gradient(circle_at_top,_#f5f3ff_0%,_#f8f7ff_36%,_#f4f4f8_100%)] px-3 py-4 md:px-4 md:py-5">
                    {loadedVideos.original ? (
                      <video
                        key={originalVideoUrl}
                        src={originalVideoUrl}
                        controls
                        preload="metadata"
                        playsInline
                          className="mx-auto aspect-[9/16] w-full max-w-[240px] rounded-[24px] border border-white/80 bg-[#0f1115] object-contain shadow-[0_18px_40px_rgba(86,72,171,0.18)] md:max-w-[280px]"
                      >
                        你的浏览器暂不支持视频播放。
                      </video>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setLoadedVideos((prev) => ({ ...prev, original: true }))}
                          className="mx-auto flex aspect-[9/16] w-full max-w-[240px] flex-col items-center justify-center gap-3 rounded-[24px] border border-white/80 bg-[linear-gradient(180deg,_#2d235d_0%,_#16122c_100%)] px-6 text-white shadow-[0_18px_40px_rgba(86,72,171,0.18)] transition hover:brightness-105 md:max-w-[280px]"
                      >
                        <span className="flex size-14 items-center justify-center rounded-full bg-white/12">
                          <Play className="ml-0.5 size-7" />
                        </span>
                        <span className="text-sm font-medium md:text-base">点击加载原视频</span>
                      </button>
                    )}
                  </div>
                ) : null}
              </article>
            ) : null}

            {poseVideoUrl ? (
              <article className="overflow-hidden rounded-2xl border border-[#ECECF1] bg-white shadow-sm md:rounded-[28px]">
                <button
                  type="button"
                  onClick={() => setExpandedVideos((prev) => ({ ...prev, pose: !prev.pose }))}
                  className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-[#FAFAFC] md:px-5"
                >
                  <div>
                    <h4 className="text-base font-semibold text-[#333333] md:text-lg">姿态可视化视频</h4>
                    <p className="mt-1 text-xs text-[#666666] md:text-sm">点击展开后查看关键点与骨架的动态效果</p>
                  </div>
                  <span className="flex size-8 items-center justify-center rounded-full bg-[#F5F3FF] text-[#7F68FF]">
                    <ChevronDown
                      className={`size-4 transition-transform ${
                        expandedVideos.pose ? "rotate-180" : ""
                      }`}
                    />
                  </span>
                </button>
                  {expandedVideos.pose ? (
                    <div className="border-t border-[#ECECF1] bg-[radial-gradient(circle_at_top,_#f5f3ff_0%,_#f8f7ff_36%,_#f4f4f8_100%)] px-3 py-4 md:px-4 md:py-5">
                    {loadedVideos.pose ? (
                      <video
                        key={poseVideoUrl}
                        src={poseVideoUrl}
                        controls
                        preload="metadata"
                        playsInline
                          className="mx-auto aspect-[9/16] w-full max-w-[240px] rounded-[24px] border border-white/80 bg-[#0f1115] object-contain shadow-[0_18px_40px_rgba(86,72,171,0.18)] md:max-w-[280px]"
                      >
                        你的浏览器暂不支持视频播放。
                      </video>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setLoadedVideos((prev) => ({ ...prev, pose: true }))}
                          className="mx-auto flex aspect-[9/16] w-full max-w-[240px] flex-col items-center justify-center gap-3 rounded-[24px] border border-white/80 bg-[linear-gradient(180deg,_#2d235d_0%,_#16122c_100%)] px-6 text-white shadow-[0_18px_40px_rgba(86,72,171,0.18)] transition hover:brightness-105 md:max-w-[280px]"
                      >
                        <span className="flex size-14 items-center justify-center rounded-full bg-white/12">
                          <Play className="ml-0.5 size-7" />
                        </span>
                        <span className="text-sm font-medium md:text-base">点击加载姿态视频</span>
                      </button>
                    )}
                  </div>
                ) : null}
              </article>
            ) : null}
          </div>
        </section>
      ) : null}
    </section>
  );
}
