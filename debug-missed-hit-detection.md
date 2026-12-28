# Debug Session: missed-hit-detection
- **Status**: [OPEN]
- **Issue**: `/Users/lian/original.mp4` 这个网球视频未检测到击球动作，需要定位是分类、切分、姿态还是后续分析链路导致。
- **Debug Server**: Not started yet
- **Log File**: .dbg/trae-debug-log-missed-hit-detection.ndjson

## Reproduction Steps
1. 使用现有分析链路对 `/Users/lian/original.mp4` 运行一次完整分析。
2. 检查分类结果、切分结果、关键帧与日志，确认“未检测到击球”发生在哪个阶段。
3. 如现有日志不足，再补最小化插桩并复现一次。

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | 视频在分类阶段被误判为非网球击打视频，导致后续切分未正常执行 | Medium | Low | Rejected: 服务返回 `isTennisVideo=true` 且识别为 `double_backhand` |
| B | 本地运动峰值检测没有形成足够明显的能量峰，切分阶段返回 0 次击球 | High | Low | Confirmed: `detected_count=0`，且最高 ratio 仅 `1.49 < 1.8` |
| C | 视频里击球动作存在，但窗口被首尾裁切或运动节奏异常，导致最佳片段评分落空 | Medium | Medium | Rejected: 实际没有进入候选 clip 选择，卡在峰值检测之前 |
| D | 姿态/人体检测在关键时段丢人，后续 refine/contact 结果退化，最终表现成未检测到击球 | Medium | Medium | Rejected: 姿态阶段之前切分已返回 0 次击球 |
| E | 输入视频编码、帧率或时长异常，导致抽帧/时间轴换算偏移，击球时刻落到了错误位置 | Low | Low | Rejected: OpenCV 可正常读取，fps≈25.83，时长 3.6s，时间轴正常 |

## Log Evidence
- 视频元信息：`fps=25.83`，`duration=3.6s`，`frames=93`。
- 服务分类阶段返回：`isTennisVideo=true`，`classificationStrokeStyle=double_backhand`。
- `analysis_tasks/3eb35f33a7f84d85ab5eee0f8eab4cfe/five_keyframes/five_keyframes.json`：
  - `detected_count: 0`
  - `reason: 未检测到击球动作`
- 运行时阈值复算（容器内同环境）：
  - `RATIO_THRESHOLD=1.8`
  - `MIN_ENERGY=250`
  - `abs_gate=2756.7`
  - 全片最高 `ratio=1.49`，发生在 `0.813s`
  - 真实击球附近 `1.471s` 的 `ratio=1.124`
- 关键帧人工检查：
  - `0.813s` 为明显引拍/加载
  - `1.471s` 左右出现实际来球接触区间
  - `1.742s` 已进入随挥

## Verification Conclusion
- 根因已定位：此视频存在有效双反击球，但 `tennis_coach/segmentation.py` 中基于“相对滚动基线倍数”的峰值阈值过高（`1.8`），导致引拍峰也未过阈值，真实触球更低，于是切分阶段直接返回 0 次击球。
- 已实施修复：
  - 保留严格 ratio 检测作为第一层。
  - 当严格检测无候选时，启用回退策略：`fallback_ratio_threshold=1.3`、`fallback_min_interval=0.8s`、`fallback_prominence=0.15`。
  - 这样短视频里的“引拍峰 + 完整挥拍峰”可以同时进入候选，后续由 best clip 评分优先选完整窗口。
- Post-fix 结果：
  - 调试日志显示 `accepted_count` 从 `0` 提升到 `2`，候选时刻为 `0.813s` 与 `1.742s`。
  - `five_keyframes.json` 从 `detected_count: 0` 变为 `detected_count: 2`，并成功生成 `best_clip.mp4`、`pose_sequence.txt`、`pose_visualized.mp4` 与关键帧文件。
  - 任务 `5c6e268a0beb46ee9c50f4441750c4fc` 已完整跑到 `completed`。
- 当前状态：修复已生效，但调试插桩仍保留，等待用户确认后再清理。
