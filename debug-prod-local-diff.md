# Debug Session: prod-local-diff
- **Status**: [OPEN]
- **Issue**: 生产任务 `add54bfe202245cc8b68c6cda3ce6ff6` 与本地 Docker 任务 `analysis_tasks/a53cf0976e134af2a5deab0dc39db500` 使用同一视频却出现不同分析结果。
- **Debug Server**: Pending
- **Log File**: .dbg/trae-debug-log-prod-local-diff.ndjson

## Reproduction Steps
1. 对比生产任务目录 `add54bfe202245cc8b68c6cda3ce6ff6` 与本地任务目录 `analysis_tasks/a53cf0976e134af2a5deab0dc39db500` 的 `task.json`、`five_keyframes.json` 和视频产物。
2. 对比两边视频元数据、最佳片段、关键帧数量与切分候选。
3. 如静态证据不足，再补运行时日志插桩并复现。

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | 两个任务实际输入的视频文件或视频元数据不同 | High | Low | Rejected（原始 MOV 完全一致） |
| B | 两个任务在切分阶段已经分叉，后续只是放大差异 | High | Low | Confirmed |
| C | 生产与本地的环境参数、镜像版本或 ffmpeg 转码结果不同，导致同视频不同结果 | Medium | Low | Confirmed（需补生产运行环境信息才能精确到参数/版本） |
| D | 生产任务未走当前“统一分析输入”逻辑，本地已走新逻辑 | High | Medium | Inconclusive（生产产物存在 analysis_input.mp4，说明大概率已走统一入口） |

## Log Evidence
- 原始输入一致：
  - `add54.../original.mov` 与 `analysis_tasks/a53.../original.mov` 的 `sha256` 完全一致：
    `0fc46b5fce0b485e037f04f0d52e1ada0480c23ca79d84eed2160fcd1170a243`
- 标准化后视频不一致：
  - 生产目录 `analysis_input.mp4`：`sha256=f74d57abd9feadb79e0b6cab35e6a8c10de8a8a2d65ca2d6db235bc6e9496811`
  - 本地目录 `analysis_input.mp4`：`sha256=ed03882a3c824f6392102236358b3c8d8d6a9b8bbdb1fe6e4e19dcbe99216fe6`
  - 两者元数据相同：1080x1920, 30fps, 4.1s, 123 frames
  - 但抽样帧仍存在稳定微差：0.5~4.0 秒采样点灰度相关系数约 `0.997~0.998`，MAD 约 `1.23~1.69`
- 切分结果已在 `five_keyframes.json` 层分叉：
  - 生产任务：`detected_count=1`，仅保留尾部候选 `4.033s`，`best_clip` 时长约 `1.267s`
  - 本地任务：`detected_count=2`，选中前段完整窗口 `1.033s~3.733s`，`best_clip` 时长约 `2.7s`
- 本地任务日志明确走了当前统一入口：
  - `task_a53...log` 中存在 `analysis_video_standardize_start`
  - `analysis_video_standardize_complete`
  - `classification_result ... analysis_input=/app/analysis_tasks/a53.../analysis_input.mp4`
  - `segmentation_complete ... detected_strokes=2`
- 生产目录只有产物，没有对应本地日志，说明目前只能从静态证据推断，尚缺生产环境当时的镜像版本、ffmpeg 版本和实际 `.env` 快照。

## Verification Conclusion
- 这两个任务的**原始输入视频是同一个文件**，问题不在上传文件本身。
- 分叉发生在“统一标准化视频 `analysis_input.mp4` 之后”的切分阶段：
  - 标准化后视频虽然元数据一致，但文件内容并不完全一致；
  - 切分器对这种细小像素/时间序列差异较敏感，最终导致生产任务前段峰值未过阈值，只剩尾部截断候选，本地任务则保留了前段完整窗口。
- 当前最合理的根因是：
  1. 生产与本地运行时环境并不完全一致（镜像版本、ffmpeg/libx264 构建、或关键参数）；
  2. 这类细小差异被当前阈值敏感的切分逻辑放大，最终形成 `1 次截断候选 vs 2 次候选且前段完整` 的明显分叉。
- 若要把结论从“高概率原因”推进到“确定根因”，下一步需要补生产机上的：
  - `ffmpeg -version`
  - 任务对应日志中 `analysis_video_standardize_* / segmentation_complete`
  - 运行时环境变量快照

## Additional Evidence (Production image inspect)
- 用户提供的生产镜像 `docker image inspect` 显示：
  - `Id=sha256:df82363ee5e9f299475e7d6992700b8c90c88d1b0d94d19b104443d7ff140377`
  - `Architecture=amd64`
  - `Os=linux`
  - `Created=2026-11-27T01:02:11.1596405Z`
- 该镜像 ID 与本地当前镜像一致，说明：
  - **生产与本地使用的是同一份镜像内容**
  - 不是“镜像没更新”或“代码版本不同”导致的分叉
- 但这份 `image inspect` 仍然**不能**证明运行时环境完全一致，因为它展示的是镜像内置配置，不包含通过 compose/container 注入后的完整运行时环境：
  - 仍需补生产容器实际 `env`
  - 仍需补生产任务对应日志
  - 仍需补生产容器内 `ffmpeg -version`

## Additional Evidence (Production ffmpeg)
- 用户提供的生产容器命令：
  - `docker exec d797e3b0d494 ffmpeg -version | head -1`
  - 输出：`ffmpeg version 7.1.5-0+deb13u1`
- 该版本与本地当前容器一致。
- 因此可以继续排除：
  - **ffmpeg 主版本不同**
  - **基础镜像中 ffmpeg 软件包版本不同**
- 当前剩余高优先级方向：
  1. 同版本 ffmpeg/libx264 在不同宿主 CPU/指令集上产生了细微但可放大的转码差异；
  2. 生产任务对应日志里存在与本地不同的实际分支或参数。

## Additional Evidence (Production env)
- 用户提供的生产 `.env` 显示核心分析参数为：
  - `MODEL_DEVICE=cpu`
  - `TENNIS_LOG_LEVEL=INFO`
  - `TENNIS_LOG_RETENTION_DAYS=7`
  - `POSE_FRAME_STEP=2`
  - `POSE_MAX_FRAMES=120`
  - `ANALYSIS_API_BASE_URL=http://127.0.0.1:8010`
  - `DETECTION_THRESHOLD=0.3`
  - `YOLO_DETECTION_THRESHOLD=0.3`
  - `TENNIS_LLM_PROVIDER=token_plan`
  - `TENNIS_LLM_MODEL=qwen3.8-max`
  - `TENNIS_LLM_DISABLE_THINKING=1`
  - `TENNIS_LLM_MAX_RETRIES=3`
- 这些参数与本地当前实际运行配置一致或等价。
- 因此可以进一步排除：
  - **核心分析参数配置不一致导致结果分叉**
  - **LLM provider/model/thinking 开关差异导致的主路径分叉**
- 仍需注意：
  - 用户贴出的 `TOKEN_PLAN_BASE_URL` / `AI_WEBHOOK_URL` 外层带反引号，这更像聊天格式；若生产 `.env` 文件里真的包含反引号，会影响网络调用，但**不会解释当前已经发生在切分阶段的分叉**。
