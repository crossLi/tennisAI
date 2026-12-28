# Debug Session: mov-mp4-segmentation
- **Status**: [OPEN]
- **Issue**: 同一条网球视频在电脑端保存为 `.mp4`、手机端上传保存为 `.mov` 后，分析结果差异很大，主要差异集中在击球切分阶段。
- **Debug Server**: Pending
- **Log File**: .dbg/trae-debug-log-mov-mp4-segmentation.ndjson

## Reproduction Steps
1. 对比 `/Users/lian/original.mov` 与 `/Users/lian/Documents/code/tennis-analysis/tennis_vitpose/analysis_tasks/3f6be64e79b94aadbcc1035042b81094/original.mp4` 的媒体元数据。
2. 对比两者进入切分阶段前后的产物与任务结果。
3. 如需进一步确认，在不改业务逻辑的前提下增加切分阶段插桩并分别复现。

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | `.mov` 与 `.mp4` 的 fps/time_base/start_time 不同，导致切分采样点偏移 | High | Low | Confirmed |
| B | 两个封装解码出的像素序列存在差异，运动峰值曲线被阈值放大 | High | Medium | Confirmed |
| C | `.mov` 触发了不同预处理/转码分支，进入切分的不是同一帧序列 | Medium | Medium | Rejected |
| D | 切分逻辑本身对边缘样本敏感，封装差异只是在阈值附近放大结果 | High | Medium | Confirmed |

## Log Evidence
- OpenCV 元数据对比：
  - `.mov`: 1080x1920, 133 帧, 27.786 fps, 4.787s
  - `.mp4`: 720x1280, 123 帧, 30.0 fps, 4.100s
- 阈值日志：
  - `.mp4` 严格阈值检出 2 个候选：1.6s / 4.033s，accepted_count=2
  - `.mov` 严格阈值仅检出 1 个候选：4.355s，accepted_count=1
- 任务产物：
  - `.mp4` 生成完整 5 张关键帧，best clip 为 1.067s-3.767s
  - `.mov` 只有 2 张关键帧，best clip 为 3.155s-4.787s，因候选贴近尾部被判定为边界截断
- 画面相似度：
  - 在 1/2/3/4 秒采样点，两文件灰度相关系数约 0.92-0.94，说明内容高度相似，但并非逐帧一致
- 文件差异：
  - `.mov` 大小约 5.24MB，`.mp4` 大小约 0.42MB，说明 `.mp4` 为明显重编码版本
- 2026-11-27 新一轮统一化验证补充证据：
  - 本地源码 [`app.py`](file:///Users/lian/Documents/code/tennis-analysis/tennis_vitpose/app.py#L985-L1043) 已包含 `prepare_standardized_analysis_video()`、`analysis_video_standardize_start` 和新阶段文案 `正在统一视频格式并判断是否为网球击打视频`。
  - 运行中容器 `/app/app.py` 只命中旧文案 `正在用多模态大模型判断是否为网球击打视频`，未命中新函数/新日志关键字。
  - 新任务日志：
    - `logs/task_d079fa73679642d78f7539c94db5b7df.log`
    - `logs/task_fd339bca9e3f4e9583a2debcd8824137.log`
    均未出现 `analysis_video_standardize_start/complete/failed_use_original` 事件。
  - 结论：问题不在于“标准化函数执行失败”，而在于**当前实际处理任务的容器仍运行旧版代码，统一逻辑尚未真正部署生效**。

## Verification Conclusion
根因不是“同一文件不同扩展名”，而是“同一内容的两份不同编码/不同时间轴视频”进入了一个对 fps、时长、分辨率和运动峰阈值都敏感的切分器。

其中最关键的运行时差异是：
1. `.mov` 和 `.mp4` 的时长、帧率、分辨率都不同；
2. 切分日志显示 `.mp4` 在 1.6s 能过严格阈值，而 `.mov` 前段峰值没有过阈值，只剩 4.355s 尾部峰；
3. `.mov` 因最终候选落在尾部，`build_clips/select_best_clip` 只能得到一个被视频边界截断的窗口，所以后续只抽出 2 张关键帧，结果自然与 `.mp4` 差很多。
4. 当前“统一分析输入”的第一版代码虽然已写入工作区，但运行中的 Docker 容器仍是旧版 `app.py`，所以本轮验证还不能代表统一方案本身的效果；必须先重建并重启服务后再做回归。

## Post-fix Verification (2026-11-27)
- 操作：
  1. `docker compose up -d --build`
  2. `docker compose up -d --force-recreate`
  3. 重新提交两个样本：
     - `3943067ef9ce4693908ced6cf908f0a7` (`1385_1795707466.mp4`)
     - `e12d8a197e084aae99be76efaa9afa14` (`original.mov`)
- 关键证据：
  - 两个新任务日志都出现了 `analysis_video_standardize_start` 和 `analysis_video_standardize_complete`。
  - 两个任务目录都真实生成了 `analysis_input.mp4`。
  - 标准化后元数据：
    - `3943067ef9ce4693908ced6cf908f0a7/analysis_input.mp4`: 720x1280, 30fps, 4.100s, 123 frames
    - `e12d8a197e084aae99be76efaa9afa14/analysis_input.mp4`: 1080x1920, 30fps, 4.100s, 123 frames
  - 切分结果已收敛：
    - MP4: `detected_count=2`, `best.start=1.067`, `best.end=3.767`, `stroke_time=2.267`
    - MOV: `detected_count=2`, `best.start=1.033`, `best.end=3.733`, `stroke_time=2.233`
  - 两边都恢复为“前段完整击球窗口 + 5 张关键帧完整输出”，不再出现旧问题中的 `2 vs 1` 分叉和 MOV 尾部截断窗口。
- 结论：
  - **统一分析输入方案已生效**。
  - 这次真正的修复分两层：
    1. 代码层：在分类/切分前统一转成 `analysis_input.mp4`
    2. 运行层：重建并强制重启 Docker 容器，让新代码真正进入服务
  - 当前仍保留调试记录和插桩，等待用户确认后再执行清理。
