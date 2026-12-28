# tennis_vitpose Docker 生产部署

## 镜像特点

- 端口 **8010**,姿态后端 YOLO11n-pose(CPU)
- 前端在镜像内多阶段构建(node:20 构建Dist),部署机无需 Node
- 已裁剪 mmpose/mmdet/mmcv/transformers(约 2GB;RTMPose 权重缺失,线上一直走 YOLO 后备)
- `.env` 不进镜像,密钥经 compose `env_file` 注入
- 内置 HEALTHCHECK(`/health`)

## 首次部署

```bash
mkdir -p /data/tennis_vitpose && cd /data/tennis_vitpose
cp .env.example .env      # 填入 TOKEN_PLAN_API_KEY 等真实值
mkdir -p analysis_tasks logs
gunzip -c tennis-vitpose.tar.gz | docker load
docker compose up -d
```

验证:

```bash
curl http://127.0.0.1:8010/health
docker compose ps          # healthy 即就绪(start_period 120s,模型加载较慢)
```

## 更新版本

```bash
gunzip -c tennis-vitpose.tar.gz | docker load
docker compose up -d --force-recreate
```

## 数据持久化

- `./analysis_tasks` — 任务产物(原视频/best clip/关键帧/分析结果)
- `./logs` — 应用与任务日志(保留 7 天)

备份这两个目录即可迁移全部历史。

## 导出离线镜像(无外网生产机)

```bash
docker build -t tennis-vitpose:latest .
docker save tennis-vitpose:latest | gzip > tennis-vitpose.tar.gz
# 传到生产机后:
gunzip -c tennis-vitpose.tar.gz | docker load
docker compose up -d       # .env 与数据目录照常准备
```

## 运维要点

- 触球/前挥帧裁决走 VLM(`TENNIS_SEG_VLM_PICK=1`,默认开;置 `0` 可降级纯几何)
- `TENNIS_VLM_CONTACT_MAX_CANDIDATE_FRAMES=0` 表示 VLM 查看完整候选帧
- `TENNIS_CONTACT_PICK_MODE` 支持 `fusion / pure_vlm / vlm_priority`
- 主峰与 clip 重排参数:
  `SEG_CLIP_BEFORE`、
  `SEG_CLIP_AFTER`、
  `SEG_INCOMPLETE_CLIP_POSE_RESCUE`、
  `SEG_INCOMPLETE_CLIP_WEIGHT_ENERGY`、
  `SEG_INCOMPLETE_CLIP_WEIGHT_POSE`、
  `SEG_INCOMPLETE_CLIP_WEIGHT_TRUNCATION`、
  `SEG_INCOMPLETE_CLIP_WEIGHT_CONTEXT`
- 开头假峰与漏检补救参数:
  `SEG_CONTACT_CANDIDATE_RAW_LEAD_S`、
  `SEG_EDGE_FAKE_PEAK_WINDOW_S`、
  `SEG_EDGE_FAKE_PEAK_MIN_LATER_S`、
  `SEG_EDGE_FAKE_PEAK_MIN_REL_ENERGY`、
  `SEG_ENERGY_RESCUE_MIN_INTERVAL`、
  `SEG_ENERGY_RESCUE_PROMINENCE_RATIO`
- `pure_vlm` 尾部防漂移参数:
  `SEG_PURE_VLM_GUARD_ENABLED`、
  `SEG_PURE_VLM_GUARD_MAX_POST_PEAK_S`、
  `SEG_PURE_VLM_GUARD_MIN_REL_SCORE`、
  `SEG_PURE_VLM_GUARD_MAX_TAIL_MARGIN_S`、
  `SEG_PURE_VLM_GUARD_MIN_BUFFER_AFTER_CONTACT_S`、
  `SEG_PURE_VLM_GUARD_TAIL_SCORE_RATIO`
- 单容器内 pose 阶段自回调 `127.0.0.1:8010/predict`,容器内端口勿改
- 生产环境端口固定映射为 `8010:8010`
- 修改 `.env` 后需执行 `docker compose up -d --force-recreate`，仅 `restart` 不会重载环境变量
- 上传/分析接口见 `/docs`(FastAPI Swagger)
