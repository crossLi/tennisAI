import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env")

from tennis_coach.tennis_video_agent import TennisVideoAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="网球视频分析 agent：先判别是否为网球击打视频，再按每次击球输出完整动作窗口")
    parser.add_argument("--video", required=True, help="输入视频路径")
    parser.add_argument(
        "--output-dir",
        default="",
        help="输出目录；留空时默认写入 analysis_outputs/<视频名>/tennis_video_agent",
    )
    parser.add_argument("--provider", default="", help="模型提供方，如 moonshot / dashscope / token_plan")
    parser.add_argument("--model", default="", help="模型名称；留空时按 provider 使用默认模型")
    parser.add_argument(
        "--analyze-duration-sec",
        type=float,
        default=5.0,
        help="分析前先截取输入视频前 N 秒，默认 5 秒",
    )
    parser.add_argument(
        "--no-export-clips",
        action="store_true",
        help="只输出切分时间段 JSON，不导出每次击球的子视频",
    )
    return parser.parse_args()


def default_output_dir(video_path: Path, custom_output_dir: str) -> Path:
    if custom_output_dir.strip():
        return Path(custom_output_dir).expanduser().resolve()
    root = Path(__file__).resolve().parent.parent / "analysis_outputs" / video_path.stem / "tennis_video_agent"
    return root.resolve()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"输入视频不存在: {video_path}")

    output_dir = default_output_dir(video_path, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    agent = TennisVideoAgent(
        provider=args.provider or None,
        model=args.model or None,
        export_clips=not args.no_export_clips,
        max_analyze_duration_sec=max(0.0, args.analyze_duration_sec),
    )
    result = agent.analyze(video_path=video_path, output_dir=output_dir)

    print(f"结果已写入: {output_dir / 'tennis_video_agent_result.json'}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
