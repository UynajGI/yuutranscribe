# main.py

import os
import sys
import argparse
import tempfile
from pathlib import Path

import soundfile as sf
import numpy as np

from video_processor import (
    extract_audio_from_video,
    validate_video_file,
    validate_audio_file,
    get_supported_video_formats,
)
from asr_transcriber import ASRTranscriber

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".aiff", ".opus"}


def print_banner():
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║              语音转文字工具（支持说话人 + 情感）               ║
    ║        基于 FunASR: Paraformer + CAM++ + Emotion2Vec         ║
    ║                                                              ║
    ║  功能：说话人分割、情感识别、标点恢复、多格式输出            ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def setup_argparse():
    parser = argparse.ArgumentParser(
        description="语音转文字（支持说话人分割与情感分析）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help="输入视频或音频文件路径")

    parser.add_argument("-o", "--output", help="输出文件路径（默认自动生成）")
    parser.add_argument(
        "-f", "--format",
        choices=["text", "srt", "vtt", "json", "docx"],
        default="srt",
        help="输出格式（docx 需安装 python-docx）"
    )

    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"], default="auto")
    parser.add_argument("--no-vad", action="store_true", help="禁用 VAD")
    parser.add_argument("--no-punc", action="store_true", help="禁用标点恢复")
    parser.add_argument("--no-spk", action="store_true", help="禁用说话人分割")
    parser.add_argument("--emotion", action="store_true", help="启用情感分析")

    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--keep-audio", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    return parser


def is_audio_file(file_path):
    return Path(file_path).suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS


def process_audio_input(input_path, verbose=False):
    temp_dir = tempfile.gettempdir()
    temp_output = os.path.join(temp_dir, f"processed_{Path(input_path).name}.wav")

    data, sr = sf.read(input_path)
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)
    sf.write(temp_output, data, sr, subtype="PCM_16")
    return temp_output, {"duration": len(data) / sr, "sample_rate": sr}


def generate_output_path(input_path, ext):
    p = Path(input_path)
    return str(p.parent / f"{p.stem}_transcription{ext}")


def main():
    print_banner()
    args = setup_argparse().parse_args()

    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在：{args.input}")
        return 1

    temp_audio = None
    try:
        # 音频/视频处理
        if is_audio_file(args.input):
            temp_audio, _ = process_audio_input(args.input, args.verbose)
        else:
            if not validate_video_file(args.input)["valid"]:
                print("❌ 无效视频文件")
                return 1
            temp_audio = extract_audio_from_video(args.input)

        if not validate_audio_file(temp_audio)["valid"]:
            print("❌ 音频处理失败")
            return 1

        # 初始化模型
        transcriber = ASRTranscriber(
            device=args.device,
            enable_vad=not args.no_vad,
            enable_punc=not args.no_punc,
            enable_spk=not args.no_spk,
            enable_emotion=args.emotion
        )

        # 转录
        result = transcriber.transcribe_with_speaker_and_emotion(
            temp_audio,
            batch_size_s=args.batch_size
        )

        if not result["success"]:
            print(f"❌ 转录失败：{result['error']}")
            return 1