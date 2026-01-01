# video_processor.py

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any

import ffmpeg
import soundfile as sf
import numpy as np


def get_supported_video_formats() -> set:
    """返回支持的视频格式（扩展名）"""
    return {
        ".mp4",
        ".avi",
        ".mkv",
        ".mov",
        ".wmv",
        ".flv",
        ".webm",
        ".m4v",
        ".3gp",
        ".aac",
    }


def validate_video_file(video_path: str) -> Dict[str, Any]:
    """
    验证视频文件是否有效，并返回基本信息
    """
    if not os.path.exists(video_path):
        return {"valid": False, "error": "文件不存在"}

    try:
        probe = ffmpeg.probe(video_path)
        video_stream = next(
            (s for s in probe["streams"] if s["codec_type"] == "video"), None
        )
        audio_stream = next(
            (s for s in probe["streams"] if s["codec_type"] == "audio"), None
        )

        if not video_stream and not audio_stream:
            return {"valid": False, "error": "既无视频也无音频流"}

        duration = float(probe.get("format", {}).get("duration", 0))
        size = f"{video_stream.get('width', '?')}x{video_stream.get('height', '?')}"

        return {
            "valid": True,
            "duration": duration,
            "size": size,
            "has_video": video_stream is not None,
            "has_audio": audio_stream is not None,
        }
    except Exception as e:
        return {"valid": False, "error": f"FFmpeg 无法解析文件：{str(e)}"}


def validate_audio_file(audio_path: str) -> Dict[str, Any]:
    """验证音频文件是否可读"""
    if not os.path.exists(audio_path):
        return {"valid": False, "error": "音频文件不存在"}

    try:
        data, sr = sf.read(audio_path)
        if len(data) == 0:
            return {"valid": False, "error": "音频为空"}
        return {"valid": True, "duration": len(data) / sr, "sample_rate": sr}
    except Exception as e:
        return {"valid": False, "error": f"无法读取音频：{str(e)}"}


def extract_audio_from_video(video_path: str, sample_rate: int = 16000) -> str:
    """
    从视频中提取音频，并标准化为 16kHz 单声道 WAV（轻量、快速、兼容 ASR）

    Args:
        video_path (str): 输入视频路径
        sample_rate (int): 输出采样率（默认 16000）

    Returns:
        str: 临时音频文件路径（WAV 格式）
    """
    temp_dir = tempfile.gettempdir()
    video_name = Path(video_path).stem
    temp_audio_path = os.path.join(temp_dir, f"{video_name}_extracted.wav")

    try:
        # 使用 ffmpeg 提取并重采样为 16kHz 单声道 WAV
        (
            ffmpeg.input(video_path)
            .output(
                temp_audio_path,
                ac=1,  # 单声道
                ar=sample_rate,  # 16kHz 采样率
                acodec="pcm_s16le",  # 16bit PCM（WAV 标准）
                loglevel="quiet",  # 静默模式（可加 -v quiet）
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
        return temp_audio_path

    except ffmpeg.Error as e:
        stderr = e.stderr.decode("utf-8") if e.stderr else str(e)
        raise RuntimeError(f"音频提取失败：{stderr}")
    except Exception as e:
        raise RuntimeError(f"提取过程中出错：{str(e)}")


def process_audio_input(input_path: str, verbose: bool = False):
    """
    使用 FFmpeg 将任意音频（包括 AAC/MP3）转为 16kHz 单声道 WAV（临时文件）
    """
    temp_dir = tempfile.gettempdir()
    temp_output = os.path.join(temp_dir, f"processed_{Path(input_path).name}.wav")

    if verbose:
        print(f"🔄 使用 FFmpeg 转码音频：{input_path} → {temp_output}")

    try:
        (
            ffmpeg.input(input_path)
            .output(
                temp_output,
                ac=1,  # 单声道
                ar=16000,  # 16kHz 采样率
                acodec="pcm_s16le",  # WAV 格式
                loglevel="quiet",  # 静默
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
        if verbose:
            print("✅ 音频转码成功")
        return temp_output, {"sample_rate": 16000}
    except ffmpeg.Error as e:
        stderr = e.stderr.decode("utf-8") if e.stderr else str(e)
        raise RuntimeError(f"FFmpeg 转码失败：{stderr}")
