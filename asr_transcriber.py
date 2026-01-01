# asr_transcriber.py

import os
import tempfile


os.environ["NUMBA_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "numba_cache")
import re
import json
from typing import Optional, Dict, Any, List
import torch
from funasr import AutoModel
import soundfile as sf
import numpy as np


class ASRTranscriber:
    """
    基于 FunASR 的语音转文字转录器（支持说话人分割 + 情感分析 + 标点恢复）
    """

    def __init__(
        self,
        model_name: str = "paraformer-zh",
        vad_model: str = "fsmn-vad",
        punc_model: str = "ct-punc",
        spk_model: str = "cam++",
        emotion_model: str = "emotion2vec_plus_large",
        device: str = "auto",
        enable_vad: bool = True,
        enable_punc: bool = True,
        enable_spk: bool = True,
        enable_emotion: bool = False,
    ):
        self.model_name = model_name
        self.vad_model = vad_model if enable_vad else None
        self.punc_model = punc_model if enable_punc else None
        self.spk_model = spk_model if enable_spk else None
        self.emotion_model_name = emotion_model if enable_emotion else None
        self.enable_vad = enable_vad
        self.enable_punc = enable_punc
        self.enable_spk = enable_spk
        self.enable_emotion = enable_emotion

        self.device = self._get_optimal_device(device)
        self.asr_model = None
        self.emotion_model = None

        self._load_models()

    def _get_optimal_device(self, device: str) -> str:
        if device != "auto":
            return device
        if torch.cuda.is_available():
            print("🚀 检测到 CUDA GPU，使用 GPU 加速")
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("🚀 检测到 Apple GPU（MPS），使用 GPU 加速")
            return "mps"
        else:
            print("💻 使用 CPU 计算")
            return "cpu"

    def _load_models(self):
        print("🤖 正在加载 ASR 模型...")
        try:
            asr_kwargs = {"model": self.model_name, "device": self.device}
            if self.enable_vad and self.vad_model is not None:
                asr_kwargs["vad_model"] = self.vad_model
                asr_kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
            if self.enable_punc and self.punc_model is not None:
                asr_kwargs["punc_model"] = self.punc_model
            if self.enable_spk and self.spk_model is not None:
                asr_kwargs["spk_model"] = self.spk_model

            self.asr_model = AutoModel(**asr_kwargs)
            print("✅ ASR 模型加载成功！")

            if self.enable_emotion:
                print("🎭 正在加载情感分析模型...")
                self.emotion_model = AutoModel(
                    model=self.emotion_model_name, device=self.device
                )
                print("✅ 情感模型加载成功！")

        except Exception as e:
            raise RuntimeError(f"模型加载失败：{e}")

    def _detect_emotion(
        self, audio_segment: np.ndarray, sample_rate: int = 16000
    ) -> str:
        if self.emotion_model is None:
            return "中立"

        try:
            # 确保输入为单声道
            if audio_segment.ndim > 1:
                audio_segment = np.mean(audio_segment, axis=1)

            # 重采样到 16kHz（仅当不是 16k 时）
            if sample_rate != 16000:
                try:
                    import torchaudio.functional as F

                    waveform = torch.from_numpy(audio_segment).float()
                    resampled_waveform = F.resample(waveform, sample_rate, 16000)
                    audio_segment = resampled_waveform.numpy()
                except ImportError:
                    print("⚠️ 未安装 torchaudio，无法进行重采样，跳过情感识别")
                    return "中立"
            else:
                # 已是 16k，直接使用
                pass
            audio_segment = audio_segment.astype(np.float32)
            res = self.emotion_model.generate(
                input=audio_segment, granularity="utterance"
            )
            label = res[0].get("emotion", "neutral")
            emotion_map = {
                "angry": "生气",
                "disgusted": "厌恶",
                "fearful": "恐惧",
                "happy": "开心",
                "neutral": "中立",
                "sad": "难过",
                "surprised": "惊讶",
                "other": "其他",
                "unknown": "未知",
            }
            return emotion_map.get(label, "未知")
        except Exception as e:
            print(f"⚠️ 情感识别失败：{e}")
            return "中立"

    def transcribe_with_speaker_and_emotion(
        self,
        audio_path: str,
        language: str = "auto",  # paraformer-zh 默认中文，此参数保留兼容性
        batch_size_s: int = 300,
        sentence_timestamp: bool = True,
    ) -> Dict[str, Any]:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在：{audio_path}")

        try:
            print(f"📝 正在转录音频：{audio_path}")
            result = self.asr_model.generate(
                input=audio_path,
                batch_size_s=batch_size_s,
                sentence_timestamp=sentence_timestamp,
                return_spk_res=self.enable_spk,
                hotword=None,
                use_itn=True,
                output_timestamp=True,
                return_raw_text=True,
            )

            if not result or not isinstance(result, list) or len(result) == 0:
                return {"success": False, "error": "未获取到转录结果", "segments": []}

            raw = result[0]
            sentences = raw.get("sentence_info", [])
            if not sentences:
                return {"success": False, "error": "未检测到有效语句", "segments": []}

            # 读取原始音频用于情感分析
            speech, sr = sf.read(audio_path)

            processed_segments = []
            print(f"💬 共 {len(sentences)} 句，正在处理说话人与情感...")

            for sent in sentences:
                start_ms = sent.get("start", 0)
                end_ms = sent.get("end", 0)
                text = sent.get("text", "").strip()

                if not text:
                    continue

                # 获取说话人 ID（如果启用）
                spk = sent.get("spk", "Unknown") if self.enable_spk else "Unknown"

                # 情感分析（如果启用）
                emotion = "中立"
                if self.enable_emotion and self.emotion_model is not None:
                    start_sample = int(start_ms * sr / 1000)
                    end_sample = int(end_ms * sr / 1000)
                    segment_audio = speech[start_sample:end_sample]
                    if len(segment_audio) > 0:
                        emotion = self._detect_emotion(segment_audio, sr)

                # 构建带元信息的文本
                segment_text = f"[Speaker {spk}] [{emotion}] {text}"

                processed_segments.append(
                    {
                        "start": start_ms / 1000.0,
                        "end": end_ms / 1000.0,
                        "text": segment_text,
                        "speaker": spk,
                        "emotion": emotion,
                        "raw_text": text,
                    }
                )

            full_text = "\n".join([seg["text"] for seg in processed_segments])

            return {
                "success": True,
                "text": full_text,
                "segments": processed_segments,
                "language": "zh",  # paraformer-zh 固定中文
                "duration": raw.get("duration", 0),
                "raw_result": raw,
            }

        except Exception as e:
            return {"success": False, "error": str(e), "segments": []}

    def format_transcription_output(
        self, result: Dict[str, Any], output_format: str = "text"
    ) -> str:
        if not result["success"]:
            return f"转录失败：{result.get('error', '未知错误')}"

        if output_format == "text":
            return result["text"]
        elif output_format == "srt":
            return self._format_as_srt(result)
        elif output_format == "vtt":
            return self._format_as_vtt(result)
        elif output_format == "json":
            return json.dumps(result, ensure_ascii=False, indent=2)
        else:
            return result["text"]

    def _format_as_srt(self, result: Dict[str, Any]) -> str:
        srt = ""
        for i, seg in enumerate(result["segments"], 1):
            start = self._seconds_to_srt_time(seg["start"])
            end = self._seconds_to_srt_time(seg["end"])
            srt += f"{i}\n{start} --> {end}\n{seg['text']}\n\n"
        return srt

    def _format_as_vtt(self, result: Dict[str, Any]) -> str:
        vtt = "WEBVTT\n\n"
        for seg in result["segments"]:
            start = self._seconds_to_vtt_time(seg["start"])
            end = self._seconds_to_vtt_time(seg["end"])
            vtt += f"{start} --> {end}\n{seg['text']}\n\n"
        return vtt

    def _seconds_to_srt_time(self, seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    def _seconds_to_vtt_time(self, seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    def save_as_docx(self, result: Dict[str, Any], output_path: str):
        """保存为 Word 文档（需安装 python-docx）"""
        try:
            from docx import Document

            doc = Document()
            doc.add_heading("语音识别转文字报告（含说话人与情感）", 0)
            for seg in result["segments"]:
                p = doc.add_paragraph()
                p.add_run(f"[{self._seconds_to_srt_time(seg['start'])}] ").bold = True
                p.add_run(seg["text"])
            doc.save(output_path)
            print(f"✅ Word 文档已保存至：{output_path}")
        except ImportError:
            raise RuntimeError("请安装 python-docx: pip install python-docx")
