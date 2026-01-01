# gui.py

import sys
import os
import time
import shutil
import subprocess
from pathlib import Path

# ==============================================================================
# 1. 环境配置 (必须在导入 funasr/torch 之前执行)
# ==============================================================================
# 目的：将模型下载路径强制指定为程序运行目录下的 'models' 文件夹
# 这样打包后的程序就是"绿色版"，模型随程序走，不依赖系统全局目录
if getattr(sys, "frozen", False):
    # 如果是打包后的 exe
    BASE_DIR = os.path.dirname(sys.executable)
    os.environ["PATH"] += os.pathsep + BASE_DIR  # 将运行目录加入 PATH，确保 ffmpeg 可用
    print(f"🔧 已将运行目录加入 PATH: {BASE_DIR}")
else:
    # 如果是 Python 脚本运行
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.environ["MODELSCOPE_CACHE"] = MODEL_DIR

# 确保目录存在
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR, exist_ok=True)

print(f"📦 YuuTranscribe 模型存储路径已锁定：{MODEL_DIR}")

# ==============================================================================
# 2. 导入依赖
# ==============================================================================
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QFileDialog,
    QCheckBox,
    QComboBox,
    QTextEdit,
    QGroupBox,
    QMessageBox,
    QProgressBar,
    QFrame,
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QUrl
from PyQt5.QtGui import QDragEnterEvent, QDropEvent, QDesktopServices, QIcon, QFont

# 尝试导入 torch 用于硬件检测
try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# 导入后端逻辑
try:
    from asr_transcriber import ASRTranscriber
    from video_processor import (
        validate_video_file,
        extract_audio_from_video,
        process_audio_input,
        get_supported_video_formats,
    )
except ImportError as e:
    # 如果缺少后端文件，弹窗提示并退出（防止闪退无法看清错误）
    app = QApplication(sys.argv)
    QMessageBox.critical(
        None,
        "启动错误",
        f"缺少核心模块文件：{e}\n请确保 asr_transcriber.py 和 video_processor.py 在同一目录下。",
    )
    sys.exit(1)

# 定义支持的文件格式
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus"}
VIDEO_EXTS = get_supported_video_formats()


# ==============================================================================
# 3. 自定义组件
# ==============================================================================
class DragDropEdit(QLineEdit):
    """支持文件拖拽的输入框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setPlaceholderText("请将音视频文件拖拽至此，或点击浏览...")
        self.setReadOnly(True)  # 禁止手动输入，防止路径拼写错误

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent):
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        if files:
            path = files[0]
            ext = os.path.splitext(path)[1].lower()
            if ext in AUDIO_EXTS or ext in VIDEO_EXTS:
                self.setText(path)
                # 能够访问父窗口的方法更新输出目录
                if self.parent():
                    parent = self.parent()
                    # 向上查找直到找到主窗口或包含该方法的组件
                    while parent:
                        if hasattr(parent, "update_output_dir"):
                            parent.update_output_dir(path)
                            break
                        parent = parent.parent()
            else:
                pass  # 忽略不支持的文件


# ==============================================================================
# 4. 后台工作线程
# ==============================================================================
class TranscriberWorker(QThread):
    log_signal = pyqtSignal(str)  # 发送日志
    finished_signal = pyqtSignal(str, str)  # 成功信号 (消息，输出目录)
    error_signal = pyqtSignal(str)  # 失败信号

    def __init__(self, config):
        super().__init__()
        self.config = config

    def run(self):
        input_path = self.config["input_path"]
        output_dir = self.config["output_dir"]
        temp_audio = None

        try:
            self.log_signal.emit(f"📂 本地模型库：{os.environ['MODELSCOPE_CACHE']}")
            self.log_signal.emit(f"🔄 正在预处理文件：{os.path.basename(input_path)}")

            # --- 第一步：媒体预处理 ---
            ext = os.path.splitext(input_path)[1].lower()

            if ext in VIDEO_EXTS:
                self.log_signal.emit("🎬 检测到视频，正在提取音频...")
                val = validate_video_file(input_path)
                if not val["valid"]:
                    raise RuntimeError(f"视频文件无效：{val.get('error')}")
                temp_audio = extract_audio_from_video(input_path)
            else:
                self.log_signal.emit("🎵 检测到音频，正在进行格式标准化...")
                temp_audio, _ = process_audio_input(input_path)

            if not temp_audio or not os.path.exists(temp_audio):
                raise RuntimeError("文件预处理失败，无法生成临时音频文件。")

            # --- 第二步：加载模型 ---
            device_str = self.config["device"]
            self.log_signal.emit(f"🚀 初始化 AI 引擎 (设备：{device_str})...")
            self.log_signal.emit("   (如果是首次运行，程序将自动下载模型，请耐心等待)")

            transcriber = ASRTranscriber(
                device=device_str,
                enable_vad=self.config["enable_vad"],
                enable_punc=self.config["enable_punc"],
                enable_spk=self.config["enable_spk"],
                enable_emotion=self.config["enable_emotion"],
            )

            # --- 第三步：执行转录 ---
            self.log_signal.emit("📝 YuuTranscribe 正在转录中...")
            start_t = time.time()

            res = transcriber.transcribe_with_speaker_and_emotion(
                temp_audio, batch_size_s=300
            )

            if not res["success"]:
                raise RuntimeError(res["error"])

            duration = time.time() - start_t
            self.log_signal.emit(f"✅ 转录完成，耗时 {duration:.1f} 秒")

            # --- 第四步：保存文件 ---
            base_name = Path(input_path).stem
            count = 0
            for fmt in self.config["formats"]:
                out_path = os.path.join(output_dir, f"{base_name}.{fmt}")
                if fmt == "docx":
                    transcriber.save_as_docx(res, out_path)
                else:
                    content = transcriber.format_transcription_output(res, fmt)
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(content)
                self.log_signal.emit(f"💾 已保存：{os.path.basename(out_path)}")
                count += 1

            self.finished_signal.emit(f"成功导出 {count} 个文件！", output_dir)

        except Exception as e:
            import traceback

            traceback.print_exc()  # 打印堆栈到控制台方便调试
            self.error_signal.emit(str(e))

        finally:
            # --- 清理临时文件 ---
            try:
                if (
                    temp_audio
                    and os.path.exists(temp_audio)
                    and "processed_" in temp_audio
                ):
                    os.remove(temp_audio)
            except:
                pass


# ==============================================================================
# 5. 主程序窗口
# ==============================================================================
class ASRApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YuuTranscribe - 智能语音转写工作台")
        self.resize(780, 700)

        self.check_environment()
        self.init_ui()
        self.apply_styles()
        self.detect_hardware()  # 启动完成后检测硬件

    def check_environment(self):
        """检查 FFmpeg 是否安装"""
        if not shutil.which("ffmpeg"):
            QMessageBox.warning(
                self,
                "缺少必要组件",
                "❌ 未检测到 FFmpeg。\n\n"
                "程序无法处理视频文件或部分音频格式。\n"
                "请安装 FFmpeg 并将其添加到系统环境变量 PATH 中。",
            )

    def detect_hardware(self):
        """动态检测硬件并填充下拉列表"""
        items = ["auto", "cpu"]

        if HAS_TORCH:
            try:
                # 1. 检测 NVIDIA CUDA
                if torch.cuda.is_available():
                    count = torch.cuda.device_count()
                    for i in range(count):
                        name = torch.cuda.get_device_name(i)
                        # 格式：cuda:0 (RTX 3090)
                        items.append(f"cuda:{i} ({name})")

                # 2. 检测 Mac MPS
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    items.append("mps")
            except Exception as e:
                print(f"硬件检测警告：{e}")

        self.combo_dev.clear()
        self.combo_dev.addItems(items)

        # 智能选择默认设备：如果有显卡，默认选显卡
        if len(items) > 2:
            self.combo_dev.setCurrentIndex(2)  # 选中第一个显卡
        else:
            self.combo_dev.setCurrentIndex(0)  # auto

    def apply_styles(self):
        """应用现代化的 QSS 样式表"""
        self.setStyleSheet("""
            QMainWindow { background-color: #f8f9fa; }

            QGroupBox {
                background: white;
                border: 1px solid #e9ecef;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 16px;
                font-family: "Segoe UI", "Microsoft YaHei";
                font-weight: 600;
                color: #495057;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }

            QLineEdit {
                padding: 8px; border: 1px solid #ced4da; border-radius: 4px; background: #fff;
                selection-background-color: #0d6efd;
            }

            QPushButton {
                padding: 8px 16px; border-radius: 6px; font-weight: bold; border: none;
                font-family: "Segoe UI", "Microsoft YaHei";
            }
            /* 浏览按钮 */
            QPushButton#btn_browse { background-color: #6c757d; color: white; }
            QPushButton#btn_browse:hover { background-color: #5a6268; }

            /* 开始按钮 */
            QPushButton#btn_run { background-color: #0d6efd; color: white; font-size: 15px; }
            QPushButton#btn_run:hover { background-color: #0b5ed7; }
            QPushButton#btn_run:disabled { background-color: #a0c3ff; }

            QTextEdit {
                background: #212529; color: #f8f9fa;
                font-family: Consolas, monospace;
                border-radius: 6px; border: 1px solid #343a40;
            }

            QProgressBar {
                border: 1px solid #dee2e6; border-radius: 6px;
                text-align: center; background: white; height: 20px;
            }
            QProgressBar::chunk { background-color: #198754; border-radius: 5px; }

            QLabel { color: #212529; font-family: "Segoe UI", "Microsoft YaHei"; }

            QCheckBox { spacing: 8px; color: #495057; }
        """)

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        layout.setSpacing(16)
        layout.setContentsMargins(24, 24, 24, 24)

        # --- 标题 ---
        header_label = QLabel("YuuTranscribe")
        header_label.setStyleSheet(
            "font-size: 28px; font-weight: bold; color: #0d6efd;"
        )
        sub_header = QLabel("智能语音转写工作台")
        sub_header.setStyleSheet("font-size: 14px; color: #6c757d; margin-bottom: 5px;")

        layout.addWidget(header_label)
        layout.addWidget(sub_header)

        # --- 1. 文件处理区 ---
        file_box = QGroupBox("📁 媒体文件")
        file_layout = QVBoxLayout()

        # 输入
        in_layout = QHBoxLayout()
        self.input_edit = DragDropEdit(self)
        btn_in = QPushButton("浏览文件")
        btn_in.setObjectName("btn_browse")
        btn_in.clicked.connect(self.browse_input)
        in_layout.addWidget(QLabel("源文件："))
        in_layout.addWidget(self.input_edit)
        in_layout.addWidget(btn_in)

        # 输出
        out_layout = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setText(os.getcwd())
        btn_out = QPushButton("保存位置")
        btn_out.setObjectName("btn_browse")
        btn_out.clicked.connect(self.browse_output)
        out_layout.addWidget(QLabel("输出到："))
        out_layout.addWidget(self.output_edit)
        out_layout.addWidget(btn_out)

        file_layout.addLayout(in_layout)
        file_layout.addLayout(out_layout)
        file_box.setLayout(file_layout)
        layout.addWidget(file_box)

        # --- 2. 配置与选项区 ---
        settings_layout = QHBoxLayout()

        # 左侧：AI 功能开关
        func_box = QGroupBox("🧠 AI 引擎配置")
        func_inner = QVBoxLayout()
        self.chk_vad = QCheckBox("VAD (语音活动检测)")
        self.chk_vad.setChecked(True)
        self.chk_vad.setToolTip("自动检测并切分有效语音片段")

        self.chk_punc = QCheckBox("智能标点恢复")
        self.chk_punc.setChecked(True)
        self.chk_punc.setToolTip("为转写结果自动添加逗号、句号等")

        self.chk_spk = QCheckBox("说话人区分 (Diarization)")
        self.chk_spk.setChecked(True)
        self.chk_spk.setToolTip("区分不同的说话人 (Speaker 0, Speaker 1...)")

        self.chk_emo = QCheckBox("情感识别 (Emotion)")
        self.chk_emo.setChecked(False)
        self.chk_emo.setToolTip("识别每句话的情感状态（会增加处理时间）")

        func_inner.addWidget(self.chk_vad)
        func_inner.addWidget(self.chk_punc)
        func_inner.addWidget(self.chk_spk)
        func_inner.addWidget(self.chk_emo)
        func_box.setLayout(func_inner)

        # 右侧：硬件与格式
        fmt_box = QGroupBox("💾 导出与硬件")
        fmt_inner = QVBoxLayout()

        # 硬件选择
        dev_layout = QHBoxLayout()
        self.combo_dev = QComboBox()
        self.combo_dev.setMinimumWidth(200)
        dev_layout.addWidget(QLabel("推理设备："))
        dev_layout.addWidget(self.combo_dev)
        fmt_inner.addLayout(dev_layout)

        # 格式选择
        fmt_inner.addWidget(QLabel("选择导出格式："))
        fmt_check_layout = QHBoxLayout()
        self.chk_srt = QCheckBox("SRT")
        self.chk_srt.setChecked(True)
        self.chk_txt = QCheckBox("TXT")
        self.chk_txt.setChecked(True)
        self.chk_doc = QCheckBox("Word")
        self.chk_json = QCheckBox("JSON")
        fmt_check_layout.addWidget(self.chk_srt)
        fmt_check_layout.addWidget(self.chk_txt)
        fmt_check_layout.addWidget(self.chk_doc)
        fmt_check_layout.addWidget(self.chk_json)
        fmt_inner.addLayout(fmt_check_layout)

        fmt_box.setLayout(fmt_inner)

        settings_layout.addWidget(func_box)
        settings_layout.addWidget(fmt_box)
        layout.addLayout(settings_layout)

        # --- 3. 控制区 ---
        ctrl_layout = QVBoxLayout()
        self.pbar = QProgressBar()
        self.pbar.setTextVisible(False)

        self.btn_run = QPushButton("🚀 开始 YuuTranscribe")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.setFixedHeight(50)
        self.btn_run.clicked.connect(self.start_task)

        ctrl_layout.addWidget(self.pbar)
        ctrl_layout.addWidget(self.btn_run)
        layout.addLayout(ctrl_layout)

        # --- 4. 日志区 ---
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText(
            "等待任务开始...\n提示：首次运行时会自动下载模型到本地 models 文件夹。"
        )
        layout.addWidget(self.log_view)

    # --- 逻辑处理 ---
    def update_output_dir(self, file_path):
        """当输入文件变更时，自动将输出目录切换到同级文件夹"""
        if file_path and os.path.exists(file_path):
            self.output_edit.setText(os.path.dirname(file_path))

    def browse_input(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "选择媒体文件",
            "",
            "Media Files (*.wav *.mp3 *.mp4 *.mkv *.mov *.m4a);;All Files (*.*)",
        )
        if f:
            self.input_edit.setText(f)
            self.update_output_dir(f)

    def browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if d:
            self.output_edit.setText(d)

    def log(self, msg):
        self.log_view.append(msg)
        # 自动滚动到底部
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def start_task(self):
        input_path = self.input_edit.text().strip()
        output_dir = self.output_edit.text().strip()

        if not input_path or not os.path.exists(input_path):
            return QMessageBox.warning(
                self, "输入错误", "请先选择或拖入有效的音频/视频文件！"
            )

        if not output_dir:
            return QMessageBox.warning(self, "配置错误", "请选择结果保存目录！")

        # 收集导出格式
        fmts = []
        if self.chk_srt.isChecked():
            fmts.append("srt")
        if self.chk_txt.isChecked():
            fmts.append("txt")
        if self.chk_doc.isChecked():
            fmts.append("docx")
        if self.chk_json.isChecked():
            fmts.append("json")

        if not fmts:
            return QMessageBox.warning(
                self, "配置错误", "请至少选择一种导出格式（如 SRT 或 TXT）！"
            )

        # 解析设备选择 (处理 "cuda:0 (RTX 3090)" 这种格式)
        full_dev_str = self.combo_dev.currentText()
        device_id = full_dev_str.split(" ")[0]  # 只取空格前的部分

        # UI 锁定
        self.toggle_ui(False)
        self.pbar.setRange(0, 0)  # 忙碌动画
        self.log_view.clear()

        self.log(f"--- 任务启动：{time.strftime('%H:%M:%S')} ---")
        self.log(
            f"⚙️ 运行配置：设备=[{device_id}], VAD=[{self.chk_vad.isChecked()}], SPK=[{self.chk_spk.isChecked()}]"
        )
        self.log(f"📂 模型缓存目录：{os.environ['MODELSCOPE_CACHE']}")

        # 构建配置字典
        config = {
            "input_path": input_path,
            "output_dir": output_dir,
            "formats": fmts,
            "device": device_id,
            "enable_vad": self.chk_vad.isChecked(),
            "enable_punc": self.chk_punc.isChecked(),
            "enable_spk": self.chk_spk.isChecked(),
            "enable_emotion": self.chk_emo.isChecked(),
        }

        # 启动线程
        self.worker = TranscriberWorker(config)
        self.worker.log_signal.connect(self.log)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def on_finished(self, msg, out_dir):
        self.toggle_ui(True)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(100)

        reply = QMessageBox.question(
            self,
            "YuuTranscribe - 完成",
            f"{msg}\n\n是否立即打开输出文件夹？",
            QMessageBox.Yes | QMessageBox.No,
        )

        if reply == QMessageBox.Yes:
            QDesktopServices.openUrl(QUrl.fromLocalFile(out_dir))

    def on_error(self, err_msg):
        self.toggle_ui(True)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.log(f"\n❌ 错误：{err_msg}")
        QMessageBox.critical(self, "处理失败", f"发生了未预期的错误:\n{err_msg}")

    def toggle_ui(self, enable):
        """处理过程中锁定/解锁 UI"""
        self.btn_run.setEnabled(enable)
        self.input_edit.setEnabled(enable)
        self.combo_dev.setEnabled(enable)
        self.chk_vad.setEnabled(enable)
        self.chk_punc.setEnabled(enable)
        self.chk_spk.setEnabled(enable)
        self.chk_emo.setEnabled(enable)

        if enable:
            self.btn_run.setText("🚀 开始 YuuTranscribe")
        else:
            self.btn_run.setText("⏳ 正在处理中 (请勿关闭)...")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # 保证跨平台（Windows/Mac）样式一致性

    # 设置高分屏支持
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    window = ASRApp()
    window.show()
    sys.exit(app.exec_())
