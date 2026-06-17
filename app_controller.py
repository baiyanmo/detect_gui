from PyQt5.QtWidgets import QMessageBox
import sys
import os
import platform
import traceback
from datetime import datetime
from pathlib import Path


class ExcelAppController:
    def __init__(self, window):
        self.window = window
        self.window.open_btn.clicked.connect(self.handle_pick_image)
        self.window.drop_area.image_dropped.connect(self.handle_image)

    def handle_pick_image(self):
        file_path = self.window.choose_image_file()
        if file_path:
            self.handle_image(file_path)
            
    #
    def handle_image(self, file_path: str):
        try:
            from licence_plate.pipeline import run_plate_pipeline

            result = run_plate_pipeline(file_path)
            self.window.show_detect_image(result["annotated_image_path"])
            self.window.show_crop_images(result["crops"])
            self.window.show_plate_texts(result["plate_numbers"])
            if result["count"] == 0:
                QMessageBox.information(self.window, "提示", "未检测到车牌")
        except OSError as exc:
            # 写诊断日志以便排查不同环境下的加载问题
            try:
                log_dir = Path(__file__).resolve().parent / 'tools'
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / 'gui_error.log'
                with open(log_path, 'a', encoding='utf-8') as f:
                    f.write(f"\n--- {datetime.now().isoformat()} ---\n")
                    f.write(f"Exception: {repr(exc)}\n")
                    f.write("Traceback:\n")
                    traceback.print_exc(file=f)
                    f.write('\nEnvironment:\n')
                    f.write(f"python: {sys.executable}\n")
                    f.write(f"platform: {platform.platform()}\n")
                    f.write(f"cwd: {os.getcwd()}\n")
                    f.write(f"sys.path:\n")
                    for p in sys.path:
                        f.write(f"  {p}\n")
                    f.write('\nRelevant module versions:\n')
                    try:
                        import torch
                        f.write(f"torch: {getattr(torch, '__version__', None)}\n")
                    except Exception as _e:
                        f.write(f"torch import failed: {_e}\n")
                    try:
                        import ultralytics
                        f.write(f"ultralytics: {getattr(ultralytics, '__version__', None)}\n")
                    except Exception as _e:
                        f.write(f"ultralytics import failed: {_e}\n")
                    try:
                        import cv2
                        f.write(f"cv2: {cv2.__version__}\n")
                    except Exception as _e:
                        f.write(f"cv2 import failed: {_e}\n")
                    try:
                        import numpy as np
                        f.write(f"numpy: {np.__version__}\n")
                    except Exception as _e:
                        f.write(f"numpy import failed: {_e}\n")
                    try:
                        import PyQt5
                        f.write(f"PyQt5: {getattr(PyQt5, '__version__', 'unknown')}\n")
                    except Exception as _e:
                        f.write(f"PyQt5 import failed: {_e}\n")
                    f.write('\nPATH env start\n')
                    f.write(os.environ.get('PATH', '') + '\n')
                    f.write('PATH env end\n')
            except Exception:
                # 忽略日志写入错误，继续显示原始提示
                pass

            msg = str(exc)
            if "WinError 1114" in msg or "c10.dll" in msg:
                QMessageBox.critical(
                    self.window,
                    "识别失败",
                    "PyTorch 运行库加载失败（WinError 1114 / c10.dll）。\n"
                    "请先安装/修复 Microsoft Visual C++ 2015-2022 x64 运行库，"
                    "并确认 PyTorch 与当前 Python 位数和 CUDA/CPU 版本匹配。",
                )
            else:
                QMessageBox.critical(self.window, "识别失败", msg)
        except Exception as exc:
            QMessageBox.critical(self.window, "识别失败", str(exc))
