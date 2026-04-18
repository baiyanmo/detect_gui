from PyQt5.QtWidgets import QMessageBox
from PyQt5.QtCore import QObject, pyqtSignal, QThread
import sys
import os
import platform
import traceback
from datetime import datetime
from pathlib import Path


class detectAppController:
    #控制器类，连接视图和模型
    def __init__(self, window):
        """
        初始化控制器
        :param window: detectReaderWindow实例（界面窗口）
        """
        self.window = window  # 持有界面实例
        self.current_file_path = None  # 保存当前选择的文件路径
        self.picture_data = None  # 保存读取后的图片数据（用于上传）
        # 缓存可用的拖拽控件（兼容 drop_label / drop_area）
        self.drop_widget = None
        if hasattr(self.window, "drop_label"):
            self.drop_widget = getattr(self.window, "drop_label")
        elif hasattr(self.window, "drop_area"):
            self.drop_widget = getattr(self.window, "drop_area")
        self._bind_events()  # 绑定界面事件
    
    # 绑定界面事件
    def _bind_events(self):
        """绑定界面事件"""
        if self.drop_widget:
            self.drop_widget.image_dropped.connect(self.handle_image_dropped)
        if hasattr(self.window, "start_button"):
            self.window.start_button.clicked.connect(self.handle_start_detection)

    # 处理图片被拖拽到界面上的事件
    def handle_image_dropped(self, file_path):
        """处理图片被拖拽到界面上的事件"""
        if not file_path:
            QMessageBox.warning(self.window, "还没有图片！")
            return

        # 设置当前文件路径
        self.current_file_path = file_path

        # 显示上传的原图以及路径
        self.window.show_uploaded_image(file_path)
        self.window.show_image_path(file_path)
    
    # 处理开始检测按钮点击事件
    def handle_start_detection(self):
        """处理开始检测按钮点击事件"""
        if not self.current_file_path:
            QMessageBox.warning(self.window, "提示", "请先拖拽一张图片到界面上！")
            return
        
        try:
            # 检测车牌（会在 express 目录生成检测可视化图）
            self._process_image(self.current_file_path)
            # 显示检测图（express 下的可视化结果）
            self.show_detect_image(self.current_file_path)

            # 切割车牌：使用 crop_plates_from_yolo.crop_image，保存到 crops_data
            from licence_plate.crop_plates_from_yolo import crop_image
            # 兼容 detection 输出文件名被改写的情况（例如含有 .jpg.rf... 的后缀）
            labels_dir = Path(r"B:\python\ai\detect_gui\licence_plate\data\detect\labels")
            stem = Path(self.current_file_path).stem
            label_path = None
            if labels_dir.exists():
                candidates = sorted(labels_dir.glob(f"*{stem}*.txt"))
                if candidates:
                    label_path = candidates[0]
            if label_path is None:
                label_path = labels_dir / (stem + ".txt")

            crops_out_dir = r"B:\python\ai\detect_gui\licence_plate\crops_data"
            crop_paths = crop_image(
                image_path=self.current_file_path,
                label_path=label_path,
                output_dir=crops_out_dir,
                pad_x=0.08,
                pad_y=0.20,
            )
            # 显示切割图
            self.show_crop_images(crop_paths)

            # 对切割图做 OCR 识别并显示结果
            from licence_plate.demo import detect_crop_images
            plate_results = detect_crop_images(crop_paths, model_path=r"B:\python\ai\detect_gui\licence_plate\saved_model\best.pth")
            plate_numbers = [p for (_, p) in plate_results]
            self.show_plate_texts(plate_numbers)
        #     #切割车牌
        #     crop_paths = self._crop_image(self.current_file_path, label_path=Path(r"B:\python\ai\detect_gui\licence_plate\data\detect\labels") / (Path(self.current_file_path).stem + ".txt"))
        #     #显示切割图
        #     self.show_crop_images(crop_paths)
        #     #检测切割图并获取车牌文本
        #     plate_numbers = self.detect_crop_images(crop_paths)
        #     #显示车牌识别结果
        #     self.show_plate_texts(plate_numbers)
        except FileNotFoundError as e:
            QMessageBox.critical(self.window, "错误", f"文件未找到：{str(e)}")

        except Exception as e:
            traceback_str = traceback.format_exc()
            QMessageBox.critical(self.window, "错误", f"发生错误：{str(e)}\n\n详细信息:\n{traceback_str}")
       
    # 检测图片并切割车牌
    def _process_image(self, file_path):
        #将图片执行detcet.py中的核心逻辑进行处理，并返回结果
        from licence_plate.detect import run_plate_detection
        result = run_plate_detection(
            image_path=file_path,
            model_path=r"B:\python\ultralytics\tests\runs\detect\train2\weights\best.pt",
            project_dir=r"B:\python\ai\detect_gui\licence_plate\data",
            annotated_dir=r"B:\python\ai\detect_gui\licence_plate\express",
        )
        return result
    #切割图片的核心逻辑处理函数
    def _crop_image(self, image_path, label_path):
        #将图片执行crop_plates_from_yolo.py中的核心逻辑进行处理，并返回切割图路径列表
        from licence_plate.crop_plates_from_yolo import crop_image
        crop_paths = crop_image(
            image_path=image_path,
            label_path=label_path,
            output_dir=r"B:\python\ai\detect_gui\licence_plate\crops_data\train",#切割图临时保存路径
            pad_x=0.08,
            pad_y=0.20,
        )
        return crop_paths   
    
    #检测切割图片
    def detect_crop_images(self, crop_paths):
        #用demo.py中的detect_crop_images函数对切割图进行检测，并返回车牌文本列表
        from licence_plate.demo import detect_crop_images
        plate_numbers = detect_crop_images(
            crop_paths=crop_paths,
            model_path=r"saved_model/best.pth"
        )
        return plate_numbers    

    #显示切割图
    def show_crop_images(self, crop_paths):
        """显示切割图"""
        self.window.show_crop_images(crop_paths)
    #显示检测图(检测图位于B:\python\ai\detect_gui\licence_plate\express目录下，文件名与原图相同)
    def show_detect_image(self, image_path):
        """显示检测图"""
        detect_image_path = os.path.join(r"B:\python\ai\detect_gui\licence_plate\express", os.path.basename(image_path))
        self.window.show_detect_image(detect_image_path)
    #显示车牌识别结果
    def show_plate_texts(self, plate_numbers):
        """显示车牌识别结果"""
        self.window.show_plate_texts(plate_numbers)
