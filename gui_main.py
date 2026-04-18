from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class DropLabel(QLabel):
    image_dropped = pyqtSignal(str)

    def __init__(self, text: str = "拖拽图片到此处"):
        super().__init__(text)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(120)
        self.setStyleSheet("border: 2px dashed #666; border-radius: 8px; padding: 16px;")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and urls[0].isLocalFile():
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = urls[0].toLocalFile()
        if local_path:
            self.image_dropped.emit(local_path)


class detectReaderWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.init_ui()

    # 初始化界面布局和组件
    def init_ui(self):
        self.setWindowTitle("车牌识别程序")
        self.setGeometry(100, 100, 1200, 760)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.main_layout = QVBoxLayout(central_widget)
        self.main_layout.setSpacing(12)
        self.main_layout.setContentsMargins(16, 16, 16, 16)

        title = QLabel("车牌检测 + OCR")
        title.setFont(QFont("Microsoft YaHei", 16))
        title.setAlignment(Qt.AlignCenter)
        self.main_layout.addWidget(title)

        top_bar = QHBoxLayout()
        self.open_btn = QPushButton("选择图片")
        self.open_btn.setMinimumWidth(120)
        top_bar.addWidget(self.open_btn)

        self.recognize_btn = QPushButton("开始识别")
        self.recognize_btn.setMinimumWidth(120)
        top_bar.addWidget(self.recognize_btn)
        # 兼容控制器的属性名
        self.start_button = self.recognize_btn
        top_bar.addStretch(1)
        self.main_layout.addLayout(top_bar)

        self.drop_area = DropLabel("拖入图片开始识别（支持 jpg/png/jpeg/bmp/webp）")
        self.main_layout.addWidget(self.drop_area)

        # 连接选择文件按钮到打开文件处理
        self.open_btn.clicked.connect(self._on_open_clicked)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(12)
        self.main_layout.addLayout(content_layout, 1)

        left_col = QVBoxLayout()
        left_col.addWidget(QLabel("上传原图"))
        self.upload_image_label = QLabel("暂无原图")
        self.upload_image_label.setAlignment(Qt.AlignCenter)
        self.upload_image_label.setMinimumSize(420, 240)
        self.upload_image_label.setStyleSheet("border: 1px solid #999; background: #fff;")
        left_col.addWidget(self.upload_image_label)

        left_col.addWidget(QLabel("车牌检测图（express）"))
        self.detect_image_label = QLabel("暂无检测图")
        self.detect_image_label.setAlignment(Qt.AlignCenter)
        self.detect_image_label.setMinimumSize(420, 280)
        self.detect_image_label.setStyleSheet("border: 1px solid #999; background: #f5f5f5;")
        left_col.addWidget(self.detect_image_label, 1)
        content_layout.addLayout(left_col, 2)

        middle_col = QVBoxLayout()
        middle_col.addWidget(QLabel("切割图（crops_data）"))
        self.crops_area = QScrollArea()
        self.crops_area.setWidgetResizable(True)
        self.crops_container = QWidget()
        self.crops_layout = QVBoxLayout(self.crops_container)
        self.crops_layout.setSpacing(8)
        self.crops_layout.addStretch(1)
        self.crops_area.setWidget(self.crops_container)
        middle_col.addWidget(self.crops_area, 1)
        content_layout.addLayout(middle_col, 2)

        right_col = QVBoxLayout()
        right_col.addWidget(QLabel("车牌号识别结果"))
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        right_col.addWidget(self.result_text, 1)
        content_layout.addLayout(right_col, 1)

    # 选择图片文件
    def choose_image_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        return file_path

    def _on_open_clicked(self):
        path = self.choose_image_file()
        if path:
            # 显示上传原图并同时展示检测预览（保持兼容）
            try:
                self.show_image(path)
            except Exception:
                pass
            try:
                self.show_detect_image(path)
            except Exception:
                pass
            try:
                if hasattr(self, "drop_area") and hasattr(self.drop_area, "image_dropped"):
                    self.drop_area.image_dropped.emit(path)
            except Exception:
                pass

    # 显示上传的原图（兼容接口）
    def show_uploaded_image(self, image_path: str):
        """兼容接口，调用 show_image 显示上传的原图"""
        # 如果存在 show_image 方法则调用，否则直接设置 upload_image_label
        try:
            if hasattr(self, 'show_image') and callable(getattr(self, 'show_image')):
                return self.show_image(image_path)
            pixmap = QPixmap(image_path)
            if pixmap.isNull():
                self.upload_image_label.setText("原图加载失败")
                return
            self.upload_image_label.setPixmap(
                pixmap.scaled(
                    self.upload_image_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        except Exception:
            pass

    # 兼容旧控制器方法名：显示图片路径（显示到状态栏）
    def show_image_path(self, image_path: str):
        """在窗口状态栏显示当前图片路径以兼容控制器调用"""
        try:
            msg = f"当前图片：{image_path}"
            # 确保有状态栏可用并显示消息，持续 6 秒
            if not self.statusBar():
                self.setStatusBar(QStatusBar(self))
            self.statusBar().showMessage(msg, 6000)
            # 额外：将 drop_area 的文字替换为路径，方便用户在界面上看到
            try:
                if hasattr(self, 'drop_area') and isinstance(self.drop_area, QLabel):
                    display = image_path if len(image_path) <= 80 else "..." + image_path[-77:]
                    self.drop_area.setText(display)
            except Exception:
                pass
        except Exception:
            pass

    def clear_results(self):
        """清理识别结果与切割图显示"""
        try:
            self.result_text.clear()
        except Exception:
            pass
        try:
            self.clear_crops()
        except Exception:
            pass

    # 清除切割图显示区域
    def clear_crops(self):
        while self.crops_layout.count() > 1:
            item = self.crops_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
                
    # 显示检测图
    def show_detect_image(self, image_path: str):
        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            self.detect_image_label.setText("检测图加载失败")
            return
        self.detect_image_label.setPixmap(
            pixmap.scaled(
                self.detect_image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
        )

    def show_crop_images(self, crop_paths):
        self.clear_crops()
        if not crop_paths:
            label = QLabel("暂无切割图")
            self.crops_layout.insertWidget(0, label)
            return

        for path in crop_paths:
            item = QLabel(path)
            item.setWordWrap(True)
            pixmap = QPixmap(path)
            if pixmap.isNull():
                # 备用方案：从二进制数据加载（处理长文件名或异常后缀）
                try:
                    with open(path, 'rb') as f:
                        data = f.read()
                    pixmap = QPixmap()
                    pixmap.loadFromData(data)
                except Exception:
                    pixmap = QPixmap()

            if not pixmap.isNull():
                item.setPixmap(pixmap.scaledToWidth(260, Qt.SmoothTransformation))
            self.crops_layout.insertWidget(self.crops_layout.count() - 1, item)

    def show_plate_texts(self, plate_numbers):
        if not plate_numbers:
            self.result_text.setPlainText("未检测到车牌")
            return
        lines = [f"{idx}. {plate}" for idx, plate in enumerate(plate_numbers, start=1)]
        self.result_text.setPlainText("\n".join(lines))
