# 车牌识别 GUI

基于 PyQt5 和深度学习（LPRNet + YOLO）的车牌检测与识别桌面应用。支持图片拖拽或文件选择，自动定位车牌区域并识别车牌号码。

## 功能特点

- **图形化界面（GUI）**：基于 PyQt5，支持拖拽图片或点击按钮选择图片
- **车牌检测**：使用 YOLO 目标检测模型定位车牌区域
- **车牌识别**：使用 LPRNet（License Plate Recognition Network）识别车牌字符
- **多格式支持**：支持常见图片格式（JPG、PNG、BMP 等）
- **启动诊断**：自动记录运行环境信息便于调试

## 项目结构

```
detect_gui/
├── gui_main.py           # 主窗口界面（PyQt5 QMainWindow）
├── app_controller.py     # MVC 控制器，连接视图与模型
├── main.py               # 程序入口
├── tools/                # 辅助工具与日志
├── licence_plate/        # 车牌识别核心模块
│   ├── detect.py         # YOLO 车牌检测
│   ├── pipeline.py       # 检测 → 裁剪 → 识别完整流水线
│   ├── LPRNet.py         # LPRNet 车牌字符识别网络
│   ├── alphabets.py      # 字符集映射
│   ├── crop_plates_from_yolo.py  # 根据 YOLO 结果裁剪车牌区域
│   ├── plateNet.py       # 车牌网络辅助
│   ├── saved_model/      # 训练好的模型权重
│   └── datasets/         # 数据集
└── gui_invoke.py         # 外部调用脚本
```

## 环境依赖

- Python 3.8+
- PyQt5
- PyTorch
- OpenCV
- Ultralytics (YOLO)

### 安装依赖

```bash
pip install PyQt5 torch opencv-python ultralytics
```

## 快速开始

```bash
cd detect_gui
python main.py
```

1. 程序启动后会显示车牌识别窗口
2. 拖拽一张包含车牌的图片到虚线框中，或点击按钮选择图片
3. 程序自动检测并识别车牌号码，结果显示在界面中

## 许可证

仅供学习交流使用。