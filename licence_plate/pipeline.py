from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from licence_plate.crop_plates_from_yolo import denorm_box, parse_yolo_label

YOLO_MODEL_PATH = r"B:\python\ultralytics\tests\runs\detect\train2\weights\best.pt"
OCR_MODEL_PATH = str(Path(__file__).resolve().parent / "saved_model" / "best.pth")
PROJECT_DIR = str(Path(__file__).resolve().parent / "data")
ANNOTATED_DIR = str(Path(__file__).resolve().parent / "expresss")
CROPS_DIR = Path(__file__).resolve().parent / "crops_data" / "train"

_OCR_MODEL = None
_OCR_DEVICE = None
_OCR_INFER = None


def _torch_load_error_message() -> str:
    return (
        "PyTorch 运行库加载失败（WinError 1114 / c10.dll）。\n"
        "请先安装/修复 Microsoft Visual C++ 2015-2022 x64 运行库，"
        "并确认 PyTorch 与当前 Python 位数和 CUDA/CPU 版本匹配。"
    )


def _get_ocr_runtime():
    global _OCR_MODEL, _OCR_DEVICE, _OCR_INFER
    import torch
    from licence_plate.demo import get_plate_result, init_model

    if _OCR_MODEL is None:
        try:
            use_cuda = torch.cuda.is_available()
        except Exception:
            use_cuda = False
        _OCR_DEVICE = torch.device("cuda" if use_cuda else "cpu")
        _OCR_MODEL = init_model(_OCR_DEVICE, OCR_MODEL_PATH)
        _OCR_INFER = get_plate_result
    return _OCR_DEVICE, _OCR_MODEL, _OCR_INFER


def _safe_read_image(image_path: str):
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imread(image_path)
    return image


def run_plate_pipeline(image_path: str) -> Dict[str, object]:
    from licence_plate.detect import run_plate_detection

    detect_result = run_plate_detection(
        image_path=image_path,
        model_path=YOLO_MODEL_PATH,
        project_dir=PROJECT_DIR,
        annotated_dir=ANNOTATED_DIR,
    )

    source_img = _safe_read_image(image_path)
    if source_img is None:
        raise ValueError(f"Cannot decode image: {image_path}")

    h, w = source_img.shape[:2]
    label_path = Path(detect_result["label_path"])

    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    crops: List[str] = []
    plate_texts: List[str] = []

    if label_path.exists():
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx, ln in enumerate(lines, start=1):
            parsed = parse_yolo_label(ln.split())
            if parsed is None:
                continue
            cls_id, box = parsed
            if cls_id != 0:
                continue

            x1, y1, x2, y2 = denorm_box(box, w, h)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = source_img[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                continue

            crop_name = f"{Path(image_path).stem}_plate{idx}.jpg"
            crop_path = CROPS_DIR / crop_name
            cv2.imwrite(str(crop_path), crop)

            device, model, infer_fn = _get_ocr_runtime()
            plate_no = infer_fn(crop, device, model, (48, 168))
            crops.append(str(crop_path))
            plate_texts.append(plate_no)

    return {
        "annotated_image_path": detect_result["annotated_image_path"],
        "crops": crops,
        "plate_numbers": plate_texts,
        "count": len(crops),
    }
