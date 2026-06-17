from pathlib import Path
import shutil
from typing import Dict, Any


def _torch_load_error_message() -> str:
    return (
        "PyTorch 运行库加载失败（WinError 1114 / c10.dll）。\n"
        "请先安装/修复 Microsoft Visual C++ 2015-2022 x64 运行库，"
        "并确认 PyTorch 与当前 Python 位数和 CUDA/CPU 版本匹配。"
    )


def run_plate_detection(
    image_path: str,
    model_path: str,
    project_dir: str,
    annotated_dir: str,
    conf: float = 0.25,
    iou: float = 0.6,
    imgsz: int = 1280,
    run_name: str = "detect",
) -> Dict[str, Any]:
    picture_path = Path(image_path)
    weight_path = Path(model_path)
    project_path = Path(project_dir)
    express_path = Path(annotated_dir)

    if not picture_path.exists():
        raise FileNotFoundError(f"Image not found: {picture_path}")
    if not weight_path.exists():
        raise FileNotFoundError(f"Model not found: {weight_path}")

    try:
        import torch
        from ultralytics import YOLO
    except OSError as exc:
        raise RuntimeError(_torch_load_error_message()) from exc
    except Exception as exc:
        raise RuntimeError(f"加载检测模型依赖失败: {exc}") from exc

    # Some Windows environments can import torch but fail during CUDA probing.
    # Fall back to CPU instead of crashing the GUI flow.
    try:
        use_gpu = torch.cuda.is_available()
    except Exception:
        use_gpu = False
    model = YOLO(str(weight_path))

    results = model.predict(
        source=str(picture_path),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=0 if use_gpu else "cpu",
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(project_path),
        name=run_name,
        exist_ok=True,
    )

    r0 = results[0]
    save_dir = Path(r0.save_dir)
    images_dir = save_dir / "images"
    labels_dir = save_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    express_path.mkdir(parents=True, exist_ok=True)

    original_image_path = images_dir / picture_path.name
    if not original_image_path.exists():
        shutil.copy2(str(picture_path), str(original_image_path))

    pred_image_path = save_dir / picture_path.name
    annotated_image_path = express_path / picture_path.name
    if pred_image_path.exists():
        shutil.move(str(pred_image_path), str(annotated_image_path))

    boxes = r0.boxes
    count = len(boxes) if boxes is not None else 0

    label_path = labels_dir / f"{picture_path.stem}.txt"
    return {
        "count": count,
        "save_dir": str(save_dir),
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "label_path": str(label_path),
        "annotated_image_path": str(annotated_image_path),
        "source_image_path": str(original_image_path),
    }


def main() -> None:
    run_plate_detection(
        image_path=r"B:\python\ai\licence_plate\picture\6f9a3ddf461842d5b75264cd8b05fa16_jpg.rf.e3fcb7ab3962637ed3f4f522ac371702.jpg",
        model_path=r"B:\python\ultralytics\tests\runs\detect\train2\weights\best.pt",
        project_dir=r"B:\python\ai\licence_plate\data",
        annotated_dir=r"B:\python\ai\licence_plate\expresss",
    )


if __name__ == "__main__":
    main()
