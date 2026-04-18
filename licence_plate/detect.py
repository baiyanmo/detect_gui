from pathlib import Path
import shutil
import torch
from ultralytics import YOLO


# 默认路径（可被参数覆盖）
PICTURE_PATH = Path(r"B:\python\ai\detect_gui\licence_plate\picture\6f9a3ddf461842d5b75264cd8b05fa16_jpg.rf.e3fcb7ab3962637ed3f4f522ac371702.jpg")
MODEL_PATH = Path(r"B:\python\ultralytics\tests\runs\detect\train2\weights\best.pt")
ANNOTATED_DIR = Path(r"B:\python\ai\detect_gui\licence_plate\expresss")

# 如果外部没有提供 project_dir，使用 licence_plate/data 作为默认
LICENCE_PLATE_DIR = Path(__file__).resolve().parents[0]
DEFAULT_PROJECT_DIR = LICENCE_PLATE_DIR / "data"
# 目标整理目录（最终结构）
TARGET_IMAGES_DIR = DEFAULT_PROJECT_DIR / "images"
TARGET_LABELS_DIR = DEFAULT_PROJECT_DIR / "labels"
TARGET_EXPRESS_DIR = LICENCE_PLATE_DIR / "express"


def main(
	picture_path: Path | str | None = None,
	model_path: Path | str | None = None,
	project_dir: Path | str | None = None,
	annotated_dir: Path | str | None = None,
	device: int | str | None = None,
	conf: float = 0.25,
	iou: float = 0.6,
	imgsz: int = 1280,
) -> None:
	pic = Path(picture_path) if picture_path is not None else PICTURE_PATH
	mdl = Path(model_path) if model_path is not None else MODEL_PATH
	proj = Path(project_dir) if project_dir is not None else DEFAULT_PROJECT_DIR
	ann = Path(annotated_dir) if annotated_dir is not None else ANNOTATED_DIR

	if not pic.exists():
		raise FileNotFoundError(f"Image not found: {pic}")
	if not mdl.exists():
		raise FileNotFoundError(f"Model not found: {mdl}")

	use_gpu = torch.cuda.is_available()
	device_arg = device if device is not None else (0 if use_gpu else "cpu")
	model = YOLO(str(mdl))

	# 运行检测并保存结果
	results = model.predict(
		source=str(pic),
		conf=conf,
		iou=iou,
		imgsz=imgsz,
		device=device_arg,
		save=True,
		save_txt=True,
		save_conf=True,
		project=str(proj),
		name="detect",
		exist_ok=True,
	)

	if not results:
		print("No results returned by model.predict()")
		return

	r0 = results[0]
	save_dir = Path(r0.save_dir)
	images_dir = save_dir / "images"
	labels_dir = save_dir / "labels"

	
	images_dir.mkdir(parents=True, exist_ok=True)
	labels_dir.mkdir(parents=True, exist_ok=True)
	ann.mkdir(parents=True, exist_ok=True)

	# 确保最终目标目录存在
	TARGET_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
	TARGET_LABELS_DIR.mkdir(parents=True, exist_ok=True)
	TARGET_EXPRESS_DIR.mkdir(parents=True, exist_ok=True)

	# 保存原始输入图到 images 子目录
	original_image_path = images_dir / pic.name
	if not original_image_path.exists():
		shutil.copy2(str(pic), str(original_image_path))
	# 复制一份到统一的 data/images 目录
	unified_image_path = TARGET_IMAGES_DIR / pic.name
	if not unified_image_path.exists():
		shutil.copy2(str(pic), str(unified_image_path))

	# 将 save_dir 根目录或 images 子目录中所有可视化输出图移动到 ANNOTATED_DIR
	# 保留原始输入图（已复制到 images 子目录）
	# 将 save_dir 根目录或 images 子目录中所有可视化输出图移动到 ANNOTATED_DIR
	for candidate in [save_dir, images_dir]:
		if candidate.exists() and candidate.is_dir():
			for f in candidate.iterdir():
				if f.is_file():
					# 跳过原始输入图（已复制为 images/<name>）
					if f.name == pic.name:
						continue
					# 仅移动常见图片扩展
					if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}:
						target = ann / f.name
						if target.exists():
							stem = target.stem
							suff = target.suffix
							idx = 1
							while True:
								new_name = f"{stem}_{idx}{suff}"
								new_target = ann / new_name
								if not new_target.exists():
									target = new_target
									break
								idx += 1
						shutil.move(str(f), str(target))
						# 同时复制一份到 TARGET_EXPRESS_DIR
						try:
							express_target = TARGET_EXPRESS_DIR / target.name
							if not express_target.exists():
								shutil.copy2(str(target), str(express_target))
						except Exception:
							pass

	# 将所有 label 文件（.txt）保留在 data/detect/labels 下
	# ultralytics 可能已写入 save_dir/labels, 也可能在 save_dir 根
	# 移动 root 下的 txt 到 labels_dir
	for f in save_dir.iterdir():
		if f.is_file() and f.suffix == '.txt':
			dest = labels_dir / f.name
			if dest.exists():
				dest = labels_dir / f"{f.stem}_dup{f.suffix}"
			shutil.move(str(f), str(dest))
			# 复制到统一 labels 目录
			try:
				unified_label = TARGET_LABELS_DIR / dest.name
				if not unified_label.exists():
					shutil.copy2(str(dest), str(unified_label))
			except Exception:
				pass

	# 如果存在 save_dir/labels 子目录，也将其内容确保在 labels_dir
	possible_labels_dir = save_dir / 'labels'
	if possible_labels_dir.exists() and possible_labels_dir.is_dir():
		for f in possible_labels_dir.iterdir():
			if f.is_file():
				dest = labels_dir / f.name
				if dest.exists():
					dest = labels_dir / f"{f.stem}_dup{f.suffix}"
				shutil.move(str(f), str(dest))
				try:
					unified_label = TARGET_LABELS_DIR / dest.name
					if not unified_label.exists():
						shutil.copy2(str(dest), str(unified_label))
				except Exception:
					pass

	boxes = getattr(r0, 'boxes', None)
	count = len(boxes) if (boxes is not None) else 0
	print(f"Detections: {count}")

	if count > 0:
		xyxy = boxes.xyxy.cpu().numpy().astype(int)
		confs = boxes.conf.cpu().numpy()
		clss = boxes.cls.cpu().numpy().astype(int)
		for i, (box, c, cls_id) in enumerate(zip(xyxy, confs, clss), start=1):
			x1, y1, x2, y2 = box.tolist()
			print(
				f"#{i}: cls={cls_id}, conf={c:.4f}, "
				f"box=({x1},{y1},{x2},{y2})"
			)

	print(f"Saved result root: {save_dir}")
	print(f"Original image dir: {images_dir}")
	print(f"Annotated image dir: {ann}")
	print(f"Label dir: {labels_dir}")


if __name__ == "__main__":
	main()

# 供外部调用的接口函数
def run_plate_detection(
	image_path: str,
	model_path: str,
	project_dir: str,
	annotated_dir: str,
):
	"""外部接口：设置路径并调用 main().

	- 将 `project_dir` 传给 ultralytics 的 `project` 参数，
	  使生成的 `detect/images` 与 `detect/labels` 写入到指定数据目录下。
	- `annotated_dir` 用于保存可视化标注图（expresss 目录）。
	"""
	# 直接将参数传给 main()，避免依赖或修改全局变量
	main(
		picture_path=Path(image_path),
		model_path=Path(model_path),
		project_dir=Path(project_dir),
		annotated_dir=Path(annotated_dir),
	)