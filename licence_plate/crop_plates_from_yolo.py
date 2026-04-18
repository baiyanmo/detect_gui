from pathlib import Path
import argparse

import cv2
import numpy as np
from tqdm import tqdm


def parse_yolo_label(parts):
    # 兼容两种 YOLO 标注：
    # 1) 检测框格式：cls xc yc w h
    #    以及带置信度格式：cls xc yc w h conf
    # 2) 分割多边形格式：cls x1 y1 x2 y2 ...（归一化坐标）
    if len(parts) == 5:
        cls = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:])
        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2
        return cls, (x1, y1, x2, y2)

    if len(parts) == 6:
        cls = int(float(parts[0]))
        xc, yc, w, h = map(float, parts[1:5])
        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2
        return cls, (x1, y1, x2, y2)

    if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
        cls = int(float(parts[0]))
        coords = list(map(float, parts[1:]))
        xs = coords[0::2]
        ys = coords[1::2]
        x1 = max(0.0, min(xs))
        y1 = max(0.0, min(ys))
        x2 = min(1.0, max(xs))
        y2 = min(1.0, max(ys))
        return cls, (x1, y1, x2, y2)

    return None


def denorm_box(box, width, height):
    # 将 [0,1] 归一化坐标映射回图像像素坐标，并裁剪到图像边界内
    x1, y1, x2, y2 = box
    x1 = int(max(0, min(width - 1, round(x1 * width))))
    y1 = int(max(0, min(height - 1, round(y1 * height))))
    x2 = int(max(0, min(width - 1, round(x2 * width))))
    y2 = int(max(0, min(height - 1, round(y2 * height))))
    return x1, y1, x2, y2


def main():
    # 命令行参数：从 YOLO 标签中裁剪车牌图块
    parser = argparse.ArgumentParser(description="Crop plate patches from YOLO labels")
    # 数据集根目录，预期结构为 root/train|valid/{images,labels}
    parser.add_argument("--root", type=Path, default=Path(r"B:\python\ai\licence_plate\data"))
    # 裁剪图输出目录，脚本会在其下创建 train/val 子目录
    parser.add_argument("--output", type=Path, default=Path(r"B:\python\ai\licence_plate\crops_data"))
    # 只处理指定类别（通常 0 表示车牌）
    parser.add_argument("--target-class", type=int, default=0)
    # x/y 方向扩框比例，避免裁剪过紧导致字符被截断
    parser.add_argument("--pad-x", type=float, default=0.08, help="padding ratio on box width")
    parser.add_argument("--pad-y", type=float, default=0.20, help="padding ratio on box height")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # 数据集目录映射：源目录名 -> 输出 split 名
    # 自动识别规则：
    # 1) 若存在 train/valid，则按标准结构处理
    # 2) 否则若存在 detect，则将 detect 当作 train 处理
    split_pairs = []
    train_exists = (args.root / "train" / "images").exists() and (args.root / "train" / "labels").exists()
    valid_exists = (args.root / "valid" / "images").exists() and (args.root / "valid" / "labels").exists()
    detect_exists = (args.root / "detect" / "images").exists() and (args.root / "detect" / "labels").exists()

    if train_exists:
        split_pairs.append(("train", "train"))
    if valid_exists:
        split_pairs.append(("valid", "val"))

    if not split_pairs and detect_exists:
        split_pairs.append(("detect", "train"))
        print("[Info] Found detect/images and detect/labels, using detect as train split.")

    if not split_pairs:
        raise FileNotFoundError(
            "No valid input folders found under root. Expected train/valid or detect with images+labels."
        )
    total_crops = 0
    # 记录裁剪结果与来源图像的对应关系，便于后续标注与追溯
    index_lines = ["crop_rel_path,source_image,split"]

    for split_dir, split_name in split_pairs:
        image_dir = args.root / split_dir / "images"
        label_dir = args.root / split_dir / "labels"
        out_dir = args.output / split_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # 收集当前 split 下可读图像
        images = sorted([p for p in image_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])

        for img_path in tqdm(images, desc=f"cropping-{split_name}"):
            label_path = label_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue

            image = cv2.imread(str(img_path))
            if image is None:
                continue
            h, w = image.shape[:2]

            lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            local_id = 0

            for ln in lines:
                parsed = parse_yolo_label(ln.split())
                if parsed is None:
                    continue
                cls, box = parsed
                # 仅裁剪目标类别（默认 0=车牌）
                if cls != args.target_class:
                    continue

                x1, y1, x2, y2 = denorm_box(box, w, h)
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 2 or bh <= 2:
                    continue

                pad_x = int(max(2, bw * args.pad_x))
                pad_y = int(max(2, bh * args.pad_y))

                x1p = max(0, x1 - pad_x)
                y1p = max(0, y1 - pad_y)
                x2p = min(w - 1, x2 + pad_x)
                y2p = min(h - 1, y2 + pad_y)
                if x2p <= x1p or y2p <= y1p:
                    continue

                # 按扩框后的区域裁剪车牌 patch
                crop = image[y1p:y2p, x1p:x2p]
                local_id += 1
                save_name = f"{img_path.stem}_plate{local_id}.jpg"
                save_path = out_dir / save_name
                cv2.imwrite(str(save_path), crop)

                # 相对路径写入索引，便于后续构建 OCR 标注文件
                rel = save_path.relative_to(args.output.parent).as_posix()
                index_lines.append(f"{rel},{img_path.name},{split_name}")
                total_crops += 1

    # 在 crops 同级目录输出索引表
    index_path = args.output.parent / "crop_index.csv"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"Done. total_crops={total_crops}")
    print(f"Crop index saved to: {index_path}")


if __name__ == "__main__":
    main()


# 核心：对单张图片与对应标签进行裁剪并保存到 output_dir，返回生成的裁剪图片路径列表
def crop_from_label(image_path, label_path, output_dir, pad_x=0.08, pad_y=0.20, target_class=0):
    from pathlib import Path

    image_path = Path(image_path)
    label_path = Path(label_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        return []
    h, w = image.shape[:2]

    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    local_id = 0
    saved = []

    for ln in lines:
        parsed = parse_yolo_label(ln.split())
        if parsed is None:
            continue
        cls, box = parsed
        if cls != target_class:
            continue

        x1, y1, x2, y2 = denorm_box(box, w, h)
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 2 or bh <= 2:
            continue

        pad_x_px = int(max(2, bw * pad_x))
        pad_y_px = int(max(2, bh * pad_y))

        x1p = max(0, x1 - pad_x_px)
        y1p = max(0, y1 - pad_y_px)
        x2p = min(w - 1, x2 + pad_x_px)
        y2p = min(h - 1, y2 + pad_y_px)
        if x2p <= x1p or y2p <= y1p:
            continue

        crop = image[y1p:y2p, x1p:x2p]
        local_id += 1
        # 生成更短、更稳健的文件名：去掉 .rf.* 等长后缀
        orig_stem = image_path.stem
        if '.rf.' in orig_stem:
            orig_stem = orig_stem.split('.rf.')[0]
        save_name = f"{orig_stem}_plate{local_id}.png"
        save_path = output_dir / save_name
        # 使用 PNG 保存以提高兼容性
        cv2.imwrite(str(save_path), crop)
        saved.append(str(save_path))

    return saved


# 供外部调用的接口函数：直接将单张图片的裁剪结果保存到指定目录
def crop_image(image_path, label_path, output_dir, pad_x=0.08, pad_y=0.20, target_class=0):
    # 接受 Path 或字符串路径
    return crop_from_label(image_path=image_path, label_path=label_path, output_dir=output_dir, pad_x=pad_x, pad_y=pad_y, target_class=target_class)
    