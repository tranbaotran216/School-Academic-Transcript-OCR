import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = REPO_ROOT / "datasets" / "hocba_word"
DEFAULT_VIETOCR_ROOT = REPO_ROOT / "vietnamese-ocr" / "vietocr"
DEFAULT_WORK_DIR = REPO_ROOT / "seminar" / "vietocr_hocba_runs" / "default"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune pbcquoc/vietocr on datasets/hocba_word."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--vietocr-root", type=Path, default=DEFAULT_VIETOCR_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--valid-every", type=int, default=250)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--metrics", type=int, default=260)
    parser.add_argument("--image-height", type=int, default=32)
    parser.add_argument("--image-min-width", type=int, default=32)
    parser.add_argument("--image-max-width", type=int, default=512)
    parser.add_argument("--beamsearch", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Continue training from a Trainer checkpoint; --iters means extra iterations.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")

    parser.add_argument("--fix-mojibake", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clahe-mode", choices=["none", "gray", "lab"], default="none")
    parser.add_argument("--remove-lines", action="store_true")
    parser.add_argument("--deskew", action="store_true")
    parser.add_argument("--white-balance", action="store_true")
    parser.add_argument("--normalize-background", action="store_true")

    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rotate-degrees", type=float, default=3.0)
    parser.add_argument("--augment-table-lines", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--augment-contrast", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def require_cv2(feature):
    if cv2 is None:
        raise ModuleNotFoundError(
            f"{feature} requires opencv-python. Install it with: pip install opencv-python"
        )


def maybe_fix_mojibake(text: str) -> str:
    """Fix common UTF-8-as-Latin-1 mojibake, e.g. TÃ­ch -> Tich with accents."""
    try:
        fixed = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        return text
    return fixed if replacement_score(fixed) <= replacement_score(text) else text


def replacement_score(text: str) -> int:
    return text.count("Ã") + text.count("Â") + text.count("áº") + text.count("á»") + text.count("\ufffd")


def clean_label(item, fix_mojibake: bool) -> str:
    labels = item.get("labels") or []
    label = " ".join(str(x) for x in labels).strip()
    if fix_mojibake:
        label = maybe_fix_mojibake(label)
    return " ".join(label.replace("\t", " ").split())


def apply_gray_clahe(bgr):
    require_cv2("CLAHE")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = clahe.apply(gray)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def apply_lab_clahe(bgr):
    require_cv2("LAB CLAHE")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def simple_white_balance(bgr):
    result = bgr.astype(np.float32)
    avg = result.reshape(-1, 3).mean(axis=0)
    scale = avg.mean() / np.maximum(avg, 1.0)
    result *= scale
    return np.clip(result, 0, 255).astype(np.uint8)


def normalize_background(bgr):
    require_cv2("background normalization")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kernel = max(15, int(min(gray.shape[:2]) / 6) | 1)
    background = cv2.medianBlur(gray, kernel)
    normalized = cv2.divide(gray, background, scale=255)
    return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)


def remove_table_lines(bgr):
    require_cv2("line removal")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, gray.shape[1] // 4), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, gray.shape[0] // 2)))
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=1)
    line_mask = cv2.bitwise_or(h_lines, v_lines)
    return cv2.inpaint(bgr, line_mask, 3, cv2.INPAINT_TELEA)


def estimate_skew_angle(bgr):
    require_cv2("deskew")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 20:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) > 8:
        return 0.0
    return float(angle)


def rotate_bgr(bgr, angle):
    require_cv2("image rotation")
    if abs(angle) < 0.05:
        return bgr
    h, w = bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        bgr,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_image(src_path, dst_path, args):
    require_cv2("preprocessing")
    bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(src_path)

    if args.white_balance:
        bgr = simple_white_balance(bgr)
    if args.normalize_background:
        bgr = normalize_background(bgr)
    if args.clahe_mode == "gray":
        bgr = apply_gray_clahe(bgr)
    elif args.clahe_mode == "lab":
        bgr = apply_lab_clahe(bgr)
    if args.remove_lines:
        bgr = remove_table_lines(bgr)
    if args.deskew:
        bgr = rotate_bgr(bgr, estimate_skew_angle(bgr))

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dst_path), bgr)
    if not ok:
        raise RuntimeError(f"Could not write {dst_path}")


def preprocess_enabled(args):
    return any(
        [
            args.clahe_mode != "none",
            args.remove_lines,
            args.deskew,
            args.white_balance,
            args.normalize_background,
        ]
    )


def prepare_annotations(args):
    dataset_root = args.dataset_root.resolve()
    metadata_path = (args.metadata or dataset_root / "dataset_metadata.json").resolve()
    source_image_root = dataset_root / "images"
    data_root = args.work_dir.resolve() / "data"
    image_root = data_root / "images"
    ann_dir = data_root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    rows_by_split = {"train": [], "val": [], "test": []}
    chars = set()
    missing = []
    for item in metadata:
        split = item.get("split")
        if split not in rows_by_split:
            continue
        label = clean_label(item, args.fix_mojibake)
        rel_path = Path(item["image_file"])
        src_path = source_image_root / rel_path
        dst_rel = Path("images") / rel_path
        dst_path = data_root / dst_rel
        if not src_path.exists():
            missing.append(str(src_path))
            continue
        if preprocess_enabled(args):
            if args.force_rebuild or not dst_path.exists():
                preprocess_image(src_path, dst_path, args)
        else:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            if args.force_rebuild and dst_path.exists():
                dst_path.unlink()
            if not dst_path.exists():
                shutil.copy2(src_path, dst_path)

        chars.update(label)
        rows_by_split[split].append((dst_rel.as_posix(), label))

    ann_paths = {}
    for split, rows in rows_by_split.items():
        ann_path = ann_dir / f"{split}.txt"
        with ann_path.open("w", encoding="utf-8", newline="\n") as f:
            for image_file, label in rows:
                f.write(f"{image_file}\t{label}\n")
        ann_paths[split] = ann_path

    vocab = "".join(sorted(chars))
    stats = {
        "metadata": str(metadata_path),
        "data_root": str(data_root),
        "counts": {split: len(rows) for split, rows in rows_by_split.items()},
        "missing_count": len(missing),
        "vocab_size": len(vocab),
        "fix_mojibake": args.fix_mojibake,
        "preprocess": {
            "clahe_mode": args.clahe_mode,
            "remove_lines": args.remove_lines,
            "deskew": args.deskew,
            "white_balance": args.white_balance,
            "normalize_background": args.normalize_background,
        },
    }
    (args.work_dir / "prepare_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if missing:
        print(f"Warning: skipped {len(missing)} missing images. First missing: {missing[0]}")
    return data_root, ann_paths, vocab


class HocbaAugmentor:
    def __init__(self, rotate_degrees=3.0, table_lines=True, contrast=True):
        self.rotate_degrees = rotate_degrees
        self.table_lines = table_lines
        self.contrast = contrast

    def __call__(self, img):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")

        if self.rotate_degrees > 0 and np.random.rand() < 0.7:
            angle = float(np.random.uniform(-self.rotate_degrees, self.rotate_degrees))
            img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))

        if self.contrast and np.random.rand() < 0.35:
            require_cv2("contrast augmentation")
            arr = np.array(img)
            mode = np.random.choice(["gray_clahe", "lab_clahe", "low_contrast"])
            if mode == "gray_clahe":
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                arr = cv2.cvtColor(apply_gray_clahe(arr), cv2.COLOR_BGR2RGB)
            elif mode == "lab_clahe":
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                arr = cv2.cvtColor(apply_lab_clahe(arr), cv2.COLOR_BGR2RGB)
            else:
                arr = np.clip(arr.astype(np.float32) * 0.75 + 30, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)

        if self.table_lines and np.random.rand() < 0.25:
            draw = ImageDraw.Draw(img)
            w, h = img.size
            color = tuple(int(x) for x in np.random.randint(120, 210, size=3))
            if h > 8:
                y = int(np.random.randint(1, h - 1))
                draw.line([(0, y), (w, y)], fill=color, width=1)
            if w > 8 and np.random.rand() < 0.5:
                x = int(np.random.randint(1, w - 1))
                draw.line([(x, 0), (x, h)], fill=color, width=1)

        return img


def build_config(args, data_root, ann_paths, vocab):
    vietocr_root = args.vietocr_root.resolve()
    config_path = (args.config or vietocr_root / "config.yml").resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["device"] = args.device
    config["vocab"] = vocab
    config["dataset"]["name"] = "hocba_word"
    config["dataset"]["data_root"] = str(data_root)
    config["dataset"]["train_annotation"] = os.path.relpath(ann_paths["train"], data_root)
    config["dataset"]["valid_annotation"] = os.path.relpath(ann_paths["val"], data_root)
    config["dataset"]["image_height"] = args.image_height
    config["dataset"]["image_min_width"] = args.image_min_width
    config["dataset"]["image_max_width"] = args.image_max_width
    config["trainer"]["iters"] = args.iters
    config["trainer"]["batch_size"] = args.batch_size
    config["trainer"]["print_every"] = args.print_every
    config["trainer"]["valid_every"] = args.valid_every
    config["trainer"]["checkpoint_every"] = args.checkpoint_every
    config["trainer"]["metrics"] = args.metrics
    config["trainer"]["checkpoint"] = str(args.work_dir / "checkpoints" / "checkpoint.pth")
    config["trainer"]["export"] = str(args.work_dir / "weights" / "best.pth")
    config["trainer"]["log"] = str(args.work_dir / "train.log")
    config["optimizer"]["max_lr"] = args.max_lr
    config["dataloader"]["num_workers"] = args.num_workers
    config["dataloader"]["pin_memory"] = args.device.startswith("cuda")
    config["predictor"]["beamsearch"] = args.beamsearch
    config["aug"]["image_aug"] = args.augment
    config["aug"]["masked_language_model"] = True
    config["quiet"] = False
    return config


def import_vietocr(vietocr_root):
    parent = str(vietocr_root.resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from vietocr.vietocr.model.trainer import Trainer

    return Trainer


def reset_lmdb_dirs(work_dir):
    for name in ["train_hocba_word", "valid_hocba_word", "test_hocba_word"]:
        path = (work_dir / name).resolve()
        if path.exists():
            if work_dir.resolve() not in path.parents:
                raise RuntimeError(f"Refusing to remove LMDB outside work dir: {path}")
            shutil.rmtree(path)


def evaluate_test_set(trainer, config, data_root, test_ann_path):
    test_gen = trainer.data_gen(
        "test_hocba_word",
        str(data_root),
        os.path.relpath(test_ann_path, data_root),
        masked_language_model=False,
        transform=None,
    )
    original_valid_gen = trainer.valid_gen
    trainer.valid_gen = test_gen
    acc_full_seq, acc_per_char = trainer.precision(sample=None)
    trainer.valid_gen = original_valid_gen
    result = {
        "test_acc_full_seq": float(acc_full_seq),
        "test_acc_per_char": float(acc_per_char),
    }
    result_path = Path(config["trainer"]["export"]).resolve().parents[1] / "test_metrics.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.vietocr_root = args.vietocr_root.resolve()
    args.work_dir = args.work_dir.resolve()
    if args.config is not None:
        args.config = args.config.resolve()
    if args.metadata is not None:
        args.metadata = args.metadata.resolve()
    if args.resume_checkpoint is not None:
        args.resume_checkpoint = args.resume_checkpoint.resolve()
    if preprocess_enabled(args):
        require_cv2("preprocessing")
    if not args.prepare_only:
        require_cv2("VietOCR LMDB dataset creation/training")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    data_root, ann_paths, vocab = prepare_annotations(args)
    if args.prepare_only:
        return

    if args.force_rebuild:
        reset_lmdb_dirs(args.work_dir.resolve())
    os.chdir(args.work_dir)

    Trainer = import_vietocr(args.vietocr_root)
    config = build_config(args, data_root, ann_paths, vocab)
    config_path = args.work_dir / "vietocr_hocba_config.yml"
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    augmentor = HocbaAugmentor(
        rotate_degrees=args.rotate_degrees,
        table_lines=args.augment_table_lines,
        contrast=args.augment_contrast,
    )
    trainer = Trainer(
        config,
        pretrained=not args.no_pretrained and args.resume_checkpoint is None,
        augmentor=augmentor,
    )
    if args.resume_checkpoint is not None:
        trainer.load_checkpoint(str(args.resume_checkpoint))
        print(f"Resumed checkpoint: {args.resume_checkpoint}")
        print(f"Continue from iter {trainer.iter}; training {args.iters} more iterations.")
    trainer.train()
    trainer.save_checkpoint(config["trainer"]["checkpoint"])
    if not args.skip_test:
        evaluate_test_set(trainer, config, data_root, ann_paths["test"])


if __name__ == "__main__":
    main()
