import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = ROOT / "out" / "paddleocr3_hocba_runs" / "det_rec_v1" / "data_paddleocr"
DEFAULT_DET_OUTPUT_DIR = ROOT / "kaggle_output" / "detection" / "det_output"
DEFAULT_REC_OUTPUT_DIR = ROOT / "kaggle_output" / "recognition"
DEFAULT_EVAL_DIR = ROOT / "paddleocr_evaluate_outputs"
DEFAULT_PADDLEOCR_ROOT = Path(os.environ.get("PADDLEOCR_ROOT", ROOT / "PaddleOCR"))


Point = Tuple[float, float]
Polygon = List[Point]


@dataclass
class ResolvedPaths:
    data_root: Path
    det_output_dir: Path
    rec_output_dir: Path
    det_cfg: Path
    rec_cfg: Path
    dict_path: Path
    det_ckpt: Path
    rec_ckpt: Path
    det_infer_dir: Path
    rec_infer_dir: Path


def checkpoint_prefix(path: Path) -> Path:
    return path.with_suffix("") if path.suffix == ".pdparams" else path


def find_checkpoint_prefix(output_dir: Path, preferred: Sequence[str]) -> Path:
    for name in preferred:
        direct = [output_dir / name, output_dir / f"{name}.pdparams"]
        nested = list(output_dir.rglob(f"{name}.pdparams"))
        for item in direct + nested:
            prefix = checkpoint_prefix(item)
            if prefix.with_suffix(".pdparams").exists():
                return prefix
    candidates = list(output_dir.rglob("*.pdparams"))
    if not candidates:
        raise FileNotFoundError(f"Cannot find .pdparams under {output_dir}")
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.stat().st_size), reverse=True)
    return checkpoint_prefix(candidates[0])


def is_exported_model_dir(path: Path) -> bool:
    if not path.exists():
        return False
    has_params = (path / "inference.pdiparams").exists()
    has_model = (path / "inference.json").exists() or (path / "inference.pdmodel").exists()
    return has_params and has_model


def read_export_model_name(infer_dir: Path, cfg_path: Optional[Path] = None) -> Optional[str]:
    for path in [infer_dir / "inference.yml", cfg_path]:
        if not path or not Path(path).exists():
            continue
        try:
            import yaml

            cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            model_name = cfg.get("Global", {}).get("model_name")
            if model_name:
                return str(model_name)
        except Exception:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.strip().startswith("model_name:"):
                    return line.split(":", 1)[1].strip()
    return None


def first_existing(paths: Iterable[Optional[Path]]) -> Optional[Path]:
    for path in paths:
        if path and Path(path).exists():
            return Path(path)
    return None


def run_command(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
    print("$", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), cwd=str(cwd) if cwd else None, check=True)


def export_inference_model(
    task: str,
    paddleocr_root: Path,
    cfg_path: Path,
    ckpt_prefix: Path,
    infer_dir: Path,
    device: str,
    dict_path: Optional[Path] = None,
) -> Path:
    if is_exported_model_dir(infer_dir):
        return infer_dir
    if not (paddleocr_root / "tools" / "export_model.py").exists():
        raise FileNotFoundError(
            f"Need PaddleOCR repo to export {task}: {paddleocr_root}. "
            "Set --paddleocr-root or pre-export --det-infer-dir/--rec-infer-dir."
        )
    infer_dir.mkdir(parents=True, exist_ok=True)
    overrides = [
        f"Global.pretrained_model={ckpt_prefix.as_posix()}",
        f"Global.save_inference_dir={infer_dir.as_posix()}",
        f"Global.device={device}",
    ]
    if task == "rec" and dict_path:
        overrides.extend(
            [
                f"Global.character_dict_path={dict_path.as_posix()}",
                f"PostProcess.character_dict_path={dict_path.as_posix()}",
                "Global.max_text_length=256",
                "Global.use_space_char=True",
            ]
        )
    cmd = [sys.executable, "tools/export_model.py", "-c", str(cfg_path), "-o", *overrides]
    run_command(cmd, cwd=paddleocr_root)
    if not is_exported_model_dir(infer_dir):
        raise RuntimeError(f"Export finished but inference model is incomplete: {infer_dir}")
    return infer_dir


def resolve_paths(args: argparse.Namespace) -> ResolvedPaths:
    data_root = Path(args.data_root or DEFAULT_DATA_ROOT)
    det_output_dir = Path(args.det_output_dir or DEFAULT_DET_OUTPUT_DIR)
    rec_output_dir = Path(args.rec_output_dir or DEFAULT_REC_OUTPUT_DIR)
    det_cfg = Path(args.det_cfg or det_output_dir / "config.yml")
    rec_cfg = Path(args.rec_cfg or rec_output_dir / "config.yml")
    dict_path = Path(args.dict_path or data_root / "rec" / "ppocr_hocba_vn_dict.txt")
    det_ckpt = checkpoint_prefix(Path(args.det_ckpt)) if args.det_ckpt else find_checkpoint_prefix(det_output_dir, ("best_accuracy", "latest"))
    rec_ckpt = checkpoint_prefix(Path(args.rec_ckpt)) if args.rec_ckpt else find_checkpoint_prefix(rec_output_dir, ("best_accuracy", "latest"))
    det_infer_dir = Path(args.det_infer_dir) if args.det_infer_dir else det_output_dir / "inference"
    rec_infer_dir = Path(args.rec_infer_dir) if args.rec_infer_dir else rec_output_dir / "inference"
    return ResolvedPaths(
        data_root=data_root,
        det_output_dir=det_output_dir,
        rec_output_dir=rec_output_dir,
        det_cfg=det_cfg,
        rec_cfg=rec_cfg,
        dict_path=dict_path,
        det_ckpt=det_ckpt,
        rec_ckpt=rec_ckpt,
        det_infer_dir=det_infer_dir,
        rec_infer_dir=rec_infer_dir,
    )


def ensure_inference_models(args: argparse.Namespace, paths: ResolvedPaths) -> ResolvedPaths:
    paddleocr_root = Path(args.paddleocr_root or DEFAULT_PADDLEOCR_ROOT)
    paths.det_infer_dir = export_inference_model(
        "det", paddleocr_root, paths.det_cfg, paths.det_ckpt, paths.det_infer_dir, args.device
    )
    paths.rec_infer_dir = export_inference_model(
        "rec", paddleocr_root, paths.rec_cfg, paths.rec_ckpt, paths.rec_infer_dir, args.device, paths.dict_path
    )
    return paths


def read_det_label_file(label_path: Path, data_dir: Path) -> List[Dict[str, Any]]:
    rows = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, raw = line.split("\t", 1)
            labels = json.loads(raw)
            boxes = []
            texts = []
            for item in labels:
                points = item.get("points") or item.get("poly") or item.get("polygon")
                if points:
                    boxes.append([(float(x), float(y)) for x, y in points])
                    texts.append(str(item.get("transcription", "")))
            rows.append({"image": data_dir / rel, "rel": rel, "boxes": boxes, "texts": texts})
    return rows


def read_rec_label_file(label_path: Path, data_dir: Path) -> List[Tuple[Path, str]]:
    rows = []
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, text = line.split("\t", 1)
            rows.append((data_dir / rel, text))
    return rows


def polygon_area(poly: Polygon) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(poly):
        x2, y2 = poly[(i + 1) % len(poly)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def bbox_from_poly(poly: Polygon) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def bbox_iou(a: Polygon, b: Polygon) -> float:
    ax1, ay1, ax2, ay2 = bbox_from_poly(a)
    bx1, by1, bx2, by2 = bbox_from_poly(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter, 1e-9)
    return inter / union


def greedy_match_boxes(gt_boxes: List[Polygon], pred_boxes: List[Polygon], iou_thr: float) -> Tuple[List[Tuple[int, int, float]], int, int, int]:
    candidates = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            iou = bbox_iou(gt, pred)
            if iou >= iou_thr:
                candidates.append((iou, gi, pi))
    candidates.sort(reverse=True)
    used_g, used_p, matches = set(), set(), []
    for iou, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matches.append((gi, pi, iou))
    tp = len(matches)
    return matches, tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, gt: str) -> float:
    return edit_distance(list(pred), list(gt)) / max(len(gt), 1)


def wer(pred: str, gt: str) -> float:
    return edit_distance(pred.split(), gt.split()) / max(len(gt.split()), 1)


def result_json(res: Any) -> Dict[str, Any]:
    if hasattr(res, "json"):
        js = res.json
        return js() if callable(js) else js
    if isinstance(res, dict):
        return res
    return {}


def extract_det_boxes(res: Any) -> List[Polygon]:
    js = result_json(res)
    if "res" in js and isinstance(js["res"], dict):
        js = js["res"]
    for key in ("dt_polys", "dt_boxes", "boxes", "points", "polygons", "rec_polys", "det_polys"):
        value = js.get(key)
        if value is None:
            continue
        boxes = []
        for box in value:
            if len(box) == 4 and all(isinstance(x, (int, float)) for x in box):
                x1, y1, x2, y2 = map(float, box)
                boxes.append([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
            else:
                boxes.append([(float(x), float(y)) for x, y in box])
        return boxes
    return []


def extract_rec_text(res: Any) -> Tuple[str, Optional[float]]:
    js = result_json(res)
    if "res" in js and isinstance(js["res"], dict):
        js = js["res"]
    for key in ("rec_text", "text", "pred", "label"):
        if key in js:
            return str(js.get(key, "")), js.get("rec_score", js.get("score"))
    if isinstance(res, (list, tuple)) and res:
        if isinstance(res[0], str):
            return res[0], res[1] if len(res) > 1 else None
    return "", None


def predict_det(paths: List[Path], infer_dir: Path, device: str) -> Dict[str, List[Polygon]]:
    from paddleocr import TextDetection

    model_name = read_export_model_name(infer_dir) or "PP-OCRv5_mobile_det"
    print(f"[DET] model_name={model_name}")
    print(f"[DET] model_dir={infer_dir}")

    model = TextDetection(
        model_name=model_name,
        model_dir=str(infer_dir),
        device=device,
    )
    outputs = model.predict([str(p) for p in paths])
    return {str(path): extract_det_boxes(res) for path, res in zip(paths, outputs)}


def predict_rec(paths: List[Path], infer_dir: Path, device: str) -> List[Tuple[str, Optional[float]]]:
    from paddleocr import TextRecognition

    model = TextRecognition(model_dir=str(infer_dir), device=device)
    outputs = model.predict([str(p) for p in paths])
    return [extract_rec_text(res) for res in outputs]


def draw_polygons(image_path: Path, gt_boxes: List[Polygon], pred_boxes: List[Polygon], out_path: Path, title: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for poly in gt_boxes:
        draw.line(poly + [poly[0]], fill=(0, 190, 70), width=3)
    for poly in pred_boxes:
        draw.line(poly + [poly[0]], fill=(230, 40, 40), width=3)
    draw.rectangle([0, 0, image.width, 26], fill=(255, 255, 255))
    draw.text((6, 5), title, fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def visualize_rec(image_path: Path, gt: str, pred: str, out_path: Path, score: Optional[float]) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    pad = 92
    canvas = Image.new("RGB", (image.width, image.height + pad), (255, 255, 255))
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, image.height + 8), f"GT: {gt}", fill=(0, 120, 60))
    draw.text((8, image.height + 34), f"PR: {pred}", fill=(190, 30, 30))
    draw.text((8, image.height + 60), f"score={score}", fill=(40, 40, 40))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def profile_model(task: str, cfg_path: Path, input_shape: List[int], dict_path: Optional[Path], output_path: Path) -> Dict[str, Any]:
    try:
        import paddle
        import yaml

        from ppocr.modeling.architectures import build_model
        from ppocr.postprocess import build_post_process

        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

        # Local override cho recognition dictionary
        if task == "rec" and dict_path:
            cfg.setdefault("Global", {})["character_dict_path"] = str(dict_path)
            cfg.setdefault("PostProcess", {})["character_dict_path"] = str(dict_path)
            cfg["PostProcess"]["use_space_char"] = True

        post_process = build_post_process(cfg.get("PostProcess", {}), cfg.get("Global", {}))

        # Patch output channels cho recognition head
        if task == "rec" and hasattr(post_process, "character"):
            out_channels = len(post_process.character)
            arch = cfg.get("Architecture", {})
            head = arch.get("Head", {})

            if head.get("name") == "MultiHead":
                # PaddleOCR 3.x MultiHead cần out_channels_list
                head["out_channels_list"] = {
                    "CTCLabelDecode": out_channels,
                    "NRTRLabelDecode": out_channels,
                }

                # Patch thêm cho các sub-head nếu config có head_list
                for sub_head in head.get("head_list", []):
                    for _, sub_cfg in sub_head.items():
                        if isinstance(sub_cfg, dict):
                            sub_cfg["out_channels"] = out_channels

            else:
                head["out_channels"] = out_channels

        model = build_model(cfg["Architecture"])
        model.eval()

        flops = paddle.flops(model, input_size=input_shape, print_detail=False)
        if isinstance(flops, (tuple, list)):
            flops = flops[0]

        result = {
            "task": task,
            "input_shape": input_shape,
            "forward_flops": float(flops),
            "forward_gflops": float(flops) / 1e9,
            "forward_tflops": float(flops) / 1e12,
            "note": "FLOPs from paddle.flops for one forward pass; depends on input_shape.",
        }

    except Exception as exc:
        result = {
            "task": task,
            "input_shape": input_shape,
            "forward_flops": None,
            "forward_gflops": None,
            "forward_tflops": None,
            "error": repr(exc),
        }

    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def evaluate(args: argparse.Namespace) -> None:
    paths = ensure_inference_models(args, resolve_paths(args))
    out_dir = Path(args.output_dir or DEFAULT_EVAL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    det_items = read_det_label_file(paths.data_root / "det" / "test.txt", paths.data_root / "det")
    det_pred_map = predict_det([item["image"] for item in det_items], paths.det_infer_dir, args.device)
    det_rows, total_tp, total_fp, total_fn = [], 0, 0, 0
    for item in det_items:
        pred_boxes = det_pred_map.get(str(item["image"]), [])
        matches, tp, fp, fn = greedy_match_boxes(item["boxes"], pred_boxes, args.det_iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        mean_iou = sum(m[2] for m in matches) / max(len(matches), 1)
        det_rows.append(
            {
                "image": str(item["image"]),
                "gt_count": len(item["boxes"]),
                "pred_count": len(pred_boxes),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "mean_matched_iou": mean_iou,
                "all_boxes_correct": int(fp == 0 and fn == 0),
            }
        )
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    hmean = 2 * precision * recall / max(precision + recall, 1e-12)
    det_summary = {
        "n_images": len(det_rows),
        "iou_threshold": args.det_iou_threshold,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "precision": precision,
        "recall": recall,
        "hmean": hmean,
        "box_match_accuracy_tp_over_tp_fp_fn": total_tp / max(total_tp + total_fp + total_fn, 1),
        "image_all_boxes_accuracy": sum(r["all_boxes_correct"] for r in det_rows) / max(len(det_rows), 1),
    }
    write_csv(out_dir / "det_test_custom_predictions.csv", det_rows)
    (out_dir / "det_test_custom_summary.json").write_text(json.dumps(det_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    worst_det = sorted(det_rows, key=lambda r: (r["fn"], r["fp"], -r["mean_matched_iou"]), reverse=True)[: args.det_visualize_n]
    det_by_image = {str(item["image"]): item for item in det_items}
    for i, row in enumerate(worst_det, 1):
        item = det_by_image[row["image"]]
        draw_polygons(
            item["image"],
            item["boxes"],
            det_pred_map.get(row["image"], []),
            out_dir / "det_bad_visualizations" / f"det_bad_{i:02d}_{Path(row['image']).stem}.jpg",
            f"green=GT red=Pred | tp={row['tp']} fp={row['fp']} fn={row['fn']}",
        )

    rec_rows_raw = read_rec_label_file(paths.data_root / "rec" / "test.txt", paths.data_root / "rec")
    rec_preds = predict_rec([p for p, _ in rec_rows_raw], paths.rec_infer_dir, args.device)
    rec_rows = []
    for (image_path, gt), (pred, score) in zip(rec_rows_raw, rec_preds):
        c = cer(pred, gt)
        w = wer(pred, gt)
        rec_rows.append(
            {
                "image": str(image_path),
                "gt": gt,
                "pred": pred,
                "score": score,
                "exact": int(pred == gt),
                "cer": c,
                "wer": w,
                "char_edit_distance": edit_distance(list(pred), list(gt)),
                "word_edit_distance": edit_distance(pred.split(), gt.split()),
            }
        )
    rec_summary = {
        "n": len(rec_rows),
        "exact_accuracy": sum(r["exact"] for r in rec_rows) / max(len(rec_rows), 1),
        "mean_cer": sum(r["cer"] for r in rec_rows) / max(len(rec_rows), 1),
        "mean_wer": sum(r["wer"] for r in rec_rows) / max(len(rec_rows), 1),
    }
    write_csv(out_dir / "rec_test_predictions.csv", rec_rows)
    worst_rec = sorted(rec_rows, key=lambda r: (r["cer"], r["wer"]), reverse=True)[:300]
    write_csv(out_dir / "rec_test_worst300.csv", worst_rec)
    (out_dir / "rec_test_summary.json").write_text(json.dumps(rec_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for i, row in enumerate(worst_rec[: args.rec_visualize_n], 1):
        visualize_rec(Path(row["image"]), row["gt"], row["pred"], out_dir / "rec_bad_visualizations" / f"rec_bad_{i:02d}_{Path(row['image']).stem}.jpg", row["score"])

    paddleocr_root = Path(args.paddleocr_root or DEFAULT_PADDLEOCR_ROOT)
    if paddleocr_root.exists():
        sys.path.insert(0, str(paddleocr_root))
    det_flops = profile_model("det", paths.det_cfg, args.det_profile_input_shape, None, out_dir / "det_flops_profile.json")
    rec_flops = profile_model("rec", paths.rec_cfg, args.rec_profile_input_shape, paths.dict_path, out_dir / "rec_flops_profile.json")
    final = {
        "paths": {k: str(v) for k, v in paths.__dict__.items()},
        "det": {"custom_iou_metrics": det_summary, "flops_profile": det_flops},
        "rec": {"metrics": rec_summary, "flops_profile": rec_flops},
    }
    (out_dir / "final_evaluate_summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False, indent=2))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sorted_boxes(boxes: List[Polygon]) -> List[Polygon]:
    return sorted(boxes, key=lambda p: (bbox_from_poly(p)[1], bbox_from_poly(p)[0]))


def crop_poly(image_path: Path, poly: Polygon):
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
    pts = np.array(poly, dtype="float32")
    x1, y1, x2, y2 = map(int, bbox_from_poly(poly))
    crop = img[max(y1, 0) : max(y2, 1), max(x1, 0) : max(x2, 1)]
    if crop.size == 0:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


class OCRDemo:
    def __init__(self, paths: ResolvedPaths, device: str):
        from paddleocr import TextDetection, TextRecognition

        self.paths = paths

        det_model_name = read_export_model_name(paths.det_infer_dir, paths.det_cfg) or "PP-OCRv5_mobile_det"
        rec_model_name = read_export_model_name(paths.rec_infer_dir, paths.rec_cfg) or "PP-OCRv5_server_rec"

        print(f"[DET] model_name={det_model_name}")
        print(f"[DET] model_dir={paths.det_infer_dir}")
        print(f"[REC] model_name={rec_model_name}")
        print(f"[REC] model_dir={paths.rec_infer_dir}")

        self.det_model = TextDetection(
            model_name=det_model_name,
            model_dir=str(paths.det_infer_dir),
            device=device,
        )

        self.rec_model = TextRecognition(
            model_name=rec_model_name,
            model_dir=str(paths.rec_infer_dir),
            device=device,
        )

    def run(self, image: Any) -> Tuple[Any, str, List[List[Any]]]:
        import numpy as np
        from PIL import Image, ImageDraw

        if image is None:
            return None, "", []

        pil = Image.fromarray(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            pil.save(tmp_path)

        crop_paths = []

        try:
            det_res = list(self.det_model.predict([str(tmp_path)]))[0]
            boxes = sorted_boxes(extract_det_boxes(det_res))

            crop_boxes = []

            for i, box in enumerate(boxes):
                crop = crop_poly(tmp_path, box)
                if crop is None:
                    continue

                crop_path = tmp_path.with_name(f"{tmp_path.stem}_{i}.jpg")
                Image.fromarray(crop).save(crop_path)

                crop_boxes.append(box)
                crop_paths.append(crop_path)

            rec_results = list(self.rec_model.predict([str(p) for p in crop_paths])) if crop_paths else []
            texts = [extract_rec_text(r) for r in rec_results]

            annotated = pil.copy()
            draw = ImageDraw.Draw(annotated)

            rows = []
            for idx, (box, (text, score)) in enumerate(zip(crop_boxes, texts), 1):
                draw.line(box + [box[0]], fill=(230, 40, 40), width=3)

                x1, y1, _, _ = bbox_from_poly(box)
                draw.text((x1, max(0, y1 - 16)), str(idx), fill=(230, 40, 40))

                rows.append([idx, text, score, json.dumps(box, ensure_ascii=False)])

            full_text = "\n".join(t for t, _ in texts)

            return np.array(annotated), full_text, rows

        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

            for p in crop_paths:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass


def launch_demo(args: argparse.Namespace) -> None:
    paths = ensure_inference_models(args, resolve_paths(args))
    import gradio as gr

    demo_runner = OCRDemo(paths, args.device)
    with gr.Blocks(title="PaddleOCR 3.0 Hoc Ba Demo") as demo:
        gr.Markdown("# PaddleOCR 3.0 Hoc Ba Demo")
        with gr.Row():
            image = gr.Image(type="numpy", label="Input image")
            annotated = gr.Image(type="numpy", label="Detected boxes")
        text = gr.Textbox(label="Recognized text", lines=8)
        table = gr.Dataframe(headers=["#", "text", "score", "box"], label="Line predictions", wrap=True)
        btn = gr.Button("Run OCR", variant="primary")
        btn.click(demo_runner.run, inputs=image, outputs=[annotated, text, table])
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--det-output-dir", type=Path, default=None)
    parser.add_argument("--rec-output-dir", type=Path, default=None)
    parser.add_argument("--det-ckpt", type=Path, default=None, help="Path prefix or .pdparams for detection checkpoint.")
    parser.add_argument("--rec-ckpt", type=Path, default=None, help="Path prefix or .pdparams for recognition checkpoint.")
    parser.add_argument("--det-cfg", type=Path, default=None)
    parser.add_argument("--rec-cfg", type=Path, default=None)
    parser.add_argument("--dict-path", type=Path, default=None)
    parser.add_argument("--det-infer-dir", type=Path, default=None)
    parser.add_argument("--rec-infer-dir", type=Path, default=None)
    parser.add_argument("--paddleocr-root", type=Path, default=None)
    parser.add_argument("--device", default="gpu:0")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and demo PaddleOCR 3.0 checkpoints for CS338 hoc ba OCR.")
    sub = parser.add_subparsers(dest="command", required=True)
    eval_p = sub.add_parser("evaluate")
    add_common_args(eval_p)
    eval_p.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    eval_p.add_argument("--det-iou-threshold", type=float, default=0.5)
    eval_p.add_argument("--det-visualize-n", type=int, default=12)
    eval_p.add_argument("--rec-visualize-n", type=int, default=20)
    eval_p.add_argument("--det-profile-input-shape", type=int, nargs=4, default=[1, 3, 640, 640])
    eval_p.add_argument("--rec-profile-input-shape", type=int, nargs=4, default=[1, 3, 48, 320])

    demo_p = sub.add_parser("demo")
    add_common_args(demo_p)
    demo_p.add_argument("--server-name", default="127.0.0.1")
    demo_p.add_argument("--server-port", type=int, default=7860)
    demo_p.add_argument("--share", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.command == "evaluate":
        evaluate(cli_args)
    elif cli_args.command == "demo":
        launch_demo(cli_args)
