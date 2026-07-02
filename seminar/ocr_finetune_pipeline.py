import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = ROOT / "full_datasets"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"
DEFAULT_PADDLEOCR_ROOT = ROOT / "PaddleOCR"
DEFAULT_VIETOCR_CONFIG = ROOT / "vietocr" / "best_model" / "vietocr_hocba_config_v4.yml"
DEFAULT_PADDLE_REC_PRETRAINED = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
    "PP-OCRv5_server_rec_pretrained.pdparams"
)

PADDLE_DET_CONFIGS = {
    "PP-OCRv5_server_det": Path("configs/det/PP-OCRv5/PP-OCRv5_server_det.yml"),
    "PP-OCRv4_server_det": Path("configs/det/PP-OCRv4/PP-OCRv4_server_det.yml"),
}

PADDLE_REC_CONFIGS = {
    "PP-OCRv5_server_rec": Path("configs/rec/PP-OCRv5/PP-OCRv5_server_rec.yml"),
}

Point = Tuple[float, float]
Polygon = List[Point]


@dataclass
class BoxRecord:
    image_id: str
    image_file: str
    json_file: str
    category: str
    grade: str
    split: str
    box_index: int
    polygon: Polygon
    text: str
    group: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage OCR fine-tuning pipeline for Vietnamese transcript images.")
    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "train-det",
            "export-det",
            "eval-det",
            "train-rec",
            "eval-rec",
            "train-paddle-rec",
            "export-paddle-rec",
            "eval-paddle-rec",
            "eval-full",
            "profile-models",
            "all",
        ],
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--paddleocr-root", type=Path, default=DEFAULT_PADDLEOCR_ROOT)
    parser.add_argument("--vietocr-config", type=Path, default=DEFAULT_VIETOCR_CONFIG)
    parser.add_argument("--model-version", choices=sorted(PADDLE_DET_CONFIGS), default="PP-OCRv5_server_det")
    parser.add_argument("--rec-model-version", choices=sorted(PADDLE_REC_CONFIGS), default="PP-OCRv5_server_rec")
    parser.add_argument(
        "--detector-source",
        choices=["tuned", "official"],
        default="official",
        help=(
            "Detector source for eval-det/eval-full. Use 'tuned' to load outputs/paddle_det/inference "
            "when exported, or 'official' to force PaddleOCR's pretrained model."
        ),
    )
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--vietocr-iters", type=int, default=12000)
    parser.add_argument("--vietocr-batch-size", type=int, default=None)
    parser.add_argument("--vietocr-lr", type=float, default=None)
    parser.add_argument("--paddle-rec-pretrained-model", default=DEFAULT_PADDLE_REC_PRETRAINED)
    parser.add_argument("--paddle-rec-resume-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--full-recognizer",
        choices=["vietocr", "paddle_rec"],
        default="vietocr",
        help="Recognizer used by eval-full. Use paddle_rec for fine-tuned PaddleOCR recognition.",
    )
    parser.add_argument("--worst-case-count", type=int, default=50)
    parser.add_argument(
        "--vietocr-num-workers",
        type=int,
        default=None,
        help=(
            "DataLoader workers for VietOCR. Defaults to 0 on Windows because LMDB Environment "
            "objects cannot be pickled by spawn multiprocessing; otherwise defaults to --num-workers."
        ),
    )
    parser.add_argument(
        "--det-resume-checkpoint",
        type=Path,
        default=None,
        help=(
            "Resume PaddleOCR detection training from a checkpoint prefix or .pdparams file. "
            "Examples: outputs/paddle_det/checkpoints/latest or .../latest.pdparams"
        ),
    )
    parser.add_argument(
        "--vietocr-resume-checkpoint",
        type=Path,
        default=None,
        help=(
            "Resume VietOCR training from a Trainer checkpoint .pth file. "
            "Example: outputs/vietocr_rec/checkpoints/checkpoint.pth"
        ),
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument(
        "--det-profile-input-shape",
        type=int,
        nargs=4,
        default=[1, 3, 640, 640],
        help="Input shape used for detector profile: N C H W.",
    )
    parser.add_argument(
        "--paddle-rec-profile-input-shape",
        type=int,
        nargs=4,
        default=[1, 3, 48, 320],
        help="Input shape used for PaddleOCR recognition profile: N C H W.",
    )
    parser.add_argument(
        "--vietocr-profile-input-shape",
        type=int,
        nargs=4,
        default=[1, 3, 64, 1024],
        help="Input shape used for VietOCR profile: N C H W.",
    )
    parser.add_argument(
        "--vietocr-profile-seq-len",
        type=int,
        default=64,
        help="Target sequence length used for VietOCR teacher-forcing FLOPs profile.",
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=["train", "valid", "test"],
        default=["test"],
        help="Splits to evaluate. Defaults to test; train/valid are for training and validation.",
    )
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true", help="For all: prepare/export/eval only where possible.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def is_gpu_device(device: str) -> bool:
    device = str(device).lower()
    return device.startswith("gpu") or device.startswith("cuda")


def vietocr_num_workers(args: argparse.Namespace) -> int:
    if args.vietocr_num_workers is not None:
        return max(0, args.vietocr_num_workers)
    if os.name == "nt":
        return 0
    return max(0, args.num_workers)


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    paths = {
        "prepared": output_dir / "prepared",
        "paddle": output_dir / "paddle_det",
        "paddle_ckpt": output_dir / "paddle_det" / "checkpoints",
        "paddle_infer": output_dir / "paddle_det" / "inference",
        "rec": output_dir / "vietocr_rec",
        "rec_ckpt": output_dir / "vietocr_rec" / "checkpoints",
        "rec_best": output_dir / "vietocr_rec" / "best_model",
        "paddle_rec": output_dir / "paddle_rec",
        "paddle_rec_ckpt": output_dir / "paddle_rec" / "checkpoints",
        "paddle_rec_infer": output_dir / "paddle_rec" / "inference",
        "paddle_rec_errors": output_dir / "paddle_rec" / "error_cases",
        "full": output_dir / "full_pipeline",
        "errors": output_dir / "full_pipeline" / "error_cases",
        "det_errors": output_dir / "paddle_det" / "error_cases",
        "rec_errors": output_dir / "vietocr_rec" / "error_cases",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def add_paddleocr_to_path(paddleocr_root: Path) -> None:
    root = str(paddleocr_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def product(values: Sequence[int]) -> int:
    out = 1
    for value in values:
        out *= int(value)
    return out


def metric_size_fields(param_count: Optional[int], macs: Optional[float]) -> Dict[str, Any]:
    flops = float(macs) * 2.0 if macs is not None else None
    return {
        "parameter_count": param_count,
        "parameters_million": float(param_count) / 1e6 if param_count is not None else None,
        "forward_macs": float(macs) if macs is not None else None,
        "forward_gmacs": float(macs) / 1e9 if macs is not None else None,
        "forward_flops_1mac_eq_2flops": flops,
        "forward_gflops_1mac_eq_2flops": flops / 1e9 if flops is not None else None,
    }


def patch_paddle_rec_out_channels(cfg: Dict[str, Any], out_channels: int) -> None:
    head = cfg.get("Architecture", {}).get("Head", {})
    if head.get("name") == "MultiHead":
        head["out_channels_list"] = {
            "CTCLabelDecode": out_channels,
            "NRTRLabelDecode": out_channels,
        }
        for sub_head in head.get("head_list", []):
            for _, sub_cfg in sub_head.items():
                if isinstance(sub_cfg, dict):
                    sub_cfg["out_channels"] = out_channels
    else:
        head["out_channels"] = out_channels


def profile_paddleocr_architecture(
    args: argparse.Namespace,
    task: str,
    model_name: str,
    cfg_path: Path,
    input_shape: Sequence[int],
    dict_path: Optional[Path] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "backend": "paddleocr",
        "task": task,
        "model_name": model_name,
        "config_path": str(cfg_path),
        "input_shape_nchw": [int(x) for x in input_shape],
        "mac_to_flops_convention": "1 MAC = 2 FLOPs",
    }
    try:
        add_paddleocr_to_path(args.paddleocr_root)
        import paddle

        from ppocr.modeling.architectures import build_model
        from ppocr.postprocess import build_post_process

        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if task == "rec" and dict_path is not None:
            cfg.setdefault("Global", {})["character_dict_path"] = str(dict_path)
            cfg["Global"]["use_space_char"] = True
            cfg.setdefault("PostProcess", {})["character_dict_path"] = str(dict_path)
            cfg["PostProcess"]["use_space_char"] = True
        elif task == "rec":
            for section in ("Global", "PostProcess"):
                char_path = cfg.get(section, {}).get("character_dict_path")
                if char_path and not Path(char_path).is_absolute():
                    cfg[section]["character_dict_path"] = str(args.paddleocr_root / char_path)

        post_process = build_post_process(cfg.get("PostProcess", {}), cfg.get("Global", {}))
        if task == "rec" and hasattr(post_process, "character"):
            patch_paddle_rec_out_channels(cfg, len(post_process.character))

        model = build_model(cfg["Architecture"])
        model.eval()
        param_count = int(sum(product(param.shape) for param in model.parameters()))
        macs = paddle.flops(model, input_size=list(input_shape), print_detail=False)
        if isinstance(macs, (tuple, list)):
            macs = macs[0]
        result.update(metric_size_fields(param_count, float(macs)))
        result["profile_note"] = "paddle.flops raw result is reported as MACs, then converted with 1 MAC = 2 FLOPs."
    except Exception as exc:
        result.update(metric_size_fields(None, None))
        result["profile_error"] = repr(exc)
    return result


def estimate_torch_module_macs(module: Any, inputs: Tuple[Any, ...], output: Any) -> int:
    try:
        import torch
        from torch import nn

        def tensor_numel(value: Any) -> int:
            if isinstance(value, torch.Tensor):
                return int(value.numel())
            if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
                return int(value[0].numel())
            return 0

        if isinstance(module, nn.Conv2d):
            out = output[0] if isinstance(output, (tuple, list)) else output
            out_elements = tensor_numel(out)
            kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels // module.groups)
            return int(out_elements * kernel_ops)
        if isinstance(module, nn.Linear):
            return int(tensor_numel(output) * module.in_features)
        if isinstance(module, nn.MultiheadAttention):
            query, key, value = inputs[:3]
            if not all(isinstance(x, torch.Tensor) for x in (query, key, value)):
                return 0
            if getattr(module, "batch_first", False):
                batch, q_len, embed_dim = query.shape[:3]
                k_len = key.shape[1]
                v_len = value.shape[1]
            else:
                q_len, batch, embed_dim = query.shape[:3]
                k_len = key.shape[0]
                v_len = value.shape[0]
            heads = int(module.num_heads)
            head_dim = int(embed_dim // max(1, heads))
            projections = batch * embed_dim * embed_dim * (q_len + k_len + v_len)
            attention = batch * heads * q_len * k_len * head_dim * 2
            out_projection = batch * q_len * embed_dim * embed_dim
            return int(projections + attention + out_projection)
    except Exception:
        return 0
    return 0


def profile_vietocr_model(args: argparse.Namespace) -> Dict[str, Any]:
    input_shape = [int(x) for x in args.vietocr_profile_input_shape]
    handles = []
    result: Dict[str, Any] = {
        "backend": "vietocr",
        "task": "rec",
        "model_name": "VietOCR",
        "input_shape_nchw": input_shape,
        "target_seq_len": int(args.vietocr_profile_seq_len),
        "mac_to_flops_convention": "1 MAC = 2 FLOPs",
    }
    try:
        import torch
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor

        try:
            predictor = load_vietocr_predictor(args)
        except Exception:
            cfg = Cfg.load_config_from_file(str(args.vietocr_config))
            cfg["device"] = "cuda" if is_gpu_device(args.device) else "cpu"
            cfg.setdefault("predictor", {})["beamsearch"] = False
            cfg["cnn"]["pretrained"] = False
            predictor = Predictor(cfg)
        model = predictor.model.eval()
        param_count = int(sum(param.numel() for param in model.parameters()))
        macs_accum = {"value": 0}

        def hook(module: Any, inputs: Tuple[Any, ...], output: Any) -> None:
            macs_accum["value"] += estimate_torch_module_macs(module, inputs, output)

        for module in model.modules():
            if module is model:
                continue
            name = module.__class__.__name__
            if name in {"Conv2d", "Linear", "NonDynamicallyQuantizableLinear", "MultiheadAttention"}:
                handles.append(module.register_forward_hook(hook))

        batch = input_shape[0]
        seq_len = max(2, int(args.vietocr_profile_seq_len))
        image = torch.zeros(input_shape, dtype=torch.float32, device=next(model.parameters()).device)
        mask = torch.zeros((batch, seq_len), dtype=torch.bool, device=image.device)
        tried = []
        with torch.no_grad():
            for tgt_shape in ((seq_len, batch), (batch, seq_len)):
                try:
                    tgt = torch.zeros(tgt_shape, dtype=torch.long, device=image.device)
                    model(image, tgt, mask)
                    result["target_shape"] = list(tgt_shape)
                    break
                except Exception as exc:
                    tried.append(f"{tgt_shape}: {repr(exc)}")
            else:
                raise RuntimeError("; ".join(tried))
        for handle in handles:
            handle.remove()
        result.update(metric_size_fields(param_count, float(macs_accum["value"])))
        result["profile_note"] = (
            "VietOCR FLOPs are estimated from Conv2d/Linear/MultiheadAttention hooks for one "
            "teacher-forcing forward, not the full autoregressive beam/search loop."
        )
    except Exception as exc:
        try:
            for handle in handles:
                handle.remove()
        except Exception:
            pass
        result.update(metric_size_fields(result.get("parameter_count"), None))
        result["profile_error"] = repr(exc)
    return result


def profile_detector_model(args: argparse.Namespace) -> Dict[str, Any]:
    cfg_path = args.paddleocr_root / PADDLE_DET_CONFIGS["PP-OCRv5_server_det"]
    return profile_paddleocr_architecture(
        args,
        task="det",
        model_name="PP-OCRv5_server_det official pretrained",
        cfg_path=cfg_path,
        input_shape=args.det_profile_input_shape,
    )


def paddle_rec_dict_for_profile(args: argparse.Namespace) -> Optional[Path]:
    dict_path = args.output_dir / "paddle_rec" / "ppocr_hocba_dict.txt"
    if dict_path.exists():
        return dict_path
    prepared = args.output_dir / "prepared" / "vietocr_rec" / "annotations"
    if prepared.exists():
        build_paddle_rec_dict_from_annotations(
            [prepared / "train_balanced.txt", prepared / "valid.txt", prepared / "test.txt"],
            dict_path,
        )
        return dict_path
    return None


def profile_paddle_rec_model(args: argparse.Namespace) -> Dict[str, Any]:
    cfg_path = args.output_dir / "paddle_rec" / "rec_train_config.yml"
    if not cfg_path.exists():
        cfg_path = args.paddleocr_root / PADDLE_REC_CONFIGS[args.rec_model_version]
    return profile_paddleocr_architecture(
        args,
        task="rec",
        model_name=args.rec_model_version,
        cfg_path=cfg_path,
        input_shape=args.paddle_rec_profile_input_shape,
        dict_path=paddle_rec_dict_for_profile(args),
    )


def sum_profiles(profiles: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    param_values = [p.get("parameter_count") for p in profiles]
    mac_values = [p.get("forward_macs") for p in profiles]
    params = int(sum(int(v) for v in param_values if v is not None)) if any(v is not None for v in param_values) else None
    macs = float(sum(float(v) for v in mac_values if v is not None)) if any(v is not None for v in mac_values) else None
    out = metric_size_fields(params, macs)
    out["profile_note"] = "Pipeline total is detector forward plus one recognizer forward per detected crop."
    return out


def full_pipeline_model_profile(args: argparse.Namespace) -> Dict[str, Any]:
    if args.full_recognizer == "vietocr":
        recognizer_profile = profile_vietocr_model(args)
        detector_profile = profile_detector_model(args)
    else:
        detector_profile = profile_detector_model(args)
        recognizer_profile = profile_paddle_rec_model(args)
    return {
        "detector": detector_profile,
        "recognizer": recognizer_profile,
        "pipeline_one_crop": sum_profiles([detector_profile, recognizer_profile]),
        "note": (
            "Full image cost depends on number of detected boxes. Approximate total MACs = "
            "detector MACs + N_detected_boxes * recognizer MACs. For VietOCR no-detection fallback, "
            "recognizer input uses the full image resized by VietOCR preprocessing."
        ),
    }


def write_model_profile(path: Path, profile: Dict[str, Any]) -> None:
    write_json(path, profile)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def maybe_fix_mojibake(text: str) -> str:
    try:
        fixed = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        return text
    bad = text.count("Ã") + text.count("Â") + text.count("�")
    fixed_bad = fixed.count("Ã") + fixed.count("Â") + fixed.count("�")
    return fixed if fixed_bad < bad else text


def clean_text(text: Any) -> str:
    return " ".join(maybe_fix_mojibake(str(text)).replace("\t", " ").split())


def coord_to_poly(coord: Any) -> Optional[Polygon]:
    if not isinstance(coord, list):
        return None
    if len(coord) == 4 and all(isinstance(x, (int, float)) for x in coord):
        x1, y1, x2, y2 = map(float, coord)
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    arr = np.array(coord, dtype="float32")
    if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] == 2:
        return [(float(x), float(y)) for x, y in arr[:4]]
    return None


def bbox_from_poly(poly: Polygon) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def polygon_area(poly: Polygon) -> float:
    return float(abs(cv2.contourArea(np.array(poly, dtype="float32"))))


def order_points(poly: Polygon) -> np.ndarray:
    pts = np.array(poly, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def crop_polygon_bgr(image: np.ndarray, poly: Polygon) -> Optional[np.ndarray]:
    rect = order_points(poly)
    tl, tr, br, bl = rect
    width = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
    height = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
    if width < 2 or height < 2:
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def infer_group(meta: Dict[str, Any], text: str) -> str:
    name = f"{meta.get('category', '')}_{meta.get('image_file', '')}".lower()
    length = len(text)
    if "nhanxet_giaovien" in name or length >= 28:
        return "long-handwriting"
    if any(key in name for key in ["hoten", "ngaysinh", "noisinh", "dantoc", "gioitinh", "huyen", "tinh"]):
        return "identity_text"
    if 10 <= length < 28:
        return "medium_text"
    return "other"


def oversample_factor(group: str) -> int:
    return {
        "long-handwriting": 4,
        "identity_text": 3,
        "medium_text": 2,
    }.get(group, 1)


def load_box_records(dataset_root: Path) -> Tuple[List[BoxRecord], List[Dict[str, Any]]]:
    metadata_path = dataset_root / "dataset_metadata.json"
    label_dir = dataset_root / "label"
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)
    metadata = read_json(metadata_path)
    records: List[BoxRecord] = []
    warnings: List[Dict[str, Any]] = []

    for meta in metadata:
        ann_path = label_dir / meta["json_file"]
        image_path = dataset_root / "images" / meta["image_file"]
        if not ann_path.exists() or not image_path.exists():
            warnings.append({"id": meta.get("id"), "reason": "missing annotation or image"})
            continue
        ann = read_json(ann_path)
        boxes = ann.get("boxes") or []
        meta_labels = [clean_text(x) for x in (meta.get("labels") or [])]
        ann_labels = [clean_text(box.get("label", "")) for box in boxes]
        use_ann_labels = all(label for label in ann_labels)

        if use_ann_labels:
            labels = ann_labels
        elif len(meta_labels) == len(boxes):
            labels = meta_labels
        else:
            warnings.append(
                {
                    "id": meta.get("id"),
                    "json_file": meta.get("json_file"),
                    "reason": "bbox_label_count_mismatch",
                    "bbox_count": len(boxes),
                    "metadata_label_count": len(meta_labels),
                }
            )
            continue

        if len(labels) != len(boxes):
            warnings.append(
                {
                    "id": meta.get("id"),
                    "json_file": meta.get("json_file"),
                    "reason": "bbox_label_count_mismatch",
                    "bbox_count": len(boxes),
                    "label_count": len(labels),
                }
            )
            continue

        for idx, (box, text) in enumerate(zip(boxes, labels)):
            poly = coord_to_poly(box.get("coordinate") or box.get("points") or box.get("polygon"))
            if not poly or polygon_area(poly) <= 4 or not text:
                warnings.append({"id": meta.get("id"), "box_index": idx, "reason": "invalid_box_or_text"})
                continue
            records.append(
                BoxRecord(
                    image_id=str(meta["id"]),
                    image_file=str(meta["image_file"]),
                    json_file=str(meta["json_file"]),
                    category=str(meta.get("category", "")),
                    grade=str(meta.get("grade", "")),
                    split=str(meta.get("split", "train")),
                    box_index=idx,
                    polygon=poly,
                    text=text,
                    group=infer_group(meta, text),
                )
            )

    return records, warnings


def paddle_label_item(record: BoxRecord) -> Dict[str, Any]:
    return {
        "transcription": record.text,
        "points": [[float(x), float(y)] for x, y in record.polygon],
    }


def prepare_paddle_det(dataset_root: Path, prepared_root: Path, records: List[BoxRecord]) -> Dict[str, Path]:
    det_root = prepared_root / "paddle_det"
    image_root = det_root / "images"
    if det_root.exists():
        shutil.rmtree(det_root)
    image_root.mkdir(parents=True, exist_ok=True)

    by_image: Dict[Tuple[str, str], List[BoxRecord]] = {}
    for record in records:
        by_image.setdefault((record.split, record.image_file), []).append(record)

    label_paths = {}
    for split in ["train", "valid", "test"]:
        label_path = det_root / f"{split}.txt"
        label_paths[split] = label_path
        with label_path.open("w", encoding="utf-8", newline="\n") as f:
            for (item_split, image_file), image_records in sorted(by_image.items()):
                if item_split != split:
                    continue
                src = dataset_root / "images" / image_file
                dst = image_root / image_file
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(src, dst)
                rel = dst.relative_to(det_root).as_posix()
                label = [paddle_label_item(r) for r in image_records]
                f.write(f"{rel}\t{json.dumps(label, ensure_ascii=False)}\n")
    return label_paths


def prepare_vietocr_rec(dataset_root: Path, prepared_root: Path, records: List[BoxRecord]) -> Dict[str, Path]:
    rec_root = prepared_root / "vietocr_rec"
    image_root = rec_root / "images"
    ann_root = rec_root / "annotations"
    if rec_root.exists():
        shutil.rmtree(rec_root)
    image_root.mkdir(parents=True, exist_ok=True)
    ann_root.mkdir(parents=True, exist_ok=True)

    rows_by_split: Dict[str, List[Tuple[str, str, str]]] = {"train": [], "valid": [], "test": []}
    source_cache: Dict[str, np.ndarray] = {}
    skipped = []

    for record in records:
        src = dataset_root / "images" / record.image_file
        if record.image_file not in source_cache:
            image = cv2.imread(str(src), cv2.IMREAD_COLOR)
            if image is None:
                skipped.append({"image_file": record.image_file, "reason": "read_failed"})
                continue
            source_cache[record.image_file] = image
        crop = crop_polygon_bgr(source_cache[record.image_file], record.polygon)
        if crop is None:
            skipped.append({"image_file": record.image_file, "box_index": record.box_index, "reason": "crop_failed"})
            continue
        crop_rel = Path(record.split) / record.category / f"{record.image_id}_{record.box_index:03d}.jpg"
        crop_path = image_root / crop_rel
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(crop_path), crop)
        rows_by_split.setdefault(record.split, []).append(((Path("images") / crop_rel).as_posix(), record.text, record.group))

    ann_paths = {}
    for split in ["train", "valid", "test"]:
        ann_path = ann_root / f"{split}.txt"
        ann_paths[split] = ann_path
        with ann_path.open("w", encoding="utf-8", newline="\n") as f:
            for rel, text, _ in rows_by_split.get(split, []):
                f.write(f"{rel}\t{text}\n")

    balanced_path = ann_root / "train_balanced.txt"
    ann_paths["train_balanced"] = balanced_path
    with balanced_path.open("w", encoding="utf-8", newline="\n") as f:
        for rel, text, group in rows_by_split.get("train", []):
            for _ in range(oversample_factor(group)):
                f.write(f"{rel}\t{text}\n")

    write_json(
        rec_root / "prepare_warnings.json",
        {"skipped_crops": skipped, "groups": Counter(g for rows in rows_by_split.values() for _, _, g in rows)},
    )
    return ann_paths


def prepare(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    paths = ensure_dirs(args.output_dir)
    records, warnings = load_box_records(args.dataset_root)
    if not records:
        raise RuntimeError("No valid box records found.")

    det_labels = prepare_paddle_det(args.dataset_root, paths["prepared"], records)
    rec_labels = prepare_vietocr_rec(args.dataset_root, paths["prepared"], records)
    summary = {
        "num_box_records": len(records),
        "splits": Counter(r.split for r in records),
        "categories": Counter(r.category for r in records),
        "groups": Counter(r.group for r in records),
        "warnings_count": len(warnings),
        "paddle_det_labels": {k: str(v) for k, v in det_labels.items()},
        "vietocr_rec_labels": {k: str(v) for k, v in rec_labels.items()},
    }
    write_json(paths["prepared"] / "dataset_summary.json", summary)
    write_json(paths["prepared"] / "prepare_warnings.json", warnings)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def require_prepared(output_dir: Path) -> Path:
    prepared = output_dir / "prepared"
    if not (prepared / "paddle_det" / "train.txt").exists():
        raise FileNotFoundError("Prepared data not found. Run: python ocr_finetune_pipeline.py prepare")
    return prepared


def build_det_config(args: argparse.Namespace) -> Path:
    paths = ensure_dirs(args.output_dir)
    prepared = require_prepared(args.output_dir)
    src_cfg = args.paddleocr_root / PADDLE_DET_CONFIGS[args.model_version]
    if not src_cfg.exists():
        raise FileNotFoundError(src_cfg)
    cfg = yaml.safe_load(src_cfg.read_text(encoding="utf-8"))
    det_root = prepared / "paddle_det"
    cfg["Global"]["model_name"] = args.model_version
    cfg["Global"]["use_gpu"] = is_gpu_device(args.device)
    cfg["Global"]["epoch_num"] = args.epochs
    cfg["Global"]["save_model_dir"] = str(paths["paddle_ckpt"])
    cfg["Global"]["save_inference_dir"] = str(paths["paddle_infer"])
    cfg["Global"]["distributed"] = False
    det_resume = resolve_det_resume_checkpoint(args.det_resume_checkpoint)
    if det_resume is not None:
        cfg["Global"]["checkpoints"] = det_resume.as_posix()
        cfg["Global"]["pretrained_model"] = None
    cfg["Optimizer"]["lr"]["learning_rate"] = args.learning_rate
    cfg["Train"]["dataset"]["data_dir"] = str(det_root)
    cfg["Train"]["dataset"]["label_file_list"] = [str(det_root / "train.txt")]
    cfg["Train"]["loader"]["batch_size_per_card"] = args.batch_size
    cfg["Train"]["loader"]["num_workers"] = args.num_workers
    cfg["Eval"]["dataset"]["data_dir"] = str(det_root)
    cfg["Eval"]["dataset"]["label_file_list"] = [str(det_root / "valid.txt")]
    cfg["Eval"]["loader"]["num_workers"] = max(0, min(args.num_workers, 2))
    out_cfg = paths["paddle"] / "det_train_config.yml"
    out_cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_cfg


def run_command(cmd: Sequence[Any], cwd: Optional[Path], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(map(str, cmd)))
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(list(map(str, cmd)), cwd=str(cwd) if cwd else None, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}. See {log_path}")


def train_det(args: argparse.Namespace) -> None:
    cfg_path = build_det_config(args)
    paths = ensure_dirs(args.output_dir)
    cmd = [sys.executable, "tools/train.py", "-c", cfg_path]
    run_command(cmd, cwd=args.paddleocr_root, log_path=paths["paddle"] / "train.log")


def checkpoint_prefix(path: Path) -> Path:
    return path.with_suffix("") if path.suffix == ".pdparams" else path


def resolve_det_resume_checkpoint(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    path = path.resolve()
    prefix = checkpoint_prefix(path)
    if not prefix.with_suffix(".pdparams").exists():
        raise FileNotFoundError(
            f"Detection resume checkpoint not found: {prefix.with_suffix('.pdparams')}. "
            "Pass a checkpoint prefix or a .pdparams file."
        )
    return prefix


def resolve_vietocr_resume_checkpoint(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"VietOCR resume checkpoint not found: {path}")
    if path.suffix.lower() != ".pth":
        raise ValueError(f"VietOCR resume checkpoint should be a .pth file: {path}")
    return path


def find_det_checkpoint(output_dir: Path) -> Path:
    ckpt_dir = output_dir / "paddle_det" / "checkpoints"
    for name in ["best_accuracy", "latest"]:
        candidates = [ckpt_dir / name, ckpt_dir / f"{name}.pdparams", *ckpt_dir.rglob(f"{name}.pdparams")]
        for item in candidates:
            prefix = checkpoint_prefix(item)
            if prefix.with_suffix(".pdparams").exists():
                return prefix
    candidates = sorted(ckpt_dir.rglob("*.pdparams"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No .pdparams checkpoint found under {ckpt_dir}")
    return checkpoint_prefix(candidates[0])


def is_exported_model_dir(path: Path) -> bool:
    return (
        path.exists()
        and (path / "inference.pdiparams").exists()
        and ((path / "inference.json").exists() or (path / "inference.pdmodel").exists())
    )


def export_det(args: argparse.Namespace) -> None:
    cfg_path = build_det_config(args)
    paths = ensure_dirs(args.output_dir)
    ckpt = find_det_checkpoint(args.output_dir)
    cmd = [
        sys.executable,
        "tools/export_model.py",
        "-c",
        cfg_path,
        "-o",
        f"Global.pretrained_model={ckpt.as_posix()}",
        f"Global.save_inference_dir={paths['paddle_infer'].as_posix()}",
        f"Global.device={args.device}",
    ]
    run_command(cmd, cwd=args.paddleocr_root, log_path=paths["paddle"] / "export.log")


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
    for key in ("dt_polys", "dt_boxes", "boxes", "points", "polygons"):
        value = js.get(key)
        if value is None:
            continue
        boxes = []
        for box in value:
            poly = coord_to_poly(box)
            if poly:
                boxes.append(poly)
        return boxes
    return []


def bbox_iou(a: Polygon, b: Polygon) -> float:
    ax1, ay1, ax2, ay2 = bbox_from_poly(a)
    bx1, by1, bx2, by2 = bbox_from_poly(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def greedy_match(gt: List[Polygon], pred: List[Polygon], iou_thr: float) -> Tuple[List[Tuple[int, int, float]], int, int, int]:
    candidates = []
    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            iou = bbox_iou(g, p)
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
    return matches, tp, len(pred) - tp, len(gt) - tp


def records_by_split(dataset_root: Path, split: str) -> Dict[str, List[BoxRecord]]:
    records, _ = load_box_records(dataset_root)
    out: Dict[str, List[BoxRecord]] = {}
    for record in records:
        if record.split == split:
            out.setdefault(record.image_file, []).append(record)
    return out


def dataset_metadata_split_summary(dataset_root: Path) -> Dict[str, Any]:
    metadata = read_json(dataset_root / "dataset_metadata.json")
    split_counts = Counter(str(item.get("split", "")) for item in metadata)
    category_grade_counts: Dict[str, Dict[str, int]] = {}
    for item in metadata:
        split = str(item.get("split", ""))
        key = f"{item.get('category', '')}/{item.get('grade', '')}"
        category_grade_counts.setdefault(key, {})
        category_grade_counts[key][split] = category_grade_counts[key].get(split, 0) + 1
    return {
        "metadata_total": len(metadata),
        "metadata_split_counts": dict(split_counts),
        "metadata_category_grade_split_counts": category_grade_counts,
    }


def make_text_detector(args: argparse.Namespace):
    from paddleocr import TextDetection

    infer_dir = args.output_dir / "paddle_det" / "inference"
    if args.detector_source == "official":
        model_dir = None
    elif is_exported_model_dir(infer_dir):
        model_dir = str(infer_dir)
    else:
        raise FileNotFoundError(
            f"Tuned detector selected, but exported model was not found in {infer_dir}. "
            "Run export-det first or pass --detector-source official."
        )
    return TextDetection(
        model_name=args.model_version,
        model_dir=model_dir,
        device=args.device,
        enable_mkldnn=False,
    )


def eval_det(args: argparse.Namespace) -> None:
    paths = ensure_dirs(args.output_dir)
    detector = make_text_detector(args)
    gt_by_image = records_by_split(args.dataset_root, "test")
    rows = []
    total_tp = total_fp = total_fn = 0
    total_time = 0.0
    image_count = 0
    for image_file, image_records in list(gt_by_image.items())[: args.eval_limit]:
        image_path = args.dataset_root / "images" / image_file
        start = time.perf_counter()
        outputs = list(detector.predict([str(image_path)]))
        total_time += time.perf_counter() - start
        image_count += 1
        pred_boxes = extract_det_boxes(outputs[0]) if outputs else []
        gt_boxes = [r.polygon for r in image_records]
        matches, tp, fp, fn = greedy_match(gt_boxes, pred_boxes, args.iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        rows.append(
            {
                "image_file": image_file,
                "gt_count": len(gt_boxes),
                "pred_count": len(pred_boxes),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "mean_iou": sum(m[2] for m in matches) / max(1, len(matches)),
                "gt_boxes": gt_boxes,
                "pred_boxes": pred_boxes,
            }
        )
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    hmean = 2 * precision * recall / max(1e-12, precision + recall)
    metrics = {
        "iou_threshold": args.iou_threshold,
        "images": image_count,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "hmean_f1": hmean,
        "fps": image_count / total_time if total_time > 0 else None,
    }
    metrics["model_profile"] = profile_detector_model(args)
    write_model_profile(paths["paddle"] / "model_profile.json", metrics["model_profile"])
    write_json(paths["paddle"] / "eval_metrics.json", metrics)
    write_json(paths["paddle"] / "predictions_test.json", rows)
    worst = sorted(rows, key=lambda r: (r["fp"] + r["fn"], -r["mean_iou"]), reverse=True)[: args.worst_case_count]
    write_json(paths["det_errors"] / "worst_cases.json", worst)
    for idx, row in enumerate(worst, 1):
        if row["fp"] or row["fn"]:
            draw_error_case(
                args.dataset_root / "images" / row["image_file"],
                row["gt_boxes"],
                row["pred_boxes"],
                paths["det_errors"] / f"worst_{idx:03d}_{Path(row['image_file']).stem}.jpg",
            )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def patch_rec_nrtr_max_length(cfg: Dict[str, Any], max_text_length: int) -> None:
    cfg["Global"]["max_text_length"] = max_text_length
    head_list = cfg.get("Architecture", {}).get("Head", {}).get("head_list", [])
    for head in head_list:
        if "NRTRHead" in head and isinstance(head["NRTRHead"], dict):
            head["NRTRHead"]["max_text_length"] = max_text_length


def build_paddle_rec_config(args: argparse.Namespace) -> Path:
    paths = ensure_dirs(args.output_dir)
    prepared = require_prepared(args.output_dir)
    rec_root = prepared / "vietocr_rec"
    ann_root = rec_root / "annotations"
    train_ann = ann_root / "train_balanced.txt"
    valid_ann = ann_root / "valid.txt"
    test_ann = ann_root / "test.txt"
    src_cfg = args.paddleocr_root / PADDLE_REC_CONFIGS[args.rec_model_version]
    if not src_cfg.exists():
        raise FileNotFoundError(src_cfg)

    cfg = yaml.safe_load(src_cfg.read_text(encoding="utf-8"))
    dict_path, max_text_length = build_paddle_rec_dict_from_annotations(
        [train_ann, valid_ann, test_ann],
        paths["paddle_rec"] / "ppocr_hocba_dict.txt",
    )
    max_text_length = max(max_text_length + 2, int(cfg["Global"].get("max_text_length", 25)))

    cfg["Global"]["model_name"] = args.rec_model_version
    cfg["Global"]["use_gpu"] = is_gpu_device(args.device)
    cfg["Global"]["epoch_num"] = args.epochs
    cfg["Global"]["save_model_dir"] = str(paths["paddle_rec_ckpt"])
    cfg["Global"]["save_inference_dir"] = str(paths["paddle_rec_infer"])
    cfg["Global"]["character_dict_path"] = str(dict_path)
    cfg["Global"]["use_space_char"] = True
    cfg["Global"]["distributed"] = False
    cfg["Global"]["pretrained_model"] = args.paddle_rec_pretrained_model or None
    rec_resume = resolve_det_resume_checkpoint(args.paddle_rec_resume_checkpoint)
    if rec_resume is not None:
        cfg["Global"]["checkpoints"] = rec_resume.as_posix()
        cfg["Global"]["pretrained_model"] = None
    patch_rec_nrtr_max_length(cfg, max_text_length)

    cfg["Optimizer"]["lr"]["learning_rate"] = args.learning_rate
    cfg["Train"]["dataset"]["data_dir"] = str(rec_root)
    cfg["Train"]["dataset"]["label_file_list"] = [str(train_ann)]
    cfg["Train"]["loader"]["num_workers"] = args.num_workers
    cfg["Train"]["loader"]["batch_size_per_card"] = args.batch_size
    if "sampler" in cfg.get("Train", {}):
        cfg["Train"]["sampler"]["first_bs"] = args.batch_size
    cfg["Eval"]["dataset"]["data_dir"] = str(rec_root)
    cfg["Eval"]["dataset"]["label_file_list"] = [str(valid_ann)]
    cfg["Eval"]["loader"]["num_workers"] = max(0, min(args.num_workers, 2))
    cfg["Eval"]["loader"]["batch_size_per_card"] = args.batch_size

    out_cfg = paths["paddle_rec"] / "rec_train_config.yml"
    out_cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_cfg


def train_paddle_rec(args: argparse.Namespace) -> None:
    cfg_path = build_paddle_rec_config(args)
    paths = ensure_dirs(args.output_dir)
    run_command([sys.executable, "tools/train.py", "-c", cfg_path], cwd=args.paddleocr_root, log_path=paths["paddle_rec"] / "train.log")


def find_paddle_rec_checkpoint(output_dir: Path) -> Path:
    ckpt_dir = output_dir / "paddle_rec" / "checkpoints"
    for name in ["best_accuracy", "latest"]:
        candidates = [ckpt_dir / name, ckpt_dir / f"{name}.pdparams", *ckpt_dir.rglob(f"{name}.pdparams")]
        for item in candidates:
            prefix = checkpoint_prefix(item)
            if prefix.with_suffix(".pdparams").exists():
                return prefix
    candidates = sorted(ckpt_dir.rglob("*.pdparams"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No PaddleOCR recognition .pdparams checkpoint found under {ckpt_dir}")
    return checkpoint_prefix(candidates[0])


def export_paddle_rec(args: argparse.Namespace) -> None:
    cfg_path = build_paddle_rec_config(args)
    paths = ensure_dirs(args.output_dir)
    ckpt = find_paddle_rec_checkpoint(args.output_dir)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    dict_path = cfg["Global"]["character_dict_path"]
    cmd = [
        sys.executable,
        "tools/export_model.py",
        "-c",
        cfg_path,
        "-o",
        f"Global.pretrained_model={ckpt.as_posix()}",
        f"Global.save_inference_dir={paths['paddle_rec_infer'].as_posix()}",
        f"Global.character_dict_path={Path(dict_path).as_posix()}",
        "Global.use_space_char=True",
        f"Global.device={args.device}",
    ]
    run_command(cmd, cwd=args.paddleocr_root, log_path=paths["paddle_rec"] / "export.log")


def extract_rec_text(res: Any) -> Tuple[str, Optional[float]]:
    js = result_json(res)
    if "res" in js and isinstance(js["res"], dict):
        js = js["res"]
    for key in ("rec_text", "text", "pred", "label"):
        if key in js:
            return normalize_metric_text(str(js.get(key, ""))), js.get("rec_score", js.get("score"))
    if isinstance(res, (list, tuple)) and res:
        if isinstance(res[0], str):
            return normalize_metric_text(res[0]), res[1] if len(res) > 1 else None
    return "", None


def load_paddle_recognizer(args: argparse.Namespace):
    from paddleocr import TextRecognition

    infer_dir = args.output_dir / "paddle_rec" / "inference"
    if not is_exported_model_dir(infer_dir):
        raise FileNotFoundError(f"PaddleOCR recognition inference model not found in {infer_dir}. Run export-paddle-rec first.")
    return TextRecognition(model_name=args.rec_model_version, model_dir=str(infer_dir), device=args.device)


def eval_paddle_rec(args: argparse.Namespace) -> None:
    paths = ensure_dirs(args.output_dir)
    prepared = require_prepared(args.output_dir)
    rec_root = prepared / "vietocr_rec"
    ann_path = rec_root / "annotations" / "test.txt"
    recognizer = load_paddle_recognizer(args)
    rows = []
    for rel, gt, image_path in read_rec_annotation_rows(rec_root, ann_path, args.eval_limit):
        outputs = list(recognizer.predict([str(image_path)]))
        pred, score = extract_rec_text(outputs[0] if outputs else {})
        row = {
            "image": rel,
            "image_path": str(image_path),
            "gt": gt,
            "pred": pred,
            "score": score,
        }
        row.update(text_error_stats(row["gt"], row["pred"]))
        rows.append(row)
    metrics = compute_text_metrics(rows)
    metrics["model_profile"] = profile_paddle_rec_model(args)
    write_model_profile(paths["paddle_rec"] / "model_profile.json", metrics["model_profile"])
    write_json(paths["paddle_rec"] / "eval_gt_bbox_metrics.json", metrics)
    write_json(paths["paddle_rec"] / "predictions_gt_bbox.json", rows)
    write_csv(paths["paddle_rec"] / "predictions_gt_bbox.csv", rows)
    save_worst_text_cases(rows, "image_path", paths["paddle_rec_errors"], args.worst_case_count)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def load_vietocr_base_config(config_path: Path) -> Dict[str, Any]:
    if config_path.exists():
        return yaml.safe_load(config_path.read_text(encoding="utf-8"))
    from vietocr.tool.config import Cfg

    return Cfg.load_config_from_name("vgg_transformer")


def build_vocab_from_annotations(paths: Iterable[Path]) -> str:
    chars = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" in line:
                    chars.update(line.rstrip("\n").split("\t", 1)[1])
    return "".join(sorted(chars))


def build_paddle_rec_dict_from_annotations(paths: Iterable[Path], dict_path: Path) -> Tuple[Path, int]:
    chars = set()
    max_len = 1
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if "\t" not in line:
                    continue
                text = line.rstrip("\n").split("\t", 1)[1]
                max_len = max(max_len, len(text))
                chars.update(ch for ch in text if ch not in {" ", "\t", "\n", "\r"})
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text("\n".join(sorted(chars)) + "\n", encoding="utf-8")
    return dict_path, max_len


def build_vietocr_config(args: argparse.Namespace) -> Path:
    paths = ensure_dirs(args.output_dir)
    prepared = require_prepared(args.output_dir)
    rec_root = prepared / "vietocr_rec"
    train_ann = rec_root / "annotations" / "train_balanced.txt"
    valid_ann = rec_root / "annotations" / "valid.txt"
    cfg = load_vietocr_base_config(args.vietocr_config)
    cfg["device"] = "cuda" if is_gpu_device(args.device) else "cpu"
    cfg["vocab"] = build_vocab_from_annotations([train_ann, valid_ann, rec_root / "annotations" / "test.txt"])
    cfg.setdefault("dataset", {})
    cfg["dataset"]["name"] = "hocba_gt_bbox"
    cfg["dataset"]["data_root"] = str(rec_root)
    cfg["dataset"]["train_annotation"] = "annotations/train_balanced.txt"
    cfg["dataset"]["valid_annotation"] = "annotations/valid.txt"
    cfg["dataset"]["image_height"] = int(cfg["dataset"].get("image_height", 64))
    cfg["dataset"]["image_min_width"] = int(cfg["dataset"].get("image_min_width", 32))
    cfg["dataset"]["image_max_width"] = int(cfg["dataset"].get("image_max_width", 1024))
    cfg.setdefault("trainer", {})
    cfg["trainer"]["iters"] = args.vietocr_iters
    cfg["trainer"]["batch_size"] = args.vietocr_batch_size or args.batch_size
    cfg["trainer"]["checkpoint"] = str(paths["rec_ckpt"] / "checkpoint.pth")
    cfg["trainer"]["export"] = str(paths["rec_ckpt"] / "weights.pth")
    cfg["trainer"]["log"] = str(paths["rec"] / "train.log")
    cfg["trainer"].setdefault("print_every", 50)
    cfg["trainer"].setdefault("valid_every", 500)
    cfg["trainer"].setdefault("checkpoint_every", 500)
    cfg["trainer"].setdefault("metrics", 1000)
    cfg.setdefault("optimizer", {})
    if args.vietocr_lr or args.learning_rate:
        cfg["optimizer"]["max_lr"] = args.vietocr_lr or args.learning_rate
    cfg.setdefault("dataloader", {})
    cfg["dataloader"]["num_workers"] = vietocr_num_workers(args)
    cfg["dataloader"]["pin_memory"] = is_gpu_device(args.device)
    cfg.setdefault("predictor", {})
    cfg["predictor"]["beamsearch"] = False
    cfg["quiet"] = False
    out_cfg = paths["rec"] / "vietocr_train_config.yml"
    out_cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_cfg


def train_rec(args: argparse.Namespace) -> None:
    cfg_path = build_vietocr_config(args)
    paths = ensure_dirs(args.output_dir)
    from vietocr.model.trainer import Trainer

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    resume_checkpoint = resolve_vietocr_resume_checkpoint(args.vietocr_resume_checkpoint)
    old_cwd = Path.cwd()
    os.chdir(paths["rec"])
    try:
        trainer = Trainer(cfg, pretrained=resume_checkpoint is None)
        if resume_checkpoint is not None:
            trainer.load_checkpoint(str(resume_checkpoint))
            print(f"Resumed VietOCR checkpoint: {resume_checkpoint}")
            print(f"Training {args.vietocr_iters} additional iterations from iter {trainer.iter}.")
        trainer.train()
        trainer.save_checkpoint(cfg["trainer"]["checkpoint"])
    finally:
        os.chdir(old_cwd)
    best_weight = Path(cfg["trainer"]["export"])
    if not best_weight.exists():
        best_weight = Path(cfg["trainer"]["checkpoint"])
    final_cfg = dict(cfg)
    final_cfg["weights"] = str(paths["rec_best"] / "weights.pth")
    final_cfg["cnn"]["pretrained"] = False
    shutil.copy2(best_weight, paths["rec_best"] / "weights.pth")
    (paths["rec_best"] / "vietocr_hocba_config.yml").write_text(
        yaml.safe_dump(final_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize_metric_text(text: str) -> str:
    return " ".join(str(text).strip().split())


def compute_text_metrics(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    char_edits = char_total = word_edits = word_total = exact = 0
    for row in rows:
        pred = normalize_metric_text(row["pred"])
        gt = normalize_metric_text(row["gt"])
        char_edits += edit_distance(list(gt), list(pred))
        char_total += len(gt)
        word_edits += edit_distance(gt.split(), pred.split())
        word_total += len(gt.split())
        exact += int(pred == gt)
    n = len(rows)
    return {
        "num_samples": n,
        "cer": char_edits / max(1, char_total),
        "wer": word_edits / max(1, word_total),
        "exact_match_accuracy": exact / max(1, n),
        "char_edits": char_edits,
        "char_total": char_total,
        "word_edits": word_edits,
        "word_total": word_total,
    }


def text_error_stats(gt: str, pred: str) -> Dict[str, Any]:
    gt = normalize_metric_text(gt)
    pred = normalize_metric_text(pred)
    char_edits = edit_distance(list(gt), list(pred))
    word_edits = edit_distance(gt.split(), pred.split())
    return {
        "char_edit_distance": char_edits,
        "word_edit_distance": word_edits,
        "cer": char_edits / max(1, len(gt)),
        "wer": word_edits / max(1, len(gt.split())),
        "correct": pred == gt,
    }


def read_rec_annotation_rows(data_root: Path, ann_path: Path, limit: Optional[int] = None) -> List[Tuple[str, str, Path]]:
    rows = []
    with ann_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            rel, gt = line.split("\t", 1)
            rows.append((rel, normalize_metric_text(gt), data_root / rel))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def draw_text_case(image_path: Path, gt: str, pred: str, out_path: Path, title: str = "") -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(image)
    pad = 120
    canvas = Image.new("RGB", (max(pil.width, 900), pil.height + pad), (255, 255, 255))
    canvas.paste(pil, (0, 0))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(canvas)
    y = pil.height + 8
    if title:
        draw.text((8, y), title, fill=(40, 40, 40))
        y += 22
    draw.text((8, y), f"GT:   {gt}", fill=(0, 120, 60))
    draw.text((8, y + 28), f"PRED: {pred}", fill=(190, 30, 30))
    stats = text_error_stats(gt, pred)
    draw.text((8, y + 56), f"char_edits={stats['char_edit_distance']} cer={stats['cer']:.4f} wer={stats['wer']:.4f}", fill=(40, 40, 40))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_worst_text_cases(rows: List[Dict[str, Any]], image_key: str, out_dir: Path, max_count: int) -> None:
    bad = [row for row in rows if not row.get("correct", False)]
    bad.sort(key=lambda r: (r.get("char_edit_distance", 0), r.get("wer", 0.0), r.get("cer", 0.0)), reverse=True)
    write_json(out_dir / "worst_cases.json", bad[:max_count])
    for idx, row in enumerate(bad[:max_count], 1):
        image_path = Path(row[image_key])
        draw_text_case(
            image_path,
            str(row.get("gt", "")),
            str(row.get("pred", "")),
            out_dir / f"worst_{idx:03d}_{image_path.stem}.jpg",
            title=str(row.get("image", row.get("image_file", ""))),
        )


def load_vietocr_predictor(args: argparse.Namespace):
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    best_dir = args.output_dir / "vietocr_rec" / "best_model"
    cfg_path = best_dir / "vietocr_hocba_config.yml"
    weights_path = best_dir / "weights.pth"
    if not cfg_path.exists():
        cfg_path = args.output_dir / "vietocr_rec" / "vietocr_train_config.yml"
    cfg = Cfg.load_config_from_file(str(cfg_path))
    cfg["weights"] = str(weights_path if weights_path.exists() else Path(cfg["trainer"]["checkpoint"]))
    cfg["device"] = "cuda" if is_gpu_device(args.device) else "cpu"
    cfg.setdefault("predictor", {})["beamsearch"] = False
    cfg["cnn"]["pretrained"] = False
    return Predictor(cfg)


def eval_rec(args: argparse.Namespace) -> None:
    paths = ensure_dirs(args.output_dir)
    prepared = require_prepared(args.output_dir)
    ann_path = prepared / "vietocr_rec" / "annotations" / "test.txt"
    rec_root = prepared / "vietocr_rec"
    predictor = load_vietocr_predictor(args)
    rows = []
    for rel, gt, image_path in read_rec_annotation_rows(rec_root, ann_path, args.eval_limit):
        pred = predictor.predict(Image.open(image_path).convert("RGB"))
        row = {
            "image": rel,
            "image_path": str(image_path),
            "gt": normalize_metric_text(gt),
            "pred": normalize_metric_text(pred),
        }
        row.update(text_error_stats(row["gt"], row["pred"]))
        rows.append(row)
    metrics = compute_text_metrics(rows)
    metrics["model_profile"] = profile_vietocr_model(args)
    write_model_profile(paths["rec"] / "model_profile.json", metrics["model_profile"])
    write_json(paths["rec"] / "eval_gt_bbox_metrics.json", metrics)
    write_json(paths["rec"] / "predictions_gt_bbox.json", rows)
    write_csv(paths["rec"] / "predictions_gt_bbox.csv", rows)
    save_worst_text_cases(rows, "image_path", paths["rec_errors"], args.worst_case_count)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def sort_bboxes_reading_order(bboxes: List[Polygon]) -> List[Polygon]:
    if not bboxes:
        return []
    rects = [bbox_from_poly(poly) for poly in bboxes]
    heights = [y2 - y1 for _, y1, _, y2 in rects]
    tolerance = (sum(heights) / max(1, len(heights))) * 0.5
    items = [(rect[0], rect[1], i, bboxes[i]) for i, rect in enumerate(rects)]
    items.sort(key=lambda x: x[1])
    rows, current, current_y = [], [], None
    for item in items:
        if current_y is None or abs(item[1] - current_y) <= tolerance:
            current.append(item)
            current_y = item[1] if current_y is None else current_y
        else:
            rows.extend(sorted(current, key=lambda x: x[0]))
            current = [item]
            current_y = item[1]
    rows.extend(sorted(current, key=lambda x: x[0]))
    return [item[3] for item in rows]


def recognize_crop_with_paddle(recognizer: Any, crop_bgr: np.ndarray) -> str:
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cv2.imwrite(str(tmp_path), crop_bgr)
        outputs = list(recognizer.predict([str(tmp_path)]))
        pred, _ = extract_rec_text(outputs[0] if outputs else {})
        return pred
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def recognize_crop_for_full(args: argparse.Namespace, recognizer: Any, crop_bgr: np.ndarray) -> str:
    if args.full_recognizer == "paddle_rec":
        return recognize_crop_with_paddle(recognizer, crop_bgr)
    return normalize_metric_text(recognizer.predict(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))))


def load_full_recognizer(args: argparse.Namespace):
    if args.full_recognizer == "paddle_rec":
        return load_paddle_recognizer(args)
    return load_vietocr_predictor(args)


def draw_error_case(image_path: Path, gt: List[Polygon], pred: List[Polygon], out_path: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return
    for poly in gt:
        cv2.polylines(image, [np.array(poly, dtype=np.int32).reshape(-1, 1, 2)], True, (0, 180, 0), 2)
    for poly in pred:
        cv2.polylines(image, [np.array(poly, dtype=np.int32).reshape(-1, 1, 2)], True, (0, 0, 230), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), image)


def eval_full_split(
    args: argparse.Namespace,
    paths: Dict[str, Path],
    detector: Any,
    recognizer: Any,
    split: str,
    model_profile: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    split_dir = paths["full"] / split
    split_errors = split_dir / "error_cases"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_errors.mkdir(parents=True, exist_ok=True)

    gt_by_image = records_by_split(args.dataset_root, split)
    rows = []
    text_rows = []
    total_tp = total_fp = total_fn = 0

    for image_file, gt_records in list(gt_by_image.items())[: args.eval_limit]:
        image_path = args.dataset_root / "images" / image_file
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        outputs = list(detector.predict([str(image_path)]))
        pred_boxes = sort_bboxes_reading_order(extract_det_boxes(outputs[0]) if outputs else [])
        gt_boxes = [r.polygon for r in gt_records]
        matches, tp, fp, fn = greedy_match(gt_boxes, pred_boxes, args.iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        pred_items = []

        if not pred_boxes and args.full_recognizer == "vietocr":
            pred_text = recognize_crop_for_full(args, recognizer, image)
            whole_image_box = [
                (0.0, 0.0),
                (float(image.shape[1]), 0.0),
                (float(image.shape[1]), float(image.shape[0])),
                (0.0, float(image.shape[0])),
            ]
            pred_items.append({"index": 0, "bbox": whole_image_box, "text": normalize_metric_text(pred_text), "fallback_whole_image": True})
            gt_text = " ".join(r.text for r in gt_records)
            text_row = {"image": image_file, "gt": gt_text, "pred": pred_items[0]["text"], "iou": None, "fallback_whole_image": True}
            text_row.update(text_error_stats(gt_text, pred_text))
            text_rows.append(text_row)
        else:
            for idx, poly in enumerate(pred_boxes):
                crop = crop_polygon_bgr(image, poly)
                pred_text = ""
                if crop is not None:
                    pred_text = recognize_crop_for_full(args, recognizer, crop)
                pred_items.append({"index": idx, "bbox": poly, "text": normalize_metric_text(pred_text)})
            for gi, pi, iou in matches:
                gt_text = gt_records[gi].text
                pred_text = pred_items[pi]["text"]
                text_row = {"image": image_file, "gt": gt_text, "pred": pred_text, "iou": iou}
                text_row.update(text_error_stats(gt_text, pred_text))
                text_rows.append(text_row)

        row = {
            "image_file": image_file,
            "split": split,
            "gt_text": [r.text for r in gt_records],
            "pred_text": [p["text"] for p in pred_items],
            "gt_boxes": gt_boxes,
            "predictions": pred_items,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        rows.append(row)
        text_errors = sum(1 for item in text_rows if item["image"] == image_file and not item.get("correct", False))
        row["text_errors"] = text_errors
        if fp or fn or text_errors:
            draw_error_case(image_path, gt_boxes, pred_boxes, split_errors / f"{Path(image_file).stem}.jpg")

    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    hmean = 2 * precision * recall / max(1e-12, precision + recall)
    metrics = {
        "split": split,
        "iou_threshold": args.iou_threshold,
        "images": len(rows),
        "metadata_images": dataset_metadata_split_summary(args.dataset_root)["metadata_split_counts"].get(split, 0),
        "images_with_valid_gt_boxes": len(gt_by_image),
        "detector": "PP-OCRv5_server_det official pretrained",
        "recognizer": args.full_recognizer,
        "det_precision": precision,
        "det_recall": recall,
        "det_hmean_f1": hmean,
        **{f"text_{k}": v for k, v in compute_text_metrics(text_rows).items()},
    }
    if model_profile is not None:
        metrics["model_profile"] = model_profile
    write_json(split_dir / "eval_metrics.json", metrics)
    write_json(split_dir / f"predictions_{split}.json", rows)
    write_csv(split_dir / f"predictions_{split}.csv", [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows])
    worst = sorted(rows, key=lambda r: (r.get("fp", 0) + r.get("fn", 0), r.get("text_errors", 0)), reverse=True)[: args.worst_case_count]
    write_json(split_errors / "worst_cases.json", worst)
    return metrics, rows


def eval_full(args: argparse.Namespace) -> None:
    paths = ensure_dirs(args.output_dir)
    args.detector_source = "official"
    args.model_version = "PP-OCRv5_server_det"
    model_profile = full_pipeline_model_profile(args)
    write_model_profile(paths["full"] / "model_profile.json", model_profile)
    detector = make_text_detector(args)
    recognizer = load_full_recognizer(args)
    metadata_summary = dataset_metadata_split_summary(args.dataset_root)
    all_metrics = {
        **metadata_summary,
        "detector": "PP-OCRv5_server_det official pretrained",
        "recognizer": args.full_recognizer,
        "model_profile": model_profile,
        "splits": {},
    }
    all_rows = {}
    for split in args.eval_splits:
        metrics, rows = eval_full_split(args, paths, detector, recognizer, split, model_profile)
        all_metrics["splits"][split] = metrics
        all_rows[split] = rows
        if split == "test":
            write_json(paths["full"] / "eval_metrics.json", metrics)
            write_json(paths["full"] / "predictions_test.json", rows)
            write_csv(paths["full"] / "predictions_test.csv", [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows])
    write_json(paths["full"] / "eval_metrics_all_splits.json", all_metrics)
    write_json(paths["full"] / "predictions_all_splits.json", all_rows)
    print(json.dumps(all_metrics, ensure_ascii=False, indent=2))


def profile_models(args: argparse.Namespace) -> None:
    paths = ensure_dirs(args.output_dir)
    profile = {
        "vietocr_recognizer": profile_vietocr_model(args),
        "detector": profile_detector_model(args),
        "paddle_recognizer": profile_paddle_rec_model(args),
    }
    profile["full_pipeline_vietocr_one_crop"] = {
        "detector": profile["detector"],
        "recognizer": profile["vietocr_recognizer"],
        "pipeline_one_crop": sum_profiles([profile["detector"], profile["vietocr_recognizer"]]),
    }
    profile["full_pipeline_paddle_rec_one_crop"] = {
        "detector": profile["detector"],
        "recognizer": profile["paddle_recognizer"],
        "pipeline_one_crop": sum_profiles([profile["detector"], profile["paddle_recognizer"]]),
    }
    profile["note"] = (
        "All FLOPs use 1 MAC = 2 FLOPs. Full pipeline total for one image is detector cost plus "
        "recognizer cost multiplied by the number of detected text boxes."
    )
    write_model_profile(paths["full"].parent / "model_profiles.json", profile)
    write_model_profile(paths["paddle"] / "model_profile.json", profile["detector"])
    write_model_profile(paths["rec"] / "model_profile.json", profile["vietocr_recognizer"])
    write_model_profile(paths["paddle_rec"] / "model_profile.json", profile["paddle_recognizer"])
    print(json.dumps(profile, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.paddleocr_root = args.paddleocr_root.resolve()
    args.vietocr_config = args.vietocr_config.resolve()
    set_seed(args.seed)

    if args.command == "prepare":
        prepare(args)
    elif args.command == "train-det":
        train_det(args)
    elif args.command == "export-det":
        export_det(args)
    elif args.command == "eval-det":
        eval_det(args)
    elif args.command == "train-rec":
        train_rec(args)
    elif args.command == "eval-rec":
        eval_rec(args)
    elif args.command == "train-paddle-rec":
        train_paddle_rec(args)
    elif args.command == "export-paddle-rec":
        export_paddle_rec(args)
    elif args.command == "eval-paddle-rec":
        eval_paddle_rec(args)
    elif args.command == "eval-full":
        eval_full(args)
    elif args.command == "profile-models":
        profile_models(args)
    elif args.command == "all":
        prepare(args)
        if not args.skip_train:
            if args.full_recognizer == "paddle_rec":
                train_paddle_rec(args)
                export_paddle_rec(args)
            else:
                train_rec(args)
        if args.full_recognizer == "paddle_rec":
            eval_paddle_rec(args)
        else:
            eval_rec(args)
        eval_full(args)


if __name__ == "__main__":
    main()
