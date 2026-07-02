import os
import cv2
import numpy as np
import pandas as pd
import json
import torch
import tempfile
from pathlib import Path
from PIL import Image
import gradio as gr

# Import PaddleOCR module APIs
from paddleocr import TextDetection, TextRecognition

# Import VietOCR
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg

VIETOCR_CONFIG = os.environ.get("VIETOCR_CONFIG", "vietocr/best_model/vietocr_hocba_config_v4.yml")
VIETOCR_MODEL = os.environ.get("VIETOCR_MODEL", "vietocr/best_model/weights.pth")
PADDLE_REC_MODEL_DIR = os.environ.get("PADDLE_REC_MODEL_DIR", "outputs/paddle_rec/inference")

# Global variables for caching models
paddle_detector = None
vietocr_model = None
paddle_rec_model = None

DETECTOR_MODEL_NAME = "PP-OCRv5_server_det"
PADDLE_REC_MODEL_NAME = "PP-OCRv5_server_rec"
RECOGNIZERS = {
    "VietOCR fine-tuned": "vietocr",
    "PP-OCRv5_rec fine-tuned": "paddle_rec",
}


def get_paddle_device():
    try:
        import paddle

        return "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"
    except Exception:
        return "cpu"


def get_vietocr_device():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def is_exported_paddle_model_dir(path):
    if not path:
        return False
    model_dir = Path(path)
    return (
        model_dir.exists()
        and (model_dir / "inference.pdiparams").exists()
        and ((model_dir / "inference.json").exists() or (model_dir / "inference.pdmodel").exists())
    )


def load_paddle_detector(device=None):
    device = device or get_paddle_device()
    print(f"Loading PaddleOCR text detector: {DETECTOR_MODEL_NAME} official pretrained on {device}")
    return TextDetection(model_name=DETECTOR_MODEL_NAME, model_dir=None, device=device, enable_mkldnn=False)


def load_paddle_recognizer(device=None):
    device = device or get_paddle_device()
    if not is_exported_paddle_model_dir(PADDLE_REC_MODEL_DIR):
        raise FileNotFoundError(
            "PADDLE_REC_MODEL_DIR is not a valid exported PaddleOCR recognition model directory. "
            "Set PADDLE_REC_MODEL_DIR to outputs/paddle_rec/inference after running export-paddle-rec."
        )
    print(f"Loading PaddleOCR text recognizer: {PADDLE_REC_MODEL_NAME} from {PADDLE_REC_MODEL_DIR} on {device}")
    return TextRecognition(model_name=PADDLE_REC_MODEL_NAME, model_dir=PADDLE_REC_MODEL_DIR, device=device)


def load_vietocr(config_path, model_path, device='cpu'):
    print(f"Loading VietOCR from {config_path} and {model_path} on {device}")
    config = Cfg.load_config_from_file(config_path)
    config['weights'] = model_path
    config['cnn']['pretrained'] = False
    config['device'] = device
    config['predictor'] = {'beamsearch': False}
    detector = Predictor(config)
    return detector


def result_json(res):
    if hasattr(res, "json"):
        js = res.json
        return js() if callable(js) else js
    if isinstance(res, dict):
        return res
    return {}


def extract_rec_text(res):
    js = result_json(res)
    if "res" in js and isinstance(js["res"], dict):
        js = js["res"]
    for key in ("rec_text", "text", "pred", "label"):
        if key in js:
            return str(js.get(key, "")).strip()
    if isinstance(res, (list, tuple)) and res and isinstance(res[0], str):
        return str(res[0]).strip()
    return ""


def normalize_polygon(poly):
    points = np.array(poly, dtype="float32")
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 2:
        return None
    return [[float(x), float(y)] for x, y in points[:4]]


def extract_det_boxes(res):
    js = result_json(res)
    if "res" in js and isinstance(js["res"], dict):
        js = js["res"]

    for key in ("dt_polys", "dt_boxes", "boxes", "points", "polygons", "rec_polys", "det_polys"):
        value = js.get(key)
        if value is None:
            continue

        boxes = []
        for box in value:
            if len(box) == 4 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in box):
                x1, y1, x2, y2 = map(float, box)
                boxes.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            else:
                poly = normalize_polygon(box)
                if poly:
                    boxes.append(poly)
        return boxes
    return []


def polygon_area(poly):
    pts = np.array(poly, dtype="float32")
    if pts.shape[0] < 3:
        return 0.0
    return float(abs(cv2.contourArea(pts)))


def detect_bboxes(image_path_or_np, detector):
    outputs = list(detector.predict([image_path_or_np]))
    if not outputs:
        return []
    boxes = extract_det_boxes(outputs[0])
    return [box for box in boxes if polygon_area(box) > 4.0]

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def crop_polygon(image, polygon):
    pts = np.array(polygon, dtype="float32")
    rect = order_points(pts)
    
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    if maxWidth < 2 or maxHeight < 2:
        return None
    
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
        
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

def recognize_crop_vietocr(image_np, recognizer):
    if image_np is None or image_np.size == 0:
        return ""
    img_pil = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
    text = recognizer.predict(img_pil)
    return text


def recognize_crop_paddle(image_np, recognizer):
    if image_np is None or image_np.size == 0:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cv2.imwrite(str(tmp_path), image_np)
        outputs = list(recognizer.predict([str(tmp_path)]))
        return extract_rec_text(outputs[0] if outputs else {})
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def recognize_crop(image_np, recognizer, recognizer_type):
    if recognizer_type == "paddle_rec":
        return recognize_crop_paddle(image_np, recognizer)
    return recognize_crop_vietocr(image_np, recognizer)

def sort_bboxes_reading_order(bboxes, tolerance=None):
    if not bboxes:
        return []
        
    rects = [cv2.boundingRect(np.array(poly, dtype="float32")) for poly in bboxes]
    
    if tolerance is None:
        heights = [r[3] for r in rects]
        tolerance = (sum(heights) / len(heights)) * 0.5 if heights else 10
        
    boxes_with_idx = [(rect[0], rect[1], rect[2], rect[3], i, bboxes[i]) for i, rect in enumerate(rects)]
    boxes_with_idx.sort(key=lambda item: item[1])
    
    sorted_boxes = []
    current_row = []
    current_y = None
    
    for box in boxes_with_idx:
        x, y, w, h, idx, poly = box
        if current_y is None:
            current_y = y
            current_row.append(box)
        else:
            if abs(y - current_y) <= tolerance:
                current_row.append(box)
            else:
                current_row.sort(key=lambda item: item[0])
                sorted_boxes.extend(current_row)
                current_row = [box]
                current_y = y
                
    if current_row:
        current_row.sort(key=lambda item: item[0])
        sorted_boxes.extend(current_row)
        
    sorted_polys = [item[5] for item in sorted_boxes]
    return sorted_polys

def initialize_models(recognizer_choice):
    global paddle_detector, vietocr_model, paddle_rec_model
    paddle_device = get_paddle_device()
    if paddle_detector is None:
        paddle_detector = load_paddle_detector(device=paddle_device)

    recognizer_type = RECOGNIZERS.get(recognizer_choice, recognizer_choice)
    if recognizer_type == "paddle_rec":
        if paddle_rec_model is None:
            paddle_rec_model = load_paddle_recognizer(device=paddle_device)
        return paddle_detector, paddle_rec_model, recognizer_type

    if vietocr_model is None:
        device = get_vietocr_device()
        vietocr_model = load_vietocr(VIETOCR_CONFIG, VIETOCR_MODEL, device)
    return paddle_detector, vietocr_model, recognizer_type

def run_pipeline(image_path, paddle_detector, recognizer, recognizer_type):
    img = cv2.imread(image_path)
    if img is None:
        return None, []
        
    bboxes = detect_bboxes(image_path, paddle_detector)
    
    results = []
    if not bboxes:
        print("No valid bboxes detected, using whole image.")
        text = recognize_crop(img, recognizer, recognizer_type)
        results.append({
            'bbox': [[0.0, 0.0], [float(img.shape[1]), 0.0], [float(img.shape[1]), float(img.shape[0])], [0.0, float(img.shape[0])]],
            'text': text,
            'crop': img
        })
    else:
        sorted_bboxes = sort_bboxes_reading_order(bboxes)
        
        for poly in sorted_bboxes:
            crop = crop_polygon(img, poly)
            if crop is None:
                continue
            text = recognize_crop(crop, recognizer, recognizer_type)
            results.append({
                'bbox': poly,
                'text': text,
                'crop': crop
            })
            
    return img, results

def draw_bboxes(img, results):
    annotated = img.copy()
    for i, res in enumerate(results):
        poly = np.array(res['bbox'], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(annotated, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
        
        # Add index
        x, y = int(poly[0][0][0]), int(poly[0][0][1])
        cv2.putText(annotated, str(i), (max(0, x), max(0, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return annotated

def process_image(image_path, recognizer_choice):
    if not image_path:
        return None, "No image provided", None, None

    try:
        det, rec, recognizer_type = initialize_models(recognizer_choice)
    except Exception as exc:
        return None, f"Error loading model: {type(exc).__name__}: {exc}", None, None
    img, results = run_pipeline(image_path, det, rec, recognizer_type)
    
    if img is None:
        return None, "Error loading image", None, None
        
    annotated_img = draw_bboxes(img, results)
    
    extracted_text = []
    csv_data = []
    crops_gallery = []
    
    for i, res in enumerate(results):
        text = res['text']
        bbox = res['bbox']
        bbox_json = json.dumps(bbox, ensure_ascii=False)
        extracted_text.append(f"[{i}] {text}\n    bbox={bbox_json}")
        
        csv_data.append({
            'index': i,
            'text': text,
            'bbox': bbox_json
        })
        
        crop_rgb = cv2.cvtColor(res['crop'], cv2.COLOR_BGR2RGB)
        crops_gallery.append((crop_rgb, f"[{i}] {text}"))
        
    full_text = "\n".join(extracted_text)
    
    df = pd.DataFrame(csv_data)
    out_dir = Path("gradio_outputs")
    out_dir.mkdir(exist_ok=True)

    stem = Path(image_path).stem
    csv_path = out_dir / f"{stem}_ocr_results.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    json_path = out_dir / f"{stem}_ocr_results.json"
    json_rows = [
        {"index": row["index"], "text": row["text"], "bbox": json.loads(row["bbox"])}
        for row in csv_data
    ]
    json_path.write_text(json.dumps(json_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    
    annotated_path = out_dir / f"{stem}_annotated.jpg"
    cv2.imwrite(str(annotated_path), annotated_img)
    
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    
    return annotated_img_rgb, full_text, crops_gallery, [str(json_path), str(csv_path), str(annotated_path)]

# Gradio Interface
with gr.Blocks(title="Vietnamese Transcript OCR") as demo:
    gr.Markdown("# OCR on Vietnamese Academic Transcripts")
    gr.Markdown("Detection is fixed to official pretrained PP-OCRv5. Choose either fine-tuned VietOCR or fine-tuned PP-OCRv5 recognition.")
    
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="filepath", label="Upload Image")
            recognizer_input = gr.Dropdown(
                choices=list(RECOGNIZERS.keys()),
                value="VietOCR fine-tuned",
                label="Recognizer",
            )
            submit_btn = gr.Button("Run Pipeline", variant="primary")
            
        with gr.Column(scale=1):
            annotated_output = gr.Image(type="numpy", label="Annotated Image")
            text_output = gr.Textbox(label="Extracted Text", lines=10)
            file_output = gr.File(label="Download Results")
            
    with gr.Row():
        crops_output = gr.Gallery(label="Cropped Regions", columns=4, height="auto")

    submit_btn.click(
        fn=process_image,
        inputs=[image_input, recognizer_input],
        outputs=[annotated_output, text_output, crops_output, file_output]
    )

if __name__ == "__main__":
    demo.launch(share=True)
