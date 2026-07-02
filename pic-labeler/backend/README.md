# PaddleOCR Cell Detection Backend

This backend receives the current image from the React app, runs PaddleOCR Table Recognition V2 locally, and returns table cell boxes from `table_res_list[*].cell_box_list`.

It does not return OCR text boxes, OCR text, confidence scores, or any fields that belong in the exported annotation JSON.

## Setup

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install "paddleocr[doc-parser]"
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The backend uses `PADDLE_DEVICE` when set, and defaults to `gpu:0`.

```powershell
$env:PADDLE_DEVICE = "gpu:0"
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

## Endpoints

- `GET /health`
- `POST /detect-cells`

`POST /detect-cells` accepts multipart form data with a single image file field named `file`.

Response:

```json
{
  "boxes": [
    {
      "label": "",
      "coordinate": [0, 0, 100, 40]
    }
  ],
  "count": 1
}
```

## Manual PaddleOCR Check

```powershell
paddleocr table_recognition_v2 `
  -i "D:\projects\cs338\Trân\images\388_hocba_lop11_hoctap_bang_diemtrungbinh_62e60ab5-4627-422d-972a-4fca666b1afb.jpg" `
  --use_doc_orientation_classify False `
  --use_doc_unwarping False `
  --save_path "./output" `
  --device gpu:0
```

The parser intentionally reads only:

```python
data["table_res_list"][...]["cell_box_list"]
```

It does not parse `overall_ocr_res.rec_boxes`, `overall_ocr_res.dt_polys`, `table_ocr_pred.rec_boxes`, or `pred_html` for coordinates.
