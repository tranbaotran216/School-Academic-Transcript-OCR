from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

Coordinate = tuple[float, float, float, float]

app = FastAPI(title="Pic Labeler PaddleOCR Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/detect-cells")
async def detect_cells(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    device = os.environ.get("PADDLE_DEVICE", "gpu:0")

    with tempfile.TemporaryDirectory() as temp_root:
        temp_path = Path(temp_root)
        input_path = temp_path / "input.jpg"
        output_dir = temp_path / "output"
        output_dir.mkdir(parents=True, exist_ok=True)

        contents = await file.read()
        input_path.write_bytes(contents)

        try:
            with Image.open(input_path) as image:
                width, height = image.size
                image.convert("RGB").save(input_path, format="JPEG")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Uploaded file is not a readable image.") from exc

        command = [
            "paddleocr",
            "table_recognition_v2",
            "-i",
            str(input_path),
            "--use_doc_orientation_classify",
            "False",
            "--use_doc_unwarping",
            "False",
            "--save_path",
            str(output_dir),
            "--device",
            device,
        ]

        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=500,
                detail="PaddleOCR CLI was not found. Install PaddleOCR and ensure 'paddleocr' is on PATH.",
            ) from exc

        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip()
            raise HTTPException(
                status_code=500,
                detail=f"PaddleOCR table_recognition_v2 failed on device {device}: {message}",
            )

        result_json = find_paddle_result_json(output_dir)
        if result_json is None:
            raise HTTPException(
                status_code=500,
                detail="PaddleOCR completed but no result JSON was found.",
            )

        boxes = parse_cell_boxes(result_json, width, height)
        return {"boxes": boxes, "count": len(boxes)}


def find_paddle_result_json(output_dir: Path) -> Path | None:
    json_files = sorted(output_dir.rglob("*.json"))
    result_files = [path for path in json_files if path.name.endswith("_res.json")]
    candidates = result_files or json_files
    return candidates[0] if candidates else None


def parse_cell_boxes(json_path: Path, image_width: int, image_height: int) -> list[dict[str, Any]]:
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    cell_boxes: list[Coordinate] = []
    for table in data.get("table_res_list", []):
        if not isinstance(table, dict):
            continue

        for raw_box in table.get("cell_box_list", []):
            coordinate = normalize_cell_box(raw_box, image_width, image_height)
            if coordinate is None:
                continue

            x1, y1, x2, y2 = coordinate
            if x2 - x1 < 5 or y2 - y1 < 5:
                continue

            cell_boxes.append(coordinate)

    sorted_boxes = sort_boxes_in_reading_order(cell_boxes)
    return [{"label": "", "coordinate": list(coordinate)} for coordinate in sorted_boxes]


def normalize_cell_box(raw_box: Any, image_width: int, image_height: int) -> Coordinate | None:
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
        return None

    try:
        x1 = float(raw_box[0])
        y1 = float(raw_box[1])
        x2 = float(raw_box[2])
        y2 = float(raw_box[3])
    except (TypeError, ValueError):
        return None

    left = clamp(min(x1, x2), 0, image_width)
    top = clamp(min(y1, y2), 0, image_height)
    right = clamp(max(x1, x2), 0, image_width)
    bottom = clamp(max(y1, y2), 0, image_height)
    return (left, top, right, bottom)


def sort_boxes_in_reading_order(boxes: list[Coordinate]) -> list[Coordinate]:
    if len(boxes) <= 1:
        return boxes

    heights = sorted(max(1.0, box[3] - box[1]) for box in boxes)
    median_height = heights[len(heights) // 2]
    row_tolerance = max(5.0, median_height * 0.5)
    rows: list[dict[str, Any]] = []

    for box in sorted(boxes, key=lambda item: ((item[1] + item[3]) / 2, item[0])):
        y_center = (box[1] + box[3]) / 2
        row = next(
            (
                candidate
                for candidate in rows
                if abs(candidate["center"] - y_center) <= row_tolerance
            ),
            None,
        )

        if row is None:
            rows.append({"center": y_center, "boxes": [box]})
            continue

        row["boxes"].append(box)
        row["center"] = sum((item[1] + item[3]) / 2 for item in row["boxes"]) / len(
            row["boxes"]
        )

    sorted_rows = sorted(rows, key=lambda row: row["center"])
    sorted_boxes: list[Coordinate] = []
    for row in sorted_rows:
        sorted_boxes.extend(sorted(row["boxes"], key=lambda item: item[0]))

    return sorted_boxes


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))
