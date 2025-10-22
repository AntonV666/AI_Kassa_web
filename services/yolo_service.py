from __future__ import annotations

import io
import os
from pathlib import Path
from typing import List, Dict, Any, Callable, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
import json

CATEGORY_ORDER = [
    "Холодные закуски", "Блюда завтрака", "Первые блюда", "Гарниры", "Вторые блюда",
    "Самостоятельные блюда", "Выпечка", "Кондитерские изделия", "Напитки",
    "Добавки", "Посуда", "Упаковка", "Другое"
]

def load_catalog(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"by_class_id": {}, "category_colors": {}}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

class YOLOService:
    def __init__(self, weights_path: Path):
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {weights_path}")
        self.model = YOLO(str(weights_path))
        # self.model.names: dict[int, str]
        self.id_to_name = {int(k): v for k, v in self.model.names.items()} if isinstance(self.model.names, dict) else {i: n for i, n in enumerate(self.model.names)}
        self.name_to_id = {v: k for k, v in self.id_to_name.items()}

    def predict_bytes(self, img_bytes: bytes, conf: float = 0.25, iou: float = 0.45) -> Dict[str, Any]:
        # cv2.imdecode expects np.uint8 buffer
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image")

        results = self.model.predict(source=img, conf=conf, iou=iou, verbose=False)
        # Берём первый батч
        r = results[0]
        # boxes.xyxy (x1,y1,x2,y2), boxes.cls (class_id), boxes.conf
        boxes_xyxy = r.boxes.xyxy.cpu().numpy().astype(int).tolist()
        classes = r.boxes.cls.cpu().numpy().astype(int).tolist()
        confs = r.boxes.conf.cpu().numpy().tolist()
        yolo_names = [self.id_to_name[c] for c in classes]

        return {
            "boxes": boxes_xyxy,
            "classes": classes,
            "scores": confs,
            "yolo_names": yolo_names,
            "image_shape": img.shape[:2],  # (h, w)
        }

def _color_for_category(category: str, category_colors: Dict[str, List[int]]) -> Tuple[int, int, int]:
    # OpenCV BGR
    rgb = category_colors.get(category)
    if rgb and len(rgb) == 3:
        r, g, b = rgb
        return (b, g, r)
    # fallback
    return (0, 200, 255)

def draw_detections_on_image(
    img_bytes: bytes,
    boxes_xyxy: List[List[int]],
    yolo_names: List[str],
    category_colors: Dict[str, List[int]],
    category_lookup: Callable[[str], str],
) -> bytes:
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image")

    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy, start=1):
        yname = yolo_names[i-1] if i-1 < len(yolo_names) else "?"
        cat = category_lookup(yname)
        color = _color_for_category(cat, category_colors)
        # box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        # label index
        label = f"{i}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        ty = max(y1, th + 6)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + baseline - 2), color, -1)
        cv2.putText(img, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

    # encode back to JPEG
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode result image")
    return buf.tobytes()
