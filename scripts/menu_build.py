"""
Генерирует static/catalogs/catalog_menu8.json из:
1) model.names (латиница yolo_name -> class_id)
2) overrides XLSX (menu8_overrides.xlsx) с колонками:
   yolo_name | name_ru | price_rub | unit | category_ru

Запуск:
  python scripts/menu_build.py --weights static/models/menu8.pt \
                               --overrides menu8_overrides.xlsx \
                               --out static/catalogs/catalog_menu8.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

CATEGORY_ORDER = [
    "Холодные закуски", "Блюда завтрака", "Первые блюда", "Гарниры", "Вторые блюда",
    "Самостоятельные блюда", "Выпечка", "Кондитерские изделия", "Напитки",
    "Добавки", "Посуда", "Упаковка", "Другое"
]

DEFAULT_COLORS = {
    "Холодные закуски": [0, 128, 255],
    "Блюда завтрака": [128, 0, 255],
    "Первые блюда": [255, 0, 0],
    "Гарниры": [0, 200, 0],
    "Вторые блюда": [255, 128, 0],
    "Самостоятельные блюда": [128, 128, 0],
    "Выпечка": [255, 0, 128],
    "Кондитерские изделия": [200, 0, 200],
    "Напитки": [0, 180, 180],
    "Добавки": [180, 100, 0],
    "Посуда": [80, 80, 80],
    "Упаковка": [120, 120, 200],
    "Другое": [180, 180, 180],
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--overrides", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    model = YOLO(str(args.weights))
    if isinstance(model.names, dict):
        id_to_name = {int(k): v for k, v in model.names.items()}
    else:
        id_to_name = {i: n for i, n in enumerate(model.names)}
    name_to_id = {v: k for k, v in id_to_name.items()}

    df = pd.read_excel(args.overrides)
    # ожидаемые колонки:
    # yolo_name | name_ru | price_rub | unit | category_ru

    by_class_id = {}
    for class_id, yname in id_to_name.items():
        row = df[df["yolo_name"] == yname].iloc[0] if not df[df["yolo_name"] == yname].empty else None
        name_ru = row["name_ru"] if row is not None and pd.notna(row["name_ru"]) else yname
        price_rub = float(row["price_rub"]) if row is not None and pd.notna(row["price_rub"]) else 0.0
        unit = row["unit"] if row is not None and pd.notna(row["unit"]) else "1 шт"
        category = row["category_ru"] if row is not None and pd.notna(row["category_ru"]) else "Другое"

        by_class_id[str(class_id)] = {
            "yolo_name": yname,
            "name": name_ru,
            "category": category,
            "unit": unit,
            "price_rub": price_rub,
        }

    out = {
        "by_class_id": by_class_id,
        "category_colors": DEFAULT_COLORS,
        "meta": {
            "num_classes": len(by_class_id),
            "category_order": CATEGORY_ORDER
        }
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved catalog: {args.out}")

if __name__ == "__main__":
    main()
