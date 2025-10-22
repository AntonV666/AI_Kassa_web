from __future__ import annotations

import io
import os
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any, List


from fastapi import FastAPI, Request, UploadFile, File, Depends, HTTPException, status, Response, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jose import jwt, JWTError
from pydantic import BaseModel
from dotenv import load_dotenv

from services.yolo_service import (
    YOLOService,
    load_catalog,
    CATEGORY_ORDER,
    draw_detections_on_image,
)

load_dotenv()

# --- Config ---
SECRET_KEY = os.getenv("SECRET_KEY", "dev_secret")
JWT_COOKIE_NAME = os.getenv("JWT_COOKIE_NAME", "ai_kassa_token")
MODELS_DIR = Path(os.getenv("MODELS_DIR", "static/models"))
CATALOG_DIR = Path(os.getenv("CATALOG_DIR", "static/catalogs"))
DEMO_LOGIN = os.getenv("DEMO_LOGIN", "demo")
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "demo123")
MENU8_WEIGHTS = os.getenv("MENU8_WEIGHTS", "menu8.pt")
RESULTS_DIR = Path("static/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SORT_DISHES = os.getenv("SORT_DISHES", "True").lower() == "true"

ALGORITHM = "HS256"

# --- App ---
app = FastAPI(title="AI Kassa Tray Detection")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# --- YOLO + Catalog ---
yolo = YOLOService(weights_path=MODELS_DIR / MENU8_WEIGHTS)
catalog = load_catalog(CATALOG_DIR / "catalog_menu8.json")  # {by_class_id, category_colors}

# --- Auth helpers ---
class LoginForm(BaseModel):
    username: str
    password: str


def create_token(username: str, menu_id: int = 8) -> str:
    payload = {"sub": username, "menu_id": menu_id, "iat": int(time.time())}
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token

def try_get_user(request: Request) -> Optional[Dict[str, Any]]:
    token = request.cookies.get(JWT_COOKIE_NAME)
    if not token:
        return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        return None

def get_current_user(request: Request) -> Dict[str, Any]:
    token = request.cookies.get(JWT_COOKIE_NAME)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload  # {"sub": "...", "menu_id": 8, ...}
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)

# --- Routes (HTML pages) ---
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    user = try_get_user(request)
    return RedirectResponse(url="/upload" if user else "/login")


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "title": "Вход"})

@app.post("/login")
async def login(request: Request, response: Response,
                username: Optional[str] = Form(None),
                password: Optional[str] = Form(None)):
    # Определяем тип входящего запроса
    if username is None or password is None:
        # пробуем JSON
        try:
            data = await request.json()
            username = data.get("username")
            password = data.get("password")
        except Exception:
            pass

    if username == DEMO_LOGIN and password == DEMO_PASSWORD:
        token = create_token(username=username, menu_id=8)
        resp = RedirectResponse(url="/upload", status_code=status.HTTP_302_FOUND)
        resp.set_cookie(JWT_COOKIE_NAME, token, httponly=True, samesite="lax", max_age=60*60*8)
        return resp

    # На всякий случай очищаем битую cookie
    resp = RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    resp.delete_cookie(JWT_COOKIE_NAME)
    raise HTTPException(status_code=401, detail="Неверный логин или пароль")

@app.get("/logout")
def logout():
    response = RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    response.delete_cookie(JWT_COOKIE_NAME)
    return response

@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request, user=Depends(get_current_user)):
    return templates.TemplateResponse(
        "upload.html",
        {
            "request": request,
            "title": "Загрузка изображения",
            "username": user.get("sub"),
        },
    )

# --- Prediction API/HTML ---
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    user=Depends(get_current_user),
):
    # 1) Прочитать изображение
    content = await file.read()

    # 2) YOLO инференс
    det = yolo.predict_bytes(content)  # {"boxes": [...], "classes": [...], "scores": [...], "yolo_names": [...]}

    # 3) Сопоставить с каталогом, собрать строки таблицы
    by_class_id = catalog.get("by_class_id", {})
    category_colors = catalog.get("category_colors", {})
    rows: List[Dict[str, Any]] = []
    subtotal = 0.0

    # Счётчик по yolo_name (группируем одинаковые блюда)
    counts: Dict[str, int] = {}
    for yname in det["yolo_names"]:
        counts[yname] = counts.get(yname, 0) + 1

    # Преобразуем yolo_name -> class_id (обратная карта из YOLOService)
    id_map = yolo.name_to_id

    # Сформировать строки
    row_idx = 1
    for yname, cnt in counts.items():
        class_id = id_map.get(yname)
        item = by_class_id.get(str(class_id), {})
        name_ru = item.get("name", yname)
        category_ru = item.get("category", "Другое")
        unit = item.get("unit", "1 шт")
        price = float(item.get("price_rub", 0))
        amount = cnt
        total = price * amount
        subtotal += total

        rows.append(
            {
                "idx": row_idx,
                "yolo_name": yname,
                "name_ru": name_ru,
                "category_ru": category_ru,
                "unit": unit,
                "price_rub": price,
                "amount": amount,
                "total_rub": total,
            }
        )
        row_idx += 1

    # --- Безопасный category_lookup ---
    def _category_lookup(yname: str) -> str:
        class_id = yolo.name_to_id.get(yname)
        if class_id is None:
            return "Другое"
        return by_class_id.get(str(class_id), {}).get("category", "Другое")

    # 4) Отрисовать bbox/номера на исходнике
    annotated_bytes = draw_detections_on_image(
        content,
        det["boxes"],
        det["yolo_names"],
        category_colors=category_colors,
        category_lookup=_category_lookup,
    )

    # Сохранить результат в static/results
    stamp = int(time.time() * 1000)
    out_name = f"result_{stamp}.jpg"
    out_path = RESULTS_DIR / out_name
    with open(out_path, "wb") as f:
        f.write(annotated_bytes)

    # --- Сортировка по категориям (вкл/выкл через .env) ---
    if SORT_DISHES:
        sort_key = {name: i for i, name in enumerate(CATEGORY_ORDER)}
        rows.sort(key=lambda r: (sort_key.get(r["category_ru"], 999), r["name_ru"]))

    return templates.TemplateResponse(
    "result.html",
    {
        "request": request,
        "title": "Результат детекции",
        "image_url": f"/static/results/{out_name}",
        "rows": rows,
        "subtotal": subtotal,
    },
)


# Healthcheck
@app.get("/health")
def health():
    return {"status": "ok"}
