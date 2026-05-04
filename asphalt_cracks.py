"""
Сегментация трещин на асфальте — конвейер OpenCV v2
====================================================
Улучшенный алгоритм, отделяющий трещины от зёрен заполнителя:

  КЛЮЧЕВОЕ НАЗНАЧЕНИЕ:
    Зёрна = изолированные, округлые тёмные пятна
    Трещины = вытянутые, связные тёмные структуры

  КОНВЕЙЕР:
    1.  Оттенки серого + CLAHE  (нормализация освещения)
    2.  Размытие по Гауссу      (подавление шума сенсора)
    3.  Процентильный порог (самые тёмные 3% = кандидаты в трещины, адаптируется к яркости)
    4.  Морфологическое открытие  (удаление изолированных точек)
    5.  Морфологическое закрытие (соединение разрывов внутри трещины; 
        размер ядра масштабируется под разрешение)
    6.  ConnectedComponents + minAreaRect вытянутость ≥ 2.5
        (minAreaRect учитывает поворот — идеально ловит диагональные трещины)
    7.  Визуализация: наложение / маска / скелет / рамки / композит
"""

import cv2
import numpy as np
import os
import sys
import time
from pathlib import Path


# ─────────────────────────── КОНФИГУРАЦИЯ ───────────────────────────
CFG = {
    # Предобработка
    "clahe_clip":        2.0,
    "clahe_grid":        (8, 8),
    "blur_ksize":        (3, 3),

    # Процентильный порог: включаем самые тёмные N% пикселей как кандидатов
    "dark_percentile":   3,

    # Морфология
    "open_ksize":        3,         # открытие для удаления изолированных точек

    # Размер ядра закрытия = max(9, диагональ_изображения/80), ограничен 25 пикселями
    # (вычисляется автоматически для каждого изображения — ручной настройки не требуется)

    # Геометрические фильтры компонентов
    "min_area_px":       200,       # отбросить слишком маленькие пятна
    "max_area_frac":     0.25,      # отбросить пятна > 25% изображения (фон)
    "min_elongation":    2.5,       # порог отношения длинной стороны к короткой через minAreaRect

    # Визуализация
    "overlay_alpha":     0.60,
    "crack_bgr":         (0, 40, 220),     # красное наложение
    "bbox_bgr":          (0, 220, 255),    # жёлтые ограничивающие рамки
    "skel_bgr":          (0, 255, 200),    # цвет скелета (цианово-зелёный)
}
# ───────────────────────────────────────────────────────────────


# ──────────────────── ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ──────────────────────────

def load(path: str) -> np.ndarray:
    """Загружает изображение в формате BGR."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {path}")
    return img


def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """Оттенки серого → CLAHE → лёгкое размытие."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(CFG["clahe_clip"], CFG["clahe_grid"])
    enhanced = clahe.apply(gray)
    return cv2.GaussianBlur(enhanced, CFG["blur_ksize"], 0)


def crack_seeds(gray: np.ndarray) -> np.ndarray:
    """
    Порог: оставляем только самые тёмные N% пикселей.
    Автоматически адаптируется к общей яркости изображения.
    """
    t = int(np.percentile(gray, CFG["dark_percentile"]))
    _, mask = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
    # Удаляем изолированные одиночные пиксели
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (CFG["open_ksize"], CFG["open_ksize"])
    )
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)


def connect_cracks(seeds: np.ndarray, img_shape: tuple) -> np.ndarray:
    """
    Морфологическое закрытие соединяет маленькие разрывы внутри трещин.
    Размер ядра масштабируется под разрешение изображения.
    """
    h, w = img_shape[:2]
    diag = (h * h + w * w) ** 0.5
    close_px = int(np.clip(diag / 80, 9, 25))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
    return cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, k)


def filter_cracks(closed: np.ndarray, img_area: int) -> tuple:
    """
    Анализ связных компонент с фильтром по вытянутости через minAreaRect.

    minAreaRect даёт повёрнутую ограничивающую рамку — критически важно для
    обнаружения диагональных трещин, которые в осевой рамке выглядели бы почти квадратными.

    Возвращает (маска_трещин, список_словарей_статистики).
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )
    mask = np.zeros_like(closed)
    info = []

    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < CFG["min_area_px"]:
            continue
        if area > CFG["max_area_frac"] * img_area:
            continue

        pts = np.column_stack(np.where(labels == i))
        if len(pts) < 5:
            continue

        # minAreaRect: возвращает (центр, (ширина, высота), угол)
        rect = cv2.minAreaRect(pts[:, ::-1].astype(np.float32))
        rw, rh = rect[1]
        if min(rw, rh) < 1:
            continue
        elongation = max(rw, rh) / min(rw, rh)

        if elongation >= CFG["min_elongation"]:
            mask[labels == i] = 255
            info.append({
                "area":        int(area),
                "elongation":  round(float(elongation), 1),
                "bbox_w":      int(stats[i, cv2.CC_STAT_WIDTH]),
                "bbox_h":      int(stats[i, cv2.CC_STAT_HEIGHT]),
                "rot_w":       int(max(rw, rh)),
                "rot_h":       int(min(rw, rh)),
            })

    return mask, info


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """Итеративная эрозия для построения скелета (приближение Чжан-Суэна на чистом OpenCV)."""
    skel = np.zeros_like(mask)
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    img = mask.copy()
    while True:
        eroded = cv2.erode(img, el)
        temp   = cv2.subtract(img, cv2.dilate(eroded, el))
        skel   = cv2.bitwise_or(skel, temp)
        img    = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def make_overlay(orig: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Накладывает цветную заливку трещин на оригинал."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    layer = np.zeros_like(orig)
    cv2.drawContours(layer, contours, -1, CFG["crack_bgr"], -1)
    out = cv2.addWeighted(orig, 1.0, layer, CFG["overlay_alpha"], 0)
    cv2.drawContours(out, contours, -1, CFG["crack_bgr"], 1)
    return out


def make_bboxes(orig: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Рисует ограничивающие прямоугольники и подписи площади."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = orig.copy()
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(out, (x, y), (x + w, y + h), CFG["bbox_bgr"], 2)
        cv2.putText(
            out, f"{int(cv2.contourArea(cnt))}px",
            (x, max(y - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            CFG["bbox_bgr"], 1, cv2.LINE_AA,
        )
    return out


def make_composite(orig, overlay, mask_bgr, bboxes) -> np.ndarray:
    """Собирает 4 изображения в сетку 2×2 с подписями."""
    h, w = orig.shape[:2]
    th, tw = h // 2, w // 2

    def rs(img):
        return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)

    def lbl(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (len(text) * 9 + 8, 22), (15, 15, 15), -1)
        cv2.putText(out, text, (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
        return out

    top    = np.hstack([lbl(rs(orig),     "ORIGINAL"),
                        lbl(rs(overlay),  "OVERLAY")])
    bottom = np.hstack([lbl(rs(mask_bgr), "MASK"),
                        lbl(rs(bboxes),   "BOUNDING BOXES")])
    return np.vstack([top, bottom])


# ──────────────────── ГЛАВНАЯ ФУНКЦИЯ ───────────────

def main():
    # 1. Определяем входные изображения и выходную папку
    paths = sys.argv[1:] or [
        r"D:\Downloads\task\cracks\img-1.png",
        r"D:\Downloads\task\cracks\img-2.png",
        r"D:\Downloads\task\cracks\img-3.png",
    ]
    out_dir = r"D:\Downloads\task\cracks\results"

    all_stats = []

    # 2. Обрабатываем каждое изображение
    for p in paths:
        if not os.path.exists(p):
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Не найден файл: {p}")
            continue

        print(f"\n{'─' * 60}")
        print(f"Обработка: {p}")
        
        # ---- ИЗМЕРЕНИЕ ВРЕМЕНИ ----
        start_time = time.perf_counter()

        # ---- ШАГ 1: Загрузка ----
        orig = load(p)
        h, w = orig.shape[:2]
        img_area = h * w
        img_memory_mb = orig.nbytes / (1024 * 1024)

        # ---- ШАГ 2: Предобработка (серый + CLAHE + blur) ----
        gray_eq = preprocess(orig)

        # ---- ШАГ 3: Выделение семян (процентильный порог + открытие) ----
        seeds = crack_seeds(gray_eq)

        # ---- ШАГ 4: Морфологическое закрытие для соединения фрагментов ----
        closed = connect_cracks(seeds, orig.shape)

        # ---- ШАГ 5: Фильтрация компонентов по площади и вытянутости (minAreaRect) ----
        mask, _ = filter_cracks(closed, img_area)   # статистика info нам не нужна

        # ---- ШАГ 6: Вычисление покрытия трещинами ----
        crack_px = int(np.sum(mask > 0))
        crack_pct = round(100 * crack_px / img_area, 3)

        # ---- ШАГ 7: Построение скелета ----
        skel_gray = skeletonize(mask)
        skel_bgr = np.zeros_like(orig)
        skel_bgr[skel_gray > 0] = CFG["skel_bgr"]

        # ---- ШАГ 8: Визуализации ----
        overlay = make_overlay(orig, mask)
        bboxes = make_bboxes(orig, mask)
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        composite = make_composite(orig, overlay, mask_bgr, bboxes)

        # ---- ШАГ 9: Сохранение результатов ----
        name = Path(p).stem
        save_dir = Path(out_dir) / name
        save_dir.mkdir(parents=True, exist_ok=True)
        q = [cv2.IMWRITE_JPEG_QUALITY, 93]
        cv2.imwrite(str(save_dir / "01_original.jpg"),   orig,      q)
        cv2.imwrite(str(save_dir / "02_overlay.jpg"),    overlay,   q)
        cv2.imwrite(str(save_dir / "03_mask.jpg"),       mask_bgr,  q)
        cv2.imwrite(str(save_dir / "04_skeleton.jpg"),   skel_bgr,  q)
        cv2.imwrite(str(save_dir / "05_bboxes.jpg"),     bboxes,    q)
        cv2.imwrite(str(save_dir / "06_composite.jpg"),  composite, q)

        elapsed_time = time.perf_counter() - start_time

        # ---- ВЫВОД СТАТИСТИКИ ----
        print(f"  Размер: {w}×{h} px")
        print(f"  Покрытие трещинами: {crack_px} px ({crack_pct} %)")
        print(f"  Время выполнения: {elapsed_time:.2f} сек")
        print(f"  Объём данных (исх.): {img_memory_mb:.2f} МБ")

        all_stats.append({
            "name": name,
            "crack_pct": crack_pct
        })

    # ---- ИТОГОВАЯ ТАБЛИЦА ----
    print(f"\n{'=' * 60}")
    print(f"{'  ИЗОБРАЖЕНИЕ':<25} {'ТРЕЩИН %':>8}")
    print(f"{'─' * 60}")
    for s in all_stats:
        print(f"  {s['name']:<23} {s['crack_pct']:>7.3f}%")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
