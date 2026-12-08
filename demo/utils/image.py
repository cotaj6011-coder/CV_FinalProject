"""上傳影像解碼及偵測框繪製。"""

from io import BytesIO

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

MAX_UPLOAD_MB = 12
MAX_PIXELS = 12_000_000
COLORS = ("#f6cc50", "#74daf2", "#8be18b", "#fb9d75", "#d4a5ff", "#ff93c2")


def decode_image(data):
    if len(data) > MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"影像檔須小於 {MAX_UPLOAD_MB} MB。")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ("JPEG", "PNG"):
                raise ValueError("請上傳實際格式為 JPEG 或 PNG 的影像。")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("影像超過 1,200 萬像素，請先縮小。")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("影像檔無法解碼，請確認檔案完整。") from error


def annotate(image, predictions):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    stroke = max(1, min(image.size) // 220)
    font = ImageFont.load_default(size=max(11, stroke * 5))
    for prediction in predictions:
        x1, y1, x2, y2 = prediction["bbox"]
        color = COLORS[prediction["class_id"] % len(COLORS)]
        text = f"{prediction['class_name']} {prediction['confidence']:.0%}"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        text_width = draw.textlength(text, font=font) + 6
        text_height = font.size + 6
        x = max(0, min(x1, image.width - text_width))
        y = max(0, y1 - text_height)
        draw.rectangle((x, y, x + text_width, y + text_height), fill=color)
        draw.text((x + 3, y + 2), text, fill="#101827", font=font)
    return annotated
