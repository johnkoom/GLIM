from pathlib import Path

from PIL import Image, ImageDraw
from pypdf import PdfReader
import pypdfium2 as pdfium


root = Path(__file__).resolve().parents[2]
src = root / "output" / "pdf" / "GLIM1_총감사_개정판_v3_DAYBREAK_2026-08-22.pdf"
out = Path(__file__).resolve().parent / "daybreak_render"
out.mkdir(parents=True, exist_ok=True)

reader = PdfReader(str(src))
parts = []
for idx, page in enumerate(reader.pages, 1):
    parts.append(f"\n===== PAGE {idx} =====\n")
    parts.append(page.extract_text() or "")
(out / "extracted.txt").write_text("".join(parts), encoding="utf-8")

pdf = pdfium.PdfDocument(str(src))
thumbs = []
for idx in range(len(pdf)):
    scale = 1.55 if idx >= 23 else 0.72
    bitmap = pdf[idx].render(scale=scale)
    img = bitmap.to_pil().convert("RGB")
    if idx >= 23:
        img.save(out / f"page-{idx + 1:02d}.png")
    img.thumbnail((470, 665))
    canvas = Image.new("RGB", (490, 710), "white")
    canvas.paste(img, ((490 - img.width) // 2, 18))
    ImageDraw.Draw(canvas).text((12, 686), f"page {idx + 1}", fill="black")
    thumbs.append(canvas)

cols = 4
rows = (len(thumbs) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 490, rows * 710), "#d8d8d8")
for idx, img in enumerate(thumbs):
    sheet.paste(img, ((idx % cols) * 490, (idx // cols) * 710))
sheet.save(out / "contact-sheet.png")

print(f"pages={len(reader.pages)}")
print(f"bytes={src.stat().st_size}")
print(out / "contact-sheet.png")
