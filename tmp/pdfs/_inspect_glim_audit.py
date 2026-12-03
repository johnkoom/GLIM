from pathlib import Path

from PIL import Image, ImageDraw
from pypdf import PdfReader
import pypdfium2 as pdfium


root = Path(__file__).resolve().parents[2]
src = root / "output" / "pdf" / "GLIM1_총감사_개정판_2026-08-18.pdf"
out = Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)

reader = PdfReader(str(src))
parts = []
for idx, page in enumerate(reader.pages, 1):
    parts.append(f"\n===== PAGE {idx} =====\n")
    parts.append(page.extract_text() or "")
(out / "GLIM1_총감사_개정판_2026-08-18.txt").write_text(
    "".join(parts), encoding="utf-8"
)

pdf = pdfium.PdfDocument(str(src))
thumbs = []
for idx in range(len(pdf)):
    bitmap = pdf[idx].render(scale=0.75)
    img = bitmap.to_pil().convert("RGB")
    img.thumbnail((450, 640))
    canvas = Image.new("RGB", (470, 680), "white")
    canvas.paste(img, ((470 - img.width) // 2, 24))
    ImageDraw.Draw(canvas).text((12, 650), f"page {idx + 1}", fill="black")
    thumbs.append(canvas)

cols = 4
rows = (len(thumbs) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 470, rows * 680), "#d8d8d8")
for idx, img in enumerate(thumbs):
    sheet.paste(img, ((idx % cols) * 470, (idx // cols) * 680))
sheet.save(out / "GLIM1_총감사_contact_sheet.png")

print(f"pages={len(reader.pages)}")
print(out / "GLIM1_총감사_개정판_2026-08-18.txt")
print(out / "GLIM1_총감사_contact_sheet.png")
