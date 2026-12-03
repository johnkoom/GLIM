from pathlib import Path
p = Path("/content/drive/MyDrive/GLIM103/GLIM103_RUN.log")
print(p.read_text(encoding="utf-8", errors="replace")[-1400:] if p.exists() else "no log yet")
