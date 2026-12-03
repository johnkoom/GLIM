from pathlib import Path
import os

root = Path("/content/drive/MyDrive/GLIM102")
pid_file = root / "GLIM102_PID.txt"
pid = int(pid_file.read_text()) if pid_file.exists() else -1
alive = pid > 0 and Path(f"/proc/{pid}").exists()
log = root / "GLIM102_RUN.log"
lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:] if log.exists() else []
print({"pid": pid, "alive": alive, "files": sorted(p.name for p in root.glob("*"))})
print("\n".join(lines))
