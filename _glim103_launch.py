import subprocess, sys
from pathlib import Path

out = Path("/content/drive/MyDrive/GLIM103")
out.mkdir(parents=True, exist_ok=True)
log = (out / "GLIM103_RUN.log").open("a", encoding="utf-8", buffering=1)
cmd = [
    sys.executable, "-u", "/content/GLIM_103_DECAY_RESIDUAL_2G_COLAB.py",
    "--corpus", "/content/drive/MyDrive/korean_corpus2.txt",
    "--checkpoint", "/content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1.pt",
    "--output-dir", str(out),
    "--hours", "3",
]
proc = subprocess.Popen(cmd, cwd="/content", stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
(out / "GLIM103_PID.txt").write_text(str(proc.pid), encoding="utf-8")
print({"pid": proc.pid, "log": str(out / "GLIM103_RUN.log")})
