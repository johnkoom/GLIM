from pathlib import Path
import runpy
import sys


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


out = Path("/content/drive/MyDrive/GLIM102")
out.mkdir(parents=True, exist_ok=True)
log = (out / "GLIM102_RUN.log").open("a", encoding="utf-8", buffering=1)
print("\n[RESTART] foreground CLI run", file=log, flush=True)
sys.stdout = Tee(sys.stdout, log)
sys.stderr = Tee(sys.stderr, log)
sys.argv = [
    "/content/GLIM_102_RWKV_SCALE_2G_COLAB.py",
    "--corpus", "/content/drive/MyDrive/korean_corpus2.txt",
    "--checkpoint", "/content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1.pt",
    "--output-dir", "/content/drive/MyDrive/GLIM102",
    "--hours", "3",
]
runpy.run_path(sys.argv[0], run_name="__main__")
