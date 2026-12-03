import os, signal, pathlib
p = pathlib.Path("/content/drive/MyDrive/GLIM103/GLIM103_PID.txt")
pid = int(p.read_text().strip())
try:
    os.killpg(os.getpgid(pid), signal.SIGKILL)
    print("killed", pid)
except Exception as e:
    try:
        os.kill(pid, signal.SIGKILL); print("killed(direct)", pid)
    except Exception as e2:
        print("already gone", e, e2)
