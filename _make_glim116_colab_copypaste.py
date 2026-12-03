from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_116_XLSTM_2G_LOOK_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_113_MIXER_XLSTM_COLAB.py",
    "GLIM_116_XLSTM_2G_LOOK_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 116 — XLSTM 2G 보기. 문장 생성. 1.5 본선 아님.
# corpus2만 쓴다. 1G korean_corpus.txt 아님.
# 105/104/107 캐시 안 덮음.
# 결과: /content/drive/MyDrive/GLIM116/
# 끊기면 같은 셀에 --resume 말고, 아래 재개 한 줄 참고.
# ============================================================================
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass

import base64, os, sys, subprocess
from pathlib import Path

subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'xlstm==2.0.5'])
print('[pip] xlstm==2.0.5')

FILES = {
'''

footer = r'''
}

os.chdir('/content')
for name, b64 in FILES.items():
    Path(name).write_bytes(base64.b64decode(b64))
    print('[풀음]', name, Path(name).stat().st_size)

corpus2 = Path('/content/drive/MyDrive/korean_corpus2.txt')
if not corpus2.exists():
    raise FileNotFoundError('korean_corpus2.txt 없음. 1G로 대신하지 마.')
os.environ['GLIM_CORPUS'] = str(corpus2)
os.environ['GLIM_116_CACHE'] = '/content/drive/MyDrive/GLIM116'
Path('/content/drive/MyDrive/GLIM116').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_116_XLSTM_2G_LOOK_COLAB.py']
ckpt = Path('/content/drive/MyDrive/GLIM116/glim_116_xlstm_2g.pt')
import GLIM_116_XLSTM_2G_LOOK_COLAB as g116
g116.결과경로 = Path('/content/drive/MyDrive/GLIM116/glim_116_xlstm_2g_look_results.json')
g116.main(['--resume'] if ckpt.exists() else [])
print('[저장]', g116.결과경로)
from google.colab import files
files.download(str(g116.결과경로))
print('[다운]', g116.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
