from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_107_B512_SLOPE_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_107_B512_SLOPE_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 107 기울기 — 코랩 한 셀. 본체 B, SEQ 512, 50/100/200/400M.
# 99 PASS 뒤. 기존 105/106 커브 파일 아님. 50M·450M 캐시 안 덮음.
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt  (1G. 2G corpus2 아님)
# 결과: /content/drive/MyDrive/GLIM107/glim_107_b512_slope_results.json
# 400M만 재시도 (~4시간). 50/100/200은 다시 안 돌림.
# 노트북 [결과]에 50M·100M BPC 있으면 inject에 추가.
# 런타임 유지. 3060 금지.
# ============================================================================
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass

import base64, os, sys
from pathlib import Path

FILES = {
'''

footer = r'''
}

os.chdir('/content')
for name, b64 in FILES.items():
    Path(name).write_bytes(base64.b64decode(b64))
    print('[풀음]', name, Path(name).stat().st_size)

os.environ['GLIM_CORPUS'] = '/content/drive/MyDrive/korean_corpus.txt'
Path('/content/drive/MyDrive/GLIM107').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_107_B512_SLOPE_COLAB.py']
import GLIM_107_B512_SLOPE_COLAB as g107
g107.결과경로 = Path('/content/drive/MyDrive/GLIM107/glim_107_b512_slope_results.json')
g107.캐시경로 = Path('/content/drive/MyDrive/GLIM107/glim_107_corpus_cache_400m.npz')
g107.main(['--only', '400M', '--inject-bpc', '200=2.8636'])
print('[저장]', g107.결과경로)
from google.colab import files
files.download(str(g107.결과경로))
print('[다운]', g107.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
