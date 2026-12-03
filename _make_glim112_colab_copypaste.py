from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_112_HGRN512_SLOPE_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_111_MIXER_HGRN_COLAB.py",
    "GLIM_112_HGRN512_SLOPE_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 112 기울기 — 코랩 한 셀. 승자 HGRN, SEQ 512, 50/100/200M.
# 111 PASS 뒤. 107 B T512 어림 FAIL(−0.115)이랑 같은 세 점.
# 400M 안 넣음. 3점 PASS 뒤에만 400M.
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt  (1G. 2G corpus2 아님)
# 107 400M 캐시 있으면 읽기만. 50M·450M 캐시 안 덮음.
# 결과: /content/drive/MyDrive/GLIM112/glim_112_hgrn512_slope_results.json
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
cache107 = Path('/content/drive/MyDrive/GLIM107/glim_107_corpus_cache_400m.npz')
if cache107.exists():
    os.environ['GLIM_CACHE'] = str(cache107)
    print('[캐시] 107 400M 재사용. 안 덮음.')
Path('/content/drive/MyDrive/GLIM112').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_112_HGRN512_SLOPE_COLAB.py']
import GLIM_112_HGRN512_SLOPE_COLAB as g112
g112.결과경로 = Path('/content/drive/MyDrive/GLIM112/glim_112_hgrn512_slope_results.json')
g112.main([])
print('[저장]', g112.결과경로)
from google.colab import files
files.download(str(g112.결과경로))
print('[다운]', g112.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
