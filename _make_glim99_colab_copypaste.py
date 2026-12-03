from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_99_T256_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_99_T256_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 99 T256 — 코랩 한 셀 복붙. 본체 B, SEQ 256 vs 512, 50M.
# 드라이브 마운트 후 이 셀만 실행. 파일 따로 안 올려도 됨.
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt
# 105 캐시 있으면 재사용: /content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz
# 결과: /content/drive/MyDrive/GLIM99/glim_99_t256_results.json
# 3060 금지. 105 PASS 뒤. 옛 M2RNN 99 아님.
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
cache105 = Path('/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz')
if cache105.exists():
    os.environ['GLIM_CACHE'] = str(cache105)
Path('/content/drive/MyDrive/GLIM99').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_99_T256_COLAB.py']
import GLIM_99_T256_COLAB as g99
g99.결과경로 = Path('/content/drive/MyDrive/GLIM99/glim_99_t256_results.json')
g99.main([])
print('[저장]', g99.결과경로)
from google.colab import files
files.download(str(g99.결과경로))
print('[다운]', g99.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
