from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_108_CLAIM_OOV_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_108_CLAIM_OOV_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 108 CLAIM — 코랩 한 셀. 미등록 음절 Linear(58,d) vs 룩업.
# 본체 B RWKV. 어텐션 아님. v44/v45 재탕 아님.
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt
# 105 캐시 있으면 재사용.
# 결과: /content/drive/MyDrive/GLIM108/glim_108_claim_results.json
# lookup / glim / shuffle 세 칸. 대략 한 시간.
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
Path('/content/drive/MyDrive/GLIM108').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_108_CLAIM_OOV_COLAB.py']
import GLIM_108_CLAIM_OOV_COLAB as g108
g108.결과경로 = Path('/content/drive/MyDrive/GLIM108/glim_108_claim_results.json')
g108.main([])
print('[저장]', g108.결과경로)
from google.colab import files
files.download(str(g108.결과경로))
print('[다운]', g108.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
