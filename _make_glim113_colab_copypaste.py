from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_113_MIXER_XLSTM_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_113_MIXER_XLSTM_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 113 믹서 — 코랩 한 셀. 58비트 유지. 본체 B RWKV vs xLSTM mLSTM.
# 112 HGRN 기울기 FAIL 뒤. HAWK/HGRN 재탕 아님. 어텐션 아님. sLSTM CUDA 아님.
# 파라미터 B보다 작으면 학습 전에 멈춤. mLSTM에 층별 4배 FFN을 얹음 (공식 블록은 FFN 없음).
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt
# 105 캐시 있으면 재사용. 50M·450M 캐시 안 덮음.
# 결과: /content/drive/MyDrive/GLIM113/glim_113_mixer_xlstm_results.json
# B 먼저, XLSTM 다음. 8천×2.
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

os.environ['GLIM_CORPUS'] = '/content/drive/MyDrive/korean_corpus.txt'
cache105 = Path('/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz')
if cache105.exists():
    os.environ['GLIM_CACHE'] = str(cache105)
Path('/content/drive/MyDrive/GLIM113').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_113_MIXER_XLSTM_COLAB.py']
import GLIM_113_MIXER_XLSTM_COLAB as g113
g113.결과경로 = Path('/content/drive/MyDrive/GLIM113/glim_113_mixer_xlstm_results.json')
g113.main([])
print('[저장]', g113.결과경로)
from google.colab import files
files.download(str(g113.결과경로))
print('[다운]', g113.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
