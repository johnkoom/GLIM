from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_110_WINNER_EVAL_TRAIN_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_109_MIXER_HAWK_COLAB.py",
    "GLIM_111_MIXER_HGRN_COLAB.py",
    "GLIM_110_WINNER_EVAL_TRAIN_COLAB.py",
)

payloads = {name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii") for name in FILES}

header = r'''# ============================================================================
# GLIM 110 — 112 기울기 뒤에만. 승자 한 몸 + 계기판.
# 지금 112가 비었으면 이 셀 붙이지 마. auto는 111 HGRN.
# 100스텝: BPC/PPL/top-k/rare/unk/context/회수/클로즈
# 1000스텝: 문장 프롬프트 생성
# 결과: /content/drive/MyDrive/GLIM110/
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
os.environ['GLIM109_JSON'] = '/content/drive/MyDrive/GLIM109/glim_109_mixer_hawk_results.json'
os.environ['GLIM111_JSON'] = '/content/drive/MyDrive/GLIM111/glim_111_mixer_hgrn_results.json'
cache105 = Path('/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz')
if cache105.exists():
    os.environ['GLIM_CACHE'] = str(cache105)
Path('/content/drive/MyDrive/GLIM110').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_110_WINNER_EVAL_TRAIN_COLAB.py']
import GLIM_110_WINNER_EVAL_TRAIN_COLAB as g110
g110.결과경로 = Path('/content/drive/MyDrive/GLIM110/glim_110_winner_eval_results.json')
g110.로그경로 = Path('/content/drive/MyDrive/GLIM110/glim_110_dashboard.jsonl')
g110.main(['--body', 'auto'])
print('[저장]', g110.결과경로)
from google.colab import files
files.download(str(g110.결과경로))
print('[다운]', g110.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
