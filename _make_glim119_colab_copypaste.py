from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_119_XLSTM_DEPTH_SCALE_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_113_MIXER_XLSTM_COLAB.py",
    "GLIM_119_XLSTM_DEPTH_SCALE_COLAB.py",
)

payloads = {
    name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii")
    for name in FILES
}

header = r'''# ============================================================================
# GLIM 119d — 한 칸만. 6층 ff4, 라벨스무딩 0. 8,138스텝.
# 12층 LS0 PASS(+0.1137). 이번엔 6층에도 그 세금이 있는지.
# XL12LS0 3.1301 봉인. 12층 다시 안 돌림. [코드판] 119_XL6LS0_V4
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt
# 105 50M 캐시 읽기만. 104/107/116/118 안 덮음.
# 결과: /content/drive/MyDrive/GLIM119/glim_119_xlstm_depth_scale_results.json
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

corpus = Path('/content/drive/MyDrive/korean_corpus.txt')
if not corpus.exists():
    raise FileNotFoundError('korean_corpus.txt 없음. corpus2로 대신하지 마.')
os.environ['GLIM_CORPUS'] = str(corpus)

out_dir = Path('/content/drive/MyDrive/GLIM119')
out_dir.mkdir(parents=True, exist_ok=True)
cache105 = Path('/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz')
if cache105.exists():
    os.environ['GLIM_CACHE'] = str(cache105)
    print('[캐시] 105 50M 재사용. 안 덮음.')
else:
    os.environ['GLIM_CACHE'] = str(out_dir / 'glim_119_corpus_cache_50m.npz')
    print('[캐시] 119 50M 새로 만듦. 105/104/107 안 건드림.')

sys.argv = ['GLIM_119_XLSTM_DEPTH_SCALE_COLAB.py']
import importlib
for name in (
    'GLIM_119_XLSTM_DEPTH_SCALE_COLAB',
    'GLIM_113_MIXER_XLSTM_COLAB',
    'GLIM_62_PRESCRIPTION_TRACKS_LOCAL',
    'GLIM_61_DECAY_REPARAM_AB_LOCAL',
):
    sys.modules.pop(name, None)
import GLIM_119_XLSTM_DEPTH_SCALE_COLAB as g119
print('[코드판]', getattr(g119, '코드판', '없음'))
if getattr(g119, '코드판', '') != '119_XL6LS0_V4':
    raise RuntimeError('옛 119 모듈이다. 런타임 재시작 후 이 한셀만 다시.')
g119.결과경로 = out_dir / 'glim_119_xlstm_depth_scale_results.json'
g119.main([])
print('[저장]', g119.결과경로)
from google.colab import files
files.download(str(g119.결과경로))
print('[다운]', g119.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
