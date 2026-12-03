from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_120_XLSTM_2G_12L_LOOK_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_113_MIXER_XLSTM_COLAB.py",
    "GLIM_120_XLSTM_2G_12L_LOOK_COLAB.py",
)

payloads = {
    name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii")
    for name in FILES
}

header = r'''# ============================================================================
# GLIM 120 — XLSTM 2G 12층 보기. 한 칸만. [코드판] 120_2G12_LS0_V1
# 116 시험지: corpus2, 마지막 2M, T512. 12층 ff4 ls=0 drop 0.1 heads8.
# 게이트 없음. 1.5 아님. 2.91이랑 나눗셈 하지 마. 116 6L 2.3961이 같은 시험 대조.
# 의미연결을 60처럼 만든다고 주장하지 마.
# 코퍼스: /content/drive/MyDrive/korean_corpus2.txt
# 116 토큰 캐시 읽기만. 116 ckpt 안 덮음. 105/104/107/119 안 덮음.
# 결과: /content/drive/MyDrive/GLIM120/
# 끊기면 런타임 유지한 채 이 셀 다시. ckpt 있으면 --resume.
# OOM이면 런타임 재시작 후 이 셀 안의 g61.BATCH_SIZE 를 16으로.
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
os.environ['GLIM_120_CACHE'] = '/content/drive/MyDrive/GLIM120'
os.environ['GLIM_116_CACHE'] = '/content/drive/MyDrive/GLIM116'
Path('/content/drive/MyDrive/GLIM120').mkdir(parents=True, exist_ok=True)

sys.argv = ['GLIM_120_XLSTM_2G_12L_LOOK_COLAB.py']
import importlib
for name in (
    'GLIM_120_XLSTM_2G_12L_LOOK_COLAB',
    'GLIM_113_MIXER_XLSTM_COLAB',
    'GLIM_62_PRESCRIPTION_TRACKS_LOCAL',
    'GLIM_61_DECAY_REPARAM_AB_LOCAL',
):
    sys.modules.pop(name, None)
import GLIM_120_XLSTM_2G_12L_LOOK_COLAB as g120
print('[코드판]', getattr(g120, '코드판', '없음'))
if getattr(g120, '코드판', '') != '120_2G12_LS0_V1':
    raise RuntimeError('옛 120 모듈이다. 런타임 재시작 후 이 한셀만 다시.')
g120.결과경로 = Path('/content/drive/MyDrive/GLIM120/glim_120_xlstm_2g_12l_look_results.json')
ckpt = Path('/content/drive/MyDrive/GLIM120/glim_120_xlstm_2g_12l.pt')
g120.main(['--resume'] if ckpt.exists() else [])
print('[저장]', g120.결과경로)
print('[ckpt]', ckpt)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
