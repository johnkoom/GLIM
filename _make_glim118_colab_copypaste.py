from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_118_RESIDUAL_LAMBDA_SLOPE_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_118_RESIDUAL_LAMBDA_SLOPE_COLAB.py",
)

payloads = {
    name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii")
    for name in FILES
}

header = r'''# ============================================================================
# GLIM 118 본선 — 코랩 한 셀. 잔차 λ(N), T256, 50/100/200/400M × B/R.
# 믹서 아님. AREM 아님. 116 보기 아님. 62 F 50M 재탕 아님.
# 코퍼스: /content/drive/MyDrive/korean_corpus.txt  (1G. corpus2 아님)
# 107 400M 캐시 있으면 읽기만. 50M·450M·116 캐시 안 덮음.
# 결과: /content/drive/MyDrive/GLIM118/glim_118_residual_lambda_slope_results.json
# 끊기면 같은 셀 다시. 끝난 칸은 json에서 건너뛴다.
# 400M는 1000스텝마다 glim_118_b400m_mid.pt 저장. 지뢰 배치는 건너뛰고 재개.
# 같은 커널에서 import가 옛 코드를 붙잡으면 15719에서 또 죽는다.
# 이 셀은 모듈을 지우고 다시 읽는다. [코드판] 118_MID_RESUME_V3 가 보여야 한다.
# 116이 도는 런타임에 붙이지 마.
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

corpus = Path('/content/drive/MyDrive/korean_corpus.txt')
if not corpus.exists():
    raise FileNotFoundError('korean_corpus.txt 없음. corpus2로 대신하지 마.')
os.environ['GLIM_CORPUS'] = str(corpus)

out_dir = Path('/content/drive/MyDrive/GLIM118')
out_dir.mkdir(parents=True, exist_ok=True)
os.environ['GLIM118_CKPT_DIR'] = str(out_dir)
cache107 = Path('/content/drive/MyDrive/GLIM107/glim_107_corpus_cache_400m.npz')
if cache107.exists():
    os.environ['GLIM_CACHE'] = str(cache107)
    print('[캐시] 107 400M 재사용. 안 덮음.')
else:
    os.environ['GLIM_CACHE'] = str(out_dir / 'glim_118_corpus_cache_400m.npz')
    print('[캐시] 118 400M 새로 만듦. 105/104 안 건드림.')

# B400M 끝. --only 가 있으면 이미 있는 칸도 다시 돈다. B400M으로 되돌리지 마.
ONLY = 'R400M'
run_args = ['--only', ONLY] if ONLY else []
sys.argv = ['GLIM_118_RESIDUAL_LAMBDA_SLOPE_COLAB.py', *run_args]
import importlib
for name in (
    'GLIM_118_RESIDUAL_LAMBDA_SLOPE_COLAB',
    'GLIM_62_PRESCRIPTION_TRACKS_LOCAL',
    'GLIM_61_DECAY_REPARAM_AB_LOCAL',
):
    sys.modules.pop(name, None)
import GLIM_118_RESIDUAL_LAMBDA_SLOPE_COLAB as g118
print('[코드판]', getattr(g118, '코드판', '없음'))
if getattr(g118, '코드판', '') != '118_MID_RESUME_V3':
    raise RuntimeError(
        '옛 118 모듈이 메모리에 남았다. 런타임 재시작(Ctrl+M .) 후 이 한셀만 다시 실행.'
    )
g118.결과경로 = out_dir / 'glim_118_residual_lambda_slope_results.json'
g118.main(run_args)
print('[저장]', g118.결과경로)
from google.colab import files
files.download(str(g118.결과경로))
print('[다운]', g118.결과경로)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
