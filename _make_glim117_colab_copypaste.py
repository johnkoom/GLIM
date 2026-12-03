from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM_117_XLSTM_AREM_COLAB_한셀_복붙.py"
FILES = (
    "GLIM_61_DECAY_REPARAM_AB_LOCAL.py",
    "GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py",
    "GLIM_113_MIXER_XLSTM_COLAB.py",
    "GLIM_117_XLSTM_AREM_COLAB.py",
)

payloads = {
    name: base64.b64encode((ROOT / name).read_bytes()).decode("ascii")
    for name in FILES
}

header = r'''# ============================================================================
# GLIM 117 - one-cell Colab run. No checkpoint dependency.
# GLIM58 -> xLSTM mLSTM -> exact memory -> AREM log fusion.
# 50M from scratch; compare xLSTM / linear memory / xLSTM+AREM.
# Corpus: /content/drive/MyDrive/korean_corpus.txt
# Result: /content/drive/MyDrive/GLIM117/glim_117_xlstm_arem_results.json
# No checkpoint is loaded or written.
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
    print('[unpack]', name, Path(name).stat().st_size)

corpus = Path('/content/drive/MyDrive/korean_corpus.txt')
if not corpus.exists():
    raise FileNotFoundError('korean_corpus.txt not found')
out_dir = Path('/content/drive/MyDrive/GLIM117')
out_dir.mkdir(parents=True, exist_ok=True)
os.environ['GLIM_CORPUS'] = str(corpus)
cache105 = Path('/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz')
os.environ['GLIM_CACHE'] = str(cache105 if cache105.exists() else out_dir / 'glim_117_corpus_cache_50m.npz')

sys.argv = ['GLIM_117_XLSTM_AREM_COLAB.py']
import GLIM_117_XLSTM_AREM_COLAB as g117
g117.RESULT_PATH = out_dir / 'glim_117_xlstm_arem_results.json'
g117.main([])
print('[saved]', g117.RESULT_PATH)
from google.colab import files
files.download(str(g117.RESULT_PATH))
print('[download]', g117.RESULT_PATH)
'''

body = "\n".join(f"    {name!r}: {payloads[name]!r}," for name in FILES)
OUTPUT.write_text(header + body + footer, encoding="utf-8", newline="\n")
print(OUTPUT)
print(f"bytes={OUTPUT.stat().st_size}")
