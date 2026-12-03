# ============================================================================
# GLIM 113 — json 다운로드 셀. 학습 셀이 끝난 뒤에 따로 실행.
# ============================================================================
from google.colab import files
from pathlib import Path

for p in (
    Path("/content/drive/MyDrive/GLIM113/glim_113_mixer_xlstm_results.json"),
    Path("/content/glim_113_mixer_xlstm_results.json"),
):
    if p.exists():
        files.download(str(p))
        print("[다운]", p)
        break
else:
    raise FileNotFoundError("glim_113_mixer_xlstm_results.json 아직 없음. 학습 셀 끝날 때까지 기다려")
