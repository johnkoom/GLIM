from pathlib import Path
for p in [
    Path('/content/drive/MyDrive/korean_corpus.txt'),
    Path('/content/drive/MyDrive/korean_corpus2.txt'),
    Path('/content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1.pt'),
]:
    print(str(p), p.exists(), p.stat().st_size if p.exists() else None)
