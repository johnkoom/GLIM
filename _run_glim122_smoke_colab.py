import os
import sys
import importlib

sys.path.insert(0, "/content")
os.chdir("/content")
os.environ["GLIM_CACHE"] = "/content/glim_105_corpus_cache_50m.npz"
os.environ["GLIM122_RESULT"] = "/content/glim_122_smoke.json"

import GLIM_122_XLSTM_WIDTH_50M_COLAB as glim122

importlib.invalidate_caches()
glim122 = importlib.reload(glim122)
glim122.main(["--smoke"])
