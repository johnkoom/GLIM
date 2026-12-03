import gc
import importlib
import os
import sys

import torch

sys.path.insert(0, "/content")
os.chdir("/content")
os.environ["GLIM_CACHE"] = "/content/glim_105_corpus_cache_50m.npz"
os.environ["GLIM122_RESULT"] = "/content/glim_122_xlstm_width_50m_results.json"

gc.collect()
torch.cuda.empty_cache()

import GLIM_122_XLSTM_WIDTH_50M_COLAB as glim122

importlib.invalidate_caches()
glim122 = importlib.reload(glim122)
glim122.main(["--log-every", "200"])
