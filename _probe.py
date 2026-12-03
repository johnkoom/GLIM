import torch, os
print("GPU:", torch.cuda.get_device_name(0))
for p in ["/content/drive/MyDrive/korean_corpus2.txt",
          "/content/drive/MyDrive/GLIM50/glim_50_finite_role_replay_2g_ep1.pt"]:
    print(("OK " if os.path.exists(p) else "MISSING "), p)
