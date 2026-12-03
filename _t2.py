import re
t = open("/content/drive/MyDrive/GLIM103/GLIM103_RUN.log", encoding="utf-8", errors="replace").read()
lines = [l for l in t.splitlines() if l.startswith("[TRAIN]")]
print("총", len(lines), "로그줄")
first_nan = next((i for i, l in enumerate(lines) if "A_CURRENT=nan" in l), None)
if first_nan is not None:
    lo = max(0, first_nan - 3)
    print("--- A팔 nan 최초 지점 전후 ---")
    for l in lines[lo:first_nan + 2]:
        print(l)
else:
    print("nan 없음")
