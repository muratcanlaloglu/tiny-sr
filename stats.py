import csv, numpy as np
from collections import defaultdict

scores = defaultdict(dict)
for r in csv.DictReader(open("results.csv")):
    i = int(r["image"][4:7]) * (-1 if r["set"] == "Set14" else 1)
    scores[i][r["method"]] = np.array([float(r["psnr_y"]), float(r["ssim_y"])])
if __name__ == "__main__":
    assert len(scores) == 114
    for title, keys in [
        ("Set14", [i for i in scores if i < 0]),
        ("Urban100", [i for i in scores if i > 0]),
        ("All", list(scores)),
    ]:
        print(title, len(keys))
        for m in ["bicubic", "lanczos", "bytesr"]:
            a = np.array([scores[i][m] for i in keys])
            b = np.array([scores[i]["bicubic"] for i in keys])
            print(m, a.mean(0), (a - b).mean(0), (a > b).sum(0))
