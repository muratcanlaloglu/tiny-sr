import csv, sys, time, importlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
from resize import cubic


def luminance(a):
    return (a[4:-4, 4:-4] @ np.array([65.481, 128.553, 24.966])) / 255 + 16


def metrics(y, z):
    def blur(a):
        return gaussian_filter(a, 1.5, truncate=3.333333)[5:-5, 5:-5]

    a, b = blur(y), blur(z)
    v = blur(y * y) - a * a + blur(z * z) - b * b
    s = (
        (2 * a * b + 6.5025)
        * (2 * (blur(y * z) - a * b) + 58.5225)
        / ((a * a + b * b + 6.5025) * (v + 58.5225))
    )
    return -10 * np.log10(np.mean(((y - z) / 255) ** 2)), s.mean()


def evaluate(p):
    y = np.asarray(Image.open(p).convert("RGB"))
    x = np.asarray(Image.open(str(p).replace("_HR.png", "_LR.png")).convert("RGB"))
    assert y.shape[:2] == tuple(4 * i for i in x.shape[:2])
    ref = luminance(y)
    num = int(p.name[4:7]) * (-1 if p.parents[1].name == "Set14" else 1)
    rows = []
    for name in sys.argv[3:] or ["bicubic", "lanczos", "bytesr"]:
        start = time.perf_counter()
        if name == "bicubic":
            out = cubic(x, 4)
        elif name == "lanczos":
            out = np.asarray(
                Image.fromarray(x).resize(y.shape[1::-1], Image.Resampling.LANCZOS)
            )
        else:
            out = importlib.import_module(name).sr(x)
        elapsed = time.perf_counter() - start
        assert out.shape == y.shape and out.dtype == np.uint8
        if (
            num in [81, -11, 34, 43, 67, 100, 62, 24, 46, 41, -14, -1, -7]
            and name != "lanczos"
        ):
            Image.fromarray(out).save(
                f"{num}_{int(name == 'bytesr')}.png", compress_level=1
            )
            Image.fromarray(y).save(f"{num}_2.png", compress_level=1)
        rows.append(
            [p.parents[1].name, p.stem, name, *metrics(ref, luminance(out)), elapsed]
        )
    return rows


if __name__ == "__main__":
    paths = sorted(
        p
        for p in Path(sys.argv[1]).glob("*/image_SRF_4/*_HR.png")
        if p.parents[1].name in ("Set14", "Urban100")
    )
    assert paths
    with (
        ProcessPoolExecutor(4) as pool,
        open(sys.argv[2] if len(sys.argv) > 2 else "results.csv", "w", newline="") as f,
    ):
        w = csv.writer(f)
        w.writerow(["set", "image", "method", "psnr_y", "ssim_y", "seconds"])
        for rows in pool.map(evaluate, paths):
            w.writerows(rows)
            f.flush()
