import numpy as np, sys, time
from PIL import Image, ImageDraw
from pathlib import Path
from resize import cubic

rng = np.random.default_rng(46)


def extract(im):
    y = np.asarray(im.convert("L"), dtype="f")
    y = y[: len(y) // 4 * 4, : y.shape[1] // 4 * 4]
    x = cubic(y, 0.25).astype("f")
    a = np.lib.stride_tricks.sliding_window_view(x, (5, 5)).reshape(-1, 25)
    b = y.reshape(len(x), 4, -1, 4).transpose(0, 2, 1, 3)[2:-2, 2:-2].reshape(-1, 16)
    s = (a.reshape(-1, 5, 5)[:, 1:4, 1:4].var((1, 2), keepdims=False) + 16) ** 0.5
    j = np.flatnonzero(s > 4.3)
    return np.c_[
        ((a - a[:, 12:13]) / s[:, None]).clip(-4, 4), (b - a[:, 12:13]) / s[:, None]
    ][j]


def synthetic():
    im = Image.new("L", (384, 384), int(rng.integers(256)))
    d = ImageDraw.Draw(im)
    for _ in range(45):
        d.line(
            tuple(map(int, rng.integers(384, size=4))),
            int(rng.integers(256)),
            int(rng.integers(2, 20)),
        )
    return im


def pack(ws, name):
    with open(name, "wb") as f:
        for w in ws:
            scale = np.float32(abs(w).max() / 127)
            f.write(scale.astype("<f4").tobytes())
            f.write(np.rint(w / scale).astype("i1").tobytes())


def train():
    files = sorted(Path(sys.argv[1]).glob("*.jpg"))
    assert len(files) == 200
    data = np.vstack(
        [extract(Image.open(p)) for p in files]
        + [extract(synthetic()) for _ in range(23)]
    )
    print(data.shape)
    dims = [25, 64, 64, 64, 16]
    ws = [
        rng.normal(0, (1.5 / i) ** 0.5, (i + 1, j)).astype("f")
        for i, j in zip(dims, dims[1:])
    ]
    for w in ws:
        w[-1] = 0
    m = [np.zeros_like(w) for w in ws]
    v = [w.copy() for w in m]
    ema = [w.copy() for w in ws]
    hist = []
    start = time.time()
    for step in range(30000):
        lr = 0.0018 * (0.07 + 0.93 * (0.5 + 0.5 * np.cos(np.pi * step / 30000)))
        batch = data[rng.integers(len(data), size=384)]
        x, y = batch[:, :25], batch[:, 25:]

        def aug(z, n):
            a = z.reshape(-1, n, n)
            if step & 1:
                a = a[:, ::-1]
            if step & 2:
                a = a[:, :, ::-1]
            if step & 4:
                a = a.transpose(0, 2, 1)
            return a.reshape(-1, n * n)

        x, y = aug(x, 5), aug(y, 4)
        if step & 8:
            x, y = -x, -y
        inputs = []
        for i, w in enumerate(ws):
            inputs.append(np.column_stack((x, np.ones(len(x), "f"))))
            x = inputs[-1] @ w
            if i < 3:
                x = np.maximum(x, 0.1 * x)
        e = x - y
        hist.append(np.mean(abs(e)))
        g = e / np.sqrt(e * e + 0.012) + 0.12 * e
        for i in reversed(range(4)):
            dw = inputs[i].T @ g / len(x)
            if i:
                g = g @ ws[i][:-1].T
                g[inputs[i][:, :-1] < 0] *= 0.1
            m[i] = 0.9 * m[i] + 0.1 * dw
            v[i] = 0.999 * v[i] + 0.001 * dw**2
            ws[i] -= lr * m[i] / (np.sqrt(v[i]) + 1e-7)
            ema[i] += 0.012 * (ws[i] - ema[i])
        if (step + 1) % 1000 == 0:
            print(step + 1, np.mean(hist[-1000:]), time.time() - start)
            pack(ema, "pro.bin")


if __name__ == "__main__":
    train()
