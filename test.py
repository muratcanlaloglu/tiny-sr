from bytesr import *


def check():
    for h, w in [(1, 1), (11, 3), (73, 91)]:
        for c in [0, 127, 255]:
            a = np.full((h, w, 3), c, dtype="B")
            out = sr(a)
            assert (
                out.shape == (h * 4, w * 4, 3)
                and out.dtype == a.dtype
                and (out == c).all()
            )
    x = np.random.default_rng(5).integers(0, 256, size=(39, 87, 3), dtype="B")
    y = sr(x)
    assert np.max(np.abs(sr(x[:, ::-1]).astype(float) - y[:, ::-1])) <= 2
    assert np.array_equal(y, sr(x))
    print("Checks passed")


if __name__ == "__main__":
    check()
