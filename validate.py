from bytesr import *
from resize import cubic
from PIL import Image
from scipy.ndimage import gaussian_filter
import sys


def score(y, z):
    return -10 * np.log10(np.mean(((z.astype(float) - y)[4:-4, 4:-4] / 255) ** 2))


def run(p):
    y = np.array(Image.open(p).convert("L"))[:320, :320]
    x = cubic(y, 0.25)
    z = raw(np.repeat(x[..., None], 3, axis=2))[:, :, 0]
    scores = [score(y, z)]
    for i in range(3):
        r = x.astype("f") - cubic(z, 0.25)
        z = (
            (z + 1.25 * (cubic((r + 128).clip(0, 255), 4).astype("f") - 128))
            .round()
            .clip(0, 255)
        )
        scores.append(score(y, z))
    return scores


if __name__ == "__main__":
    print(
        np.mean([run(p) for p in sorted(Path(sys.argv[1]).glob("*.jpg"))[:25]], axis=0)
    )
