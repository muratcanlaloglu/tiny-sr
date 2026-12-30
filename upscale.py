import argparse
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
from bytesr import sr

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--views", type=int, default=8, choices=[1, 4, 8])
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists")
    with Image.open(args.input) as im:
        a = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    Image.fromarray(sr(a, args.views)).save(args.output)
