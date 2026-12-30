# 4× super-resolution in 13,811 bytes

A small neural network predicts a 4×4 output block from a 5×5 input neighborhood. The complete inference code and quantized parameters fit in **13,811 bytes**. It runs on CPU with NumPy and SciPy.

## Try it

Use Python 3.12 and run from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test.py
python upscale.py input.jpg output.png
```

The output is four times wider and four times taller. The CLI converts the input to RGB and discards alpha and metadata. Use `--views 1` for a faster single pass. The default is eight views. For small matrix products, setting `OPENBLAS_NUM_THREADS=1` can reduce overhead.

## What fits in the budget?

| File | Bytes | Contents |
| --- | ---: | --- |
| pro.bin | 11,040 | 11,024 signed 8-bit parameters and four float32 scales |
| bytesr.py | 2,000 | Patch extraction, network, symmetry averaging, back-projection |
| resize.py | 771 | Cubic resampling |
| **Total** | **13,811** | **Inference source and weights** |

Verify with `wc -c bytesr.py resize.py pro.bin`. This measures file size. The Python runtime, dependencies, image I/O, training and evaluation scripts are excluded. Runtime memory is larger.

## How it works

1. Extract a 5×5 patch per channel, subtract its center and normalize with local contrast.
2. Map 25 values through three 64-unit hidden layers with leaky ReLU to 16 residuals. Inference uses float32 after unpacking the weights.
3. Undo each rotation or reflection, average eight predictions and add the center value back.
4. Assemble the 4×4 blocks. Downsample the result and use the remaining error for one back-projection step.

Fine repeating patterns can alias. Predicted details are estimates and may differ from the original scene.

## Results

The model beat bicubic on both PSNR-Y and SSIM-Y for all 114 tested image pairs. Each image has equal weight.

| Dataset | Bicubic PSNR | Model PSNR | Gain | Bicubic SSIM | Model SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Set14 | 26.09 | 27.53 | +1.44 dB | 0.7049 | 0.7551 |
| Urban100 | 23.14 | 24.42 | +1.28 dB | 0.6582 | 0.7232 |
| **Combined** | **23.50** | **24.80** | **+1.30 dB** | **0.6639** | **0.7271** |

[Per-image scores](results.csv) include a Pillow Lanczos baseline. Run `python stats.py` to recompute averages. The evaluation uses the supplied [SelfExSR](https://github.com/jbhuang0604/SelfExSR) 4× pairs, a four-pixel HR border crop, BT.601 limited-range luma, peak 255 and an 11×11 Gaussian SSIM window with sigma 1.5. Bicubic uses a Keys kernel with a = −0.5. Timings include parallel worker contention.

## Reproduce

Download [BSDS500](https://github.com/BIDS/BSDS500) for training and SelfExSR for evaluation. Datasets are external. Run training in a fresh checkout if you want to keep the published weights. Training overwrites pro.bin. Evaluation regenerates results.csv and selected PNG examples for the offline demo.

```sh
export OPENBLAS_NUM_THREADS=1
python train.py /path/to/BSDS500/data/images/train
python validate.py /path/to/BSDS500/data/images/val
python bench.py /path/to/SelfExSR/data
python stats.py
python demo.py
```

The published run used 200 training photos, 23 synthetic line drawings and 1,664,666 patches over 30,000 Adam updates. Validation compares zero to three back-projection steps on 25 grayscale crops. The first step gave most of the gain. Training results can vary slightly by numerical library and CPU.
