# Black & White Image Colorization

A convolutional encoder-decoder that predicts color for grayscale images, trained on the COCO 2017 dataset in the CIE Lab color space.

## Overview

The model takes a grayscale image (the L / lightness channel) and predicts the two color channels (a, b) in Lab space, which are then recombined with the input L channel and converted back to RGB. Performance is benchmarked against a naive zero-color (grayscale) baseline using PSNR, SSIM, and MSE.

## Dataset

- **Source:** [COCO 2017 dataset](https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset) (via `kagglehub`)
- 8,000 training images sampled from `train2017`, resized to 128×128
- 90/10 train/test split (7,200 train / 800 test)

## Approach

1. **Color space:** Images converted from RGB to Lab. The L channel (lightness) is used as model input; the a/b channels (color) are the prediction targets, normalized to [-1, 1] and [0, 1] ranges respectively.
2. **Model architecture:** A compact encoder-decoder CNN — three convolutional downsampling blocks (64 → 128 → 256 filters) followed by two upsampling blocks back to full resolution, with a final `tanh`-activated Conv2D layer outputting the two-channel color prediction.
3. **Training:** Mixed-precision (`mixed_float16`) training with the Adam optimizer and MSE loss.
4. **Evaluation:** Predicted ab channels are recombined with ground-truth L to reconstruct RGB, then compared against true images using PSNR and SSIM. A zero-color baseline (grayscale passed through unchanged) is computed for comparison.

## Results

| Metric              | Model   | Baseline (0-color) |
|----------------------|---------|----------------------|
| MSE (ab channels)    | 0.01125 | 0.01453              |
| PSNR mean (dB)       | 23.121  | 24.991               |
| PSNR std             | 3.541   | 13.613               |
| SSIM mean            | 0.897   | 0.915                |
| SSIM std             | 0.059   | 0.066                |

**Efficiency**

| Metric                        | Value            |
|---------------------------------|------------------|
| Model size on disk              | 14.17 MB         |
| Batch inference throughput      | 265.94 images/sec (batch size 128, Tesla P100) |

**Note:** on this run, the model's mean PSNR/SSIM came in slightly below the naive zero-color baseline, though with a much lower and more consistent PSNR variance (std 3.54 vs 13.61) — the baseline's high variance comes from getting lucky on already-low-saturation images. This suggests the model produces more consistent (if occasionally muted) colorization rather than uniformly outperforming the baseline on these pixel-level metrics; perceptual quality wasn't separately evaluated.

## Tech Stack

Python · TensorFlow / Keras · scikit-image (Lab conversion, PSNR/SSIM) · OpenCV · NumPy · kagglehub

## Project Structure

```
.
├── image_colorization.ipynb   # Data pipeline, model, training, evaluation
└── README.md
```

## Running the Notebook

```bash
pip install tensorflow opencv-python scikit-image matplotlib scikit-learn kagglehub
```

The notebook downloads the COCO 2017 dataset automatically via `kagglehub` on first run. GPU is recommended (the notebook uses mixed-precision training and was benchmarked on a Tesla P100).
