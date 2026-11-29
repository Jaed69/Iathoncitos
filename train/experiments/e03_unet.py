"""E03: residual U-Net over the linear base, first run on the three folds.

Run from the repository root: python -m train.experiments.e03_unet
"""
from downscaling import data, pipeline

from . import cv


def main():
    d = data.load()
    cv.run(pipeline.Config(), "unet residual (defaults)", d, verbose=True)


if __name__ == "__main__":
    main()
