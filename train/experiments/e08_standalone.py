"""E08: stand-alone net (corrects the climatology) with hour 00 from the OLS, and its blend with the ridge.

Run: python -m train.experiments.e08_standalone
"""
from downscaling import data, pipeline

from . import cv


def main():
    d = data.load()
    for label, kw in [
        ("standalone w48 e20", dict(epochs=20)),
        ("standalone w32 e20 drop.2", dict(epochs=20, w=32, wc=32, drop=0.2)),
        ("standalone w48 e12", dict(epochs=12)),
    ]:
        cv.run(pipeline.Config(use_base=False, **kw), label, d, verbose=True)


if __name__ == "__main__":
    main()
