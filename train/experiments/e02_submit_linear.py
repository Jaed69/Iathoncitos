"""E02: fit the linear base on ALL training data and write a submission.

Run from the repository root: python -m train.experiments.e02_submit_linear
"""
from downscaling import data, linear, submit

LAGS5 = (2, 1, 0, -1, -2)


def main():
    d = data.load()
    st = d["static"]
    model = linear.fit_linear_base(
        data.windows(d["Xtr"], d["ttr"], LAGS5), data.interp(d["Xtr"], st), d["Ytr"], d["ttr"], lam=1e4)
    pred = linear.predict_linear_base(
        model, data.windows(d["Xte"], d["tte"], LAGS5), data.interp(d["Xte"], st), d["tte"])
    sub = submit.write_submission(pred, d["tte"], "submissions/linear_base.csv")
    print(sub.shape, sub.describe().loc[["mean", "min", "max"]].round(2))


if __name__ == "__main__":
    main()
