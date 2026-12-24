"""Load the PetFinder adoption data, or make SYNTHETIC rows with the same columns for development."""
import os
import numpy as np
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "train.csv")
CLASS_DAYS = np.array([0.0, 4.0, 19.0, 60.0, 120.0])  # midpoints of the documented classes; class 4 ("no adoption after 100 days") is set to 120
FEATURES = ["is_cat", "age", "log_age", "gender", "size", "fur", "vaccinated", "dewormed", "sterilized", "health",
            "quantity", "fee", "videos", "photos", "words", "has_name", "mixed", "breed_freq", "n_colors"]


def load(kind):
    if kind == "real":
        if not os.path.exists(RAW):
            raise SystemExit("data/raw/train.csv is missing: join the competition, accept its rules, then download the data")
        return pd.read_csv(RAW)
    return synthetic()


def synthetic(n=6000, seed=0):
    """Invented rows. Effects are guesses for testing the code; they say nothing about real animals."""
    r = np.random.default_rng(seed)
    n_resc = n // 4
    resc = r.integers(0, n_resc, n)
    resc_eff = r.normal(0, 0.5, n_resc)
    age = np.minimum(r.geometric(0.09, n), 200)
    d = pd.DataFrame({
        "Type": r.choice([1, 2], n, p=[0.54, 0.46]), "Name": np.where(r.random(n) < 0.9, "Pet", None), "Age": age,
        "Breed1": r.choice([307, 266, 265, 299, 218, 141, 20], n, p=[.4, .24, .1, .1, .06, .05, .05]),
        "Breed2": r.choice([0, 307, 266], n, p=[.72, .2, .08]), "Gender": r.choice([1, 2, 3], n, p=[.37, .48, .15]),
        "Color1": r.integers(1, 8, n), "Color2": r.integers(0, 8, n), "Color3": r.choice([0, 7], n, p=[.7, .3]),
        "MaturitySize": r.choice([1, 2, 3, 4], n, p=[.22, .69, .085, .005]), "FurLength": r.choice([1, 2, 3], n, p=[.58, .36, .06]),
        "Vaccinated": r.choice([1, 2, 3], n, p=[.39, .48, .13]), "Dewormed": r.choice([1, 2, 3], n, p=[.56, .32, .12]),
        "Sterilized": r.choice([1, 2, 3], n, p=[.21, .67, .12]), "Health": r.choice([1, 2, 3], n, p=[.965, .032, .003]),
        "Quantity": np.minimum(r.geometric(.72, n), 20), "Fee": np.where(r.random(n) < .84, 0, r.integers(1, 40, n) * 10),
        "VideoAmt": r.binomial(2, .03, n), "PhotoAmt": np.minimum(r.poisson(3.6, n), 30),
        "RescuerID": [f"r{i}" for i in resc], "PetID": [f"p{i}" for i in range(n)]})
    d["Description"] = [" ".join(["word"] * int(k)) for k in np.minimum(r.lognormal(3.7, .8, n), 600)]
    z = (0.28 * np.log1p(age) - 0.35 * (d.Type == 2) - 0.07 * np.minimum(d.PhotoAmt, 8) + 0.2 * (d.Quantity > 1)
         - 0.25 * (d.Breed1 != 307) + 0.12 * (d.MaturitySize - 2) - 0.2 * (d.FurLength - 1) + resc_eff[resc] + r.logistic(0, .75, n))
    d["AdoptionSpeed"] = np.digitize(z, np.quantile(z, [.027, .233, .503, .72]))
    return d


def breed_table(df):
    return (np.log1p(df["Breed1"].value_counts())).round(4).to_dict()


def featurize(df, breeds):
    f = pd.DataFrame(index=df.index)
    f["is_cat"] = (df.Type == 2).astype(int)
    f["age"] = df.Age.clip(0, 255)
    f["log_age"] = np.log1p(f["age"])
    f["gender"], f["size"], f["fur"] = df.Gender, df.MaturitySize, df.FurLength
    f["vaccinated"], f["dewormed"], f["sterilized"], f["health"] = df.Vaccinated, df.Dewormed, df.Sterilized, df.Health
    f["quantity"], f["fee"], f["videos"], f["photos"] = df.Quantity, df.Fee, df.VideoAmt, df.PhotoAmt
    f["words"] = df.Description.fillna("").str.split().str.len().clip(0, 600)
    f["has_name"] = df.Name.notna().astype(int)
    f["mixed"] = ((df.Breed1 == 307) | (df.Breed2 != 0)).astype(int)
    f["breed_freq"] = df.Breed1.map(breeds).fillna(0.0)
    f["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    return f[FEATURES].astype(float)
