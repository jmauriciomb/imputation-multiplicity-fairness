"""Dataset loaders for the imputation-multiplicity study.

Every loader returns (X, y, A):
    X      pd.DataFrame, numeric (float), NaN where values are missing.
           Sensitive attributes sex and race are NOT in X (they go in A).
           Age stays in X because it is a strong predictor in both datasets.
    y      pd.Series of 0/1.
    A      pd.DataFrame with the sensitive attributes: sex, race, age_group.
           Never missing (rows with a missing sensitive attribute are dropped).

Raw downloads and the processed table are cached in data/raw/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


# ---------------------------------------------------------------- SUPPORT2 --
# Dropped on purpose: outcomes and variables measured after admission or
# derived from the outcome (leakage), plus duplicates of other columns.
SUPPORT2_DROP = [
    "id", "death", "hospdead", "sfdm2", "slos", "d_time", "hday",
    "charges", "totcst", "totmcst", "avtisst",          # costs / resource use
    "sps", "aps", "surv2m", "surv6m", "prg2m", "prg6m",  # model-based scores
    "dnr", "dnrday",                                     # do-not-resuscitate
    "dzclass",                                           # coarser dzgroup
    "adlsc",                                             # already imputed adls
]
SUPPORT2_INCOME = {"under $11k": 0, "$11-$25k": 1, "$25-$50k": 2, ">$50k": 3}
SUPPORT2_CA = {"no": 0, "yes": 1, "metastatic": 2}
SUPPORT2_AGE_BINS = ([0, 50, 65, 80, np.inf], ["<50", "50-64", "65-79", "80+"])


def _age_group(age, bins_labels):
    bins, labels = bins_labels
    return pd.cut(age, bins=bins, labels=labels, right=False).astype(str)


def load_support2():
    """SUPPORT2 (UCI id 880). Target: hospdead (death in hospital)."""
    cache = RAW_DIR / "support2.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=880)
        df = pd.concat([d.data.features, d.data.targets], axis=1)
        df = df.loc[:, ~df.columns.duplicated()]
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    df = df.rename(columns=lambda c: c.replace(".", "_"))

    df = df.dropna(subset=["sex", "race", "age", "hospdead"]).reset_index(drop=True)

    A = pd.DataFrame({
        "sex": df["sex"].astype(str),
        "race": np.where(df["race"] == "white", "white", "non-white"),
        "age_group": _age_group(df["age"], SUPPORT2_AGE_BINS),
    })
    y = df["hospdead"].astype(int).rename("y")

    X = df.drop(columns=[c for c in SUPPORT2_DROP if c in df] + ["sex", "race"])
    X["income"] = X["income"].map(SUPPORT2_INCOME)
    X["ca"] = X["ca"].map(SUPPORT2_CA)
    dz = pd.get_dummies(X.pop("dzgroup"), prefix="dz", dtype=float)  # never missing
    X = pd.concat([X, dz], axis=1).astype(float)
    return X, y, A


# -------------------------------------------------------------- ACS Income --
ACS_AGE_BINS = ([0, 30, 45, 60, np.inf], ["<30", "30-44", "45-59", "60+"])


def load_acs_income(state="CA", year="2018", n=20_000, seed=0):
    """ACS Income (folktables). Target: income > 50k USD.

    A random sample of n people (fixed seed) keeps runtime manageable.
    The dataset has no missing values: missingness is injected later
    by missingness.py.
    """
    cache = RAW_DIR / f"acs_income_{state}_{year}_n{n}_s{seed}.csv"
    if cache.exists():
        df = pd.read_csv(cache)
    else:
        from folktables import ACSDataSource, ACSIncome
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        src = ACSDataSource(survey_year=year, horizon="1-Year", survey="person",
                            root_dir=str(RAW_DIR / "folktables"))
        feats, label, _ = ACSIncome.df_to_pandas(src.get_data(states=[state], download=True))
        df = feats.assign(y=label.iloc[:, 0].astype(int))
        df = df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)
        df.to_csv(cache, index=False)

    A = pd.DataFrame({
        "sex": np.where(df["SEX"] == 1, "male", "female"),
        "race": np.where(df["RAC1P"] == 1, "white", "non-white"),
        "age_group": _age_group(df["AGEP"], ACS_AGE_BINS),
    })
    y = df["y"].astype(int).rename("y")

    # Occupation (~500 codes) coarsened to its first digit (~10 major groups);
    # place of birth (~200 codes) dropped to keep the model small.
    occ = (df["OCCP"] // 1000).astype(int).astype(str)
    cats = pd.DataFrame({"COW": df["COW"].astype(int).astype(str),
                         "MAR": df["MAR"].astype(int).astype(str),
                         "RELP": df["RELP"].astype(int).astype(str),
                         "OCC": occ})
    dummies = pd.get_dummies(cats, dtype=float)
    X = pd.concat([df[["AGEP", "SCHL", "WKHP"]].astype(float), dummies], axis=1)
    return X, y, A


if __name__ == "__main__":
    for name, loader in [("support2", load_support2), ("acs_income", load_acs_income)]:
        X, y, A = loader()
        print(f"\n{name}: X {X.shape}, positives {y.mean():.2f}")
        miss = X.isna().mean()
        miss = miss[miss > 0].round(3)
        print("missing rate per feature:", "none" if miss.empty else "\n" + miss.to_string())
        for col in A:
            print(A[col].value_counts().to_dict())
