"""Train and validate the wait model, test the money split, and export both for the browser.

usage: python -m fundml.model --data synthetic|real
"""
import argparse
import json
import os
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import CLASS_DAYS, FEATURES, breed_table, featurize, load

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=12, min_data_in_leaf=60, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, num_threads=2, verbose=-1, seed=7)
ROUNDS = 90
DAILY = {"cat": 2.7, 1: 3.5, 2: 4.0, 3: 5.0, 4: 6.0}  # RM per animal per day. Cat and medium dog: an SPCA sponsorship programme (RM 80 and RM 120 a month). Other sizes are assumptions


def fit(X, y):
    return lgb.train(PARAMS, lgb.Dataset(X, y), num_boost_round=ROUNDS)


def rescuer_folds(df, seed=0, k=5):
    """Give each rescuer to one fold, in random order, always filling the smallest fold. Written out so every library version makes the same folds."""
    ids, inv, size = np.unique(df.RescuerID.to_numpy(), return_inverse=True, return_counts=True); load, fold = np.zeros(k), np.zeros(len(ids), int)
    for i in np.random.default_rng(seed).permutation(len(ids)):
        fold[i] = load.argmin(); load[fold[i]] += size[i]
    return [(np.flatnonzero(fold[inv] != f), np.flatnonzero(fold[inv] == f)) for f in range(k)]


def daily_cost(df):
    c = np.where(df.Type == 2, DAILY["cat"], df.MaturitySize.map(lambda s: DAILY.get(s, 9.0)))
    return c * df.Quantity.clip(1, 10).to_numpy()


def still_waiting(p, day):
    """Chance that each animal is still waiting on a given day: straight lines between the class edges (7, 30 and 90 days), flat after 90."""
    s = np.c_[1 - p[:, 0], 1 - p[:, :2].sum(1), 1 - p[:, :3].sum(1), p[:, 4], p[:, 4]]
    return np.array([np.interp(day, [0, 7, 30, 90, 120], row) for row in s])


def share_by_day(p, cost, pool, step=5):
    """Pay for care five days at a time, always the days most likely to be needed, up to each animal's expected wait."""
    start = np.arange(0, 120, step); goal = p @ CLASS_DAYS
    amount = cost[:, None] * np.clip(goal[:, None] - start, 0, step); order = np.argsort(-still_waiting(p, start + step / 2).ravel(), kind="stable")
    a = amount.ravel()[order]; paid = np.zeros(a.size); paid[order] = np.clip(pool - (np.cumsum(a) - a), 0, a)
    return paid.reshape(amount.shape).sum(1)


def share_fairly(p, cost, pool, is_cat):
    """Split the pool between dogs and cats by expected need, then pay day by day inside each part. One shared pool would favour dogs."""
    need = (p @ CLASS_DAYS) * cost; out = np.zeros(len(cost))
    for m in (is_cat, ~is_cat):
        if m.any(): out[m] = share_by_day(p[m], cost[m], pool * need[m].sum() / need.sum())
    return out


def policy_test(df, p, true_days, weeks=200, seed=1, by_kind=False):
    """Draw groups of 40 held-out listings, share a pool worth 40% of true need, and measure how much true need is met."""
    r = np.random.default_rng(seed); cost = daily_cost(df); true, pred = true_days * cost, (p @ CLASS_DAYS) * cost; cat = (df.Type == 2).to_numpy(); young = (df.Age <= 3).to_numpy()
    kinds = {"dogs": ~cat, "cats": cat, "3 months or younger": young, "older": ~young}; met = {}
    res = {k: [] for k in ("equal", "newest_first", "cost_only", "average_wait", "one_pool", "model", "perfect_knowledge")}
    for _ in range(weeks):
        i = r.choice(len(df), 40, replace=False); t, pool = true[i], 0.4 * true[i].sum()
        if pool <= 0: continue
        newest = np.zeros(40); left = pool
        for j in range(40):
            newest[j] = min(left, pred[i][j]); left -= newest[j]
        alloc = {"equal": np.full(40, pool / 40), "newest_first": newest, "cost_only": pool * cost[i] / cost[i].sum(),
                 "average_wait": pool * pred[i] / pred[i].sum(), "one_pool": share_by_day(p[i], cost[i], pool), "model": share_fairly(p[i], cost[i], pool, cat[i]), "perfect_knowledge": pool * t / t.sum()}
        for k, a in alloc.items():
            paid = np.minimum(a, t); res[k].append(paid.sum() / t.sum())
            if by_kind:
                for g, m in kinds.items(): s = met.setdefault(k, {}).setdefault(g, [0.0, 0.0]); s[0] += paid[m[i]].sum(); s[1] += t[m[i]].sum()
    if by_kind: return {k: {g: round(float(a / b), 4) for g, (a, b) in v.items()} for k, v in met.items()}
    return {k: round(float(np.mean(v)), 4) for k, v in res.items()}


def pool_checks(df, p, prior, true, seed=0):
    """How far off is the predicted cost of a whole group, and is the money-split gain more than luck?"""
    pred = p @ CLASS_DAYS; r = np.random.default_rng(seed); c = daily_cost(df); g = df.RescuerID.to_numpy(); n = len(df)
    order = np.argsort(pred); cal = [[round(float(pred[i].mean()), 1), round(float(true[i].mean()), 1)] for i in np.array_split(order, 10)]
    err = lambda e, groups: round(float(np.median([abs((e[i] * c[i]).sum() / (true[i] * c[i]).sum() - 1) for i in groups if (true[i] * c[i]).sum() > 0])), 4)
    draws = [r.choice(n, 40, replace=False) for _ in range(2000)]
    ids, inv = np.unique(g, return_inverse=True); by = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1]); big = [i for i in by if len(i) >= 30]
    gain = {"cost_only": [], "equal": [], "average_wait": []}
    for b in range(100):                                        # resample whole rescuers, not single listings
        i = np.concatenate([by[k] for k in r.integers(0, len(ids), len(ids))]); s = policy_test(df.iloc[i], p[i], true[i], weeks=100, seed=b)
        for k in gain: gain[k].append(s["model"] - s[k])
    return {"calibration_deciles": cal, "group_of_40_error": {"model": err(pred, draws), "same_wait_for_all": err(prior, draws)},
            "large_rescuer_error": {"n": len(big), "model": err(pred, big), "same_wait_for_all": err(prior, big)},
            "split_gain": {k: {"mean": round(float(np.mean(v)), 4), "low95": round(float(np.quantile(v, .025)), 4), "high95": round(float(np.quantile(v, .975)), 4)} for k, v in gain.items()}}


def evaluate(df):
    y = df.AdoptionSpeed.to_numpy(); n = len(df)
    P = {k: np.zeros((n, 5)) for k in ("prior", "age_type_rule", "logistic", "lightgbm")}
    for tr, te in rescuer_folds(df):
        dtr, dte = df.iloc[tr], df.iloc[te]; br = breed_table(dtr); Xtr, Xte = featurize(dtr, br), featurize(dte, br)
        prior = np.bincount(y[tr], minlength=5) / len(tr); P["prior"][te] = prior
        key = lambda d: d.Type * 10 + np.digitize(d.Age, [3, 7, 13, 37])
        ktr, kte = key(dtr).to_numpy(), key(dte).to_numpy()
        for k in np.unique(kte):
            c = np.bincount(y[tr][ktr == k], minlength=5) + 20 * prior; P["age_type_rule"][te[kte == k]] = c / c.sum()
        P["logistic"][te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)).fit(Xtr, y[tr]).predict_proba(Xte)
        P["lightgbm"][te] = fit(Xtr, y[tr]).predict(Xte)
    true_days = CLASS_DAYS[y]; out = {}
    classes = lambda e: np.digitize(e, np.quantile(e, np.cumsum(np.bincount(y, minlength=5) / n)[:4]))
    for k, p in P.items():
        e = p @ CLASS_DAYS; cls = classes(e) if k != "prior" else np.full(n, 4)
        out[k] = {"qwk": round(float(cohen_kappa_score(y, cls, weights="quadratic")), 4), "log_loss": round(float(log_loss(y, p, labels=range(5))), 4),
                  "mae_days": round(float(np.abs(e - true_days).mean()), 2)}
    p = P["lightgbm"]; e = p @ CLASS_DAYS; cum = p.cumsum(1)
    lo, hi = (cum < 0.1).sum(1), (cum < 0.9 - 1e-9).sum(1)
    out["range_coverage_80"] = round(float(((y >= lo) & (y <= hi)).mean()), 4)
    seg = {}
    for name, m in {"dogs": df.Type == 1, "cats": df.Type == 2, "3 months or younger": df.Age <= 3, "over 3 years": df.Age > 36, "no photo": df.PhotoAmt == 0}.items():
        m = m.to_numpy()
        if m.sum() >= 30:
            seg[name] = {"n": int(m.sum()), "mae_days": round(float(np.abs(e - true_days)[m].mean()), 2), "bias_days": round(float((e - true_days)[m].mean()), 2)}
    out["segments"] = seg; out["share_of_need_met"] = policy_test(df, p, true_days, weeks=600); out["share_by_kind"] = policy_test(df, p, true_days, weeks=600, by_kind=True)
    redo = []                                                   # the same model on four more ways to divide the rescuers
    for s in range(1, 5):
        q = np.zeros(n)
        for tr, te in rescuer_folds(df, s):
            br = breed_table(df.iloc[tr]); q[te] = fit(featurize(df.iloc[tr], br), y[tr]).predict(featurize(df.iloc[te], br)) @ CLASS_DAYS
        redo.append((float(cohen_kappa_score(y, classes(q), weights="quadratic")), float(np.abs(q - true_days).mean())))
    out["other_splits"] = {"qwk": [round(a, 4) for a, _ in redo], "mae_days": [round(b, 2) for _, b in redo]}
    r = np.random.default_rng(5)                                # the same test with a random real wait inside each class, not its midpoint
    out["share_random_days"] = policy_test(df, p, r.integers(np.array([0, 1, 8, 31, 100])[y], np.array([0, 7, 30, 90, 200])[y] + 1).astype(float), weeks=600)
    out["pool"] = pool_checks(df, p, P["prior"] @ CLASS_DAYS, true_days)
    return out


def export(booster, breeds, path, kind, metrics):
    trees = []
    for t in booster.dump_model()["tree_info"]:
        nodes = []
        def walk(nd):
            i = len(nodes); nodes.append(None)
            if "leaf_value" in nd and "split_feature" not in nd: nodes[i] = [-1, round(nd["leaf_value"], 6)]
            else:
                l = walk(nd["left_child"]); r = walk(nd["right_child"]); nodes[i] = [nd["split_feature"], nd["threshold"], l, r]
            return i
        walk(t["tree_structure"]); trees.append(nodes)
    with open(path, "w") as f:
        json.dump({"trained_on": kind, "features": FEATURES, "classDays": CLASS_DAYS.tolist(), "breeds": {str(k): v for k, v in breeds.items()},
                   "trees": trees, "metrics": metrics}, f, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", choices=["synthetic", "real"], required=True); a = ap.parse_args()
    df = load(a.data); m = evaluate(df); breeds = breed_table(df); X = featurize(df, breeds); b = fit(X, df.AdoptionSpeed.to_numpy())
    os.makedirs(os.path.join(HERE, "..", "out"), exist_ok=True)
    export(b, breeds, os.path.join(HERE, "..", "web", "model.json"), a.data, m)
    s = X.sample(60, random_state=3)
    json.dump({"X": s.to_numpy().tolist(), "P": b.predict(s).tolist()}, open(os.path.join(HERE, "..", "out", "parity.json"), "w"))
    json.dump(m, open(os.path.join(HERE, "..", "out", f"metrics_{a.data}.json"), "w"), indent=1)
    print(f"DATA: {a.data.upper()}" + (" (invented rows: these numbers only test the code)" if a.data == "synthetic" else "")); print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
