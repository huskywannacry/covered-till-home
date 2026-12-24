import numpy as np
from fundml.data import FEATURES, breed_table, featurize, synthetic
from fundml.model import policy_test, daily_cost, rescuer_folds
from fundml.data import CLASS_DAYS


def test_features_complete_and_target_free():
    d = synthetic(400); X = featurize(d, breed_table(d))
    assert list(X.columns) == FEATURES and not X.isna().any().any()
    d2 = d.assign(AdoptionSpeed=0)
    assert featurize(d2, breed_table(d2)).equals(X)


def test_policy_order():
    d = synthetic(2000); t = CLASS_DAYS[d.AdoptionSpeed.to_numpy()]
    r = policy_test(d, t, t)
    assert r["model"] == r["perfect_knowledge"] >= r["cost_only"] and daily_cost(d).min() > 0


def test_folds_keep_rescuers_apart():
    d = synthetic(1500); g = d.RescuerID.to_numpy(); seen = []
    for tr, te in rescuer_folds(d):
        assert not set(g[tr]) & set(g[te]) and len(tr) + len(te) == len(d); seen += list(te)
    assert sorted(seen) == list(range(len(d)))
