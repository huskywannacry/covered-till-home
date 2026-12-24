import numpy as np
from fundml.data import FEATURES, breed_table, featurize, synthetic
from fundml.model import daily_cost, policy_test, rescuer_folds, share_by_day, share_fairly, still_waiting
from fundml.data import CLASS_DAYS


def test_features_complete_and_target_free():
    d = synthetic(400); X = featurize(d, breed_table(d))
    assert list(X.columns) == FEATURES and not X.isna().any().any()
    d2 = d.assign(AdoptionSpeed=0)
    assert featurize(d2, breed_table(d2)).equals(X)


def test_policy_order():
    d = synthetic(2000); y = d.AdoptionSpeed.to_numpy(); r = policy_test(d, np.eye(5)[y], CLASS_DAYS[y])      # a model that is always right
    assert r["average_wait"] == r["perfect_knowledge"] >= r["model"] > r["cost_only"] and daily_cost(d).min() > 0


def test_share_by_day_spends_the_pool_and_respects_goals():
    p = np.random.default_rng(0).dirichlet(np.ones(5), 40); c = np.full(40, 4.0); goal = p @ CLASS_DAYS * c
    for pool in (0, 50, 0.4 * goal.sum(), 10 * goal.sum()):
        a = share_by_day(p, c, pool); assert (a <= goal + 1e-6).all() and abs(a.sum() - min(pool, goal.sum())) < 1e-6
    cat = np.arange(40) % 2 == 0; f = share_fairly(p, c, 0.4 * goal.sum(), cat)
    assert abs(f.sum() - 0.4 * goal.sum()) < 1e-6 and abs(f[cat].sum() / goal[cat].sum() - f[~cat].sum() / goal[~cat].sum()) < 1e-6
    w = still_waiting(p, np.arange(0, 121)); assert (np.diff(w, axis=1) <= 1e-12).all()


def test_folds_keep_rescuers_apart():
    d = synthetic(1500); g = d.RescuerID.to_numpy(); seen = []
    for tr, te in rescuer_folds(d):
        assert not set(g[tr]) & set(g[te]) and len(tr) + len(te) == len(d); seen += list(te)
    assert sorted(seen) == list(range(len(d)))
