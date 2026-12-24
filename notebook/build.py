"""Assemble the Kaggle notebook from the project's own source, so the notebook and the website use the same model.

usage: python notebook/build.py          writes notebook/covered-till-home.ipynb
       python notebook/build.py --run    also runs every code cell in order, as Kaggle would
"""
import inspect, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from fundml import data, model

src = lambda *f: "\n\n\n".join(inspect.getsource(x).rstrip() for x in f)
cells = []
md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})
code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})

md("""
# Covered Till Home: how long will this animal wait, and what will it cost?

A shelter animal costs money every day until someone adopts it. If we can estimate the wait, we can turn "please donate" into a **finite goal**: *RM 332 covers this dog until it is likely home.*

This notebook builds the model behind the demo website:

1. predict the adoption-speed class from a PetFinder.my listing,
2. turn it into expected days, then into a cost,
3. test whether sharing a donation pool by that prediction reaches more real need than simpler rules,
4. export the model as a small file that runs in the visitor's browser.

**Short answer:** the model is rough for one animal and useful for a group. Every number below comes from rescuers the model never saw in training.
""")
code("""
import glob, json, os
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FILE = "petfinder-adoption-prediction/train/train.csv"
roots = ["/kaggle/input/petfinder-ai-fur-good", "/kaggle/input/competitions/petfinder-ai-fur-good", "/kaggle/input/*", "/kaggle/input/*/*", "data/raw"]
path = next(p for r in roots for p in glob.glob(f"{r}/{FILE}"))      # fixed depths only: a full search would walk every image folder
df = pd.read_csv(path)
print(f"{len(df):,} listings from {df.RescuerID.nunique():,} rescuers")
""")
md("""
## The target

`AdoptionSpeed` has five classes. We give each class a number of days: the middle of its range. Class 4 means "not adopted after 100 days", so its true wait is unknown. We count it as 120 days, which **understates** the longest waits.
""")
code(f"""
CLASS_DAYS = np.array({data.CLASS_DAYS.tolist()})
names = ["same day", "1-7 days", "8-30 days", "31-90 days", "over 100 days"]
share = df.AdoptionSpeed.value_counts(normalize=True).sort_index()
print(pd.DataFrame({{"class": names, "days used": CLASS_DAYS, "share of listings": share.round(3).to_numpy()}}).to_string(index=False))
""")
md("""
## Features

We use 19 facts a shelter types into the listing form, and nothing from images, so the website can score a new animal instantly without a server. The table of how common each breed is gets rebuilt inside every training fold.
""")
code(f"FEATURES = {json.dumps(data.FEATURES)}\n\n" + src(data.breed_table, data.featurize))
md("""
## Validation

One rescuer can post dozens of similar animals. A random split would put some of them in training and the rest in the test set, and the score would look better than it is. We use five folds **grouped by rescuer**, so each test rescuer is new to the model.

Three baselines: the same guess for everyone, a rule by age and animal type, and logistic regression on the same features.
""")
code(f"PARAMS = {model.PARAMS!r}\nROUNDS = {model.ROUNDS}\nDAILY = {model.DAILY!r}  # RM per animal per day. Cat and medium dog: an SPCA sponsorship programme (RM 80 and RM 120 a month). Other sizes: our assumption\n\n\n"
     + src(model.fit, model.rescuer_folds, model.daily_cost, model.still_waiting, model.share_by_day, model.share_fairly, model.policy_test, model.pool_checks, model.evaluate))
code("""
metrics = evaluate(df)
o = metrics["other_splits"]; print(f"our model on four other ways to divide the rescuers: kappa {min(o['qwk']):.3f} to {max(o['qwk']):.3f}, error {min(o['mae_days']):.1f} to {max(o['mae_days']):.1f} days")
rows = {"same guess for everyone": "prior", "rule by age and type": "age_type_rule", "logistic regression": "logistic", "gradient boosting (ours)": "lightgbm"}
pd.DataFrame({k: metrics[v] for k, v in rows.items()}).T.rename(columns={"qwk": "kappa (higher is better)", "log_loss": "log loss", "mae_days": "average error, days"})
""")
md("""
The model beats all three baselines, but the average error for a single animal is still more than a month. That is why the website shows a range, and why each goal has an upper limit.

## Where it goes wrong
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
c = np.array(metrics["pool"]["calibration_deciles"])
ax[0].plot([25, 95], [25, 95], color="#9aa8ad", lw=1); ax[0].plot(c[:, 0], c[:, 1], "o-", color="#0f5c63")
ax[0].set(xlabel="predicted wait, days", ylabel="real wait, days", title="Listings in ten groups by predicted wait")
s = metrics["segments"]; y = list(s)[::-1]
ax[1].barh(y, [s[k]["mae_days"] for k in y], color="#f5b82e"); ax[1].set(xlabel="average error, days", title="Error by kind of animal")
for i, k in enumerate(y): ax[1].text(1, i, f"n = {s[k]['n']:,}, bias {s[k]['bias_days']:+.1f}", va="center")
plt.tight_layout(); plt.show()
""")
md("""
Averages are close to the truth across the whole range, so the predictions are fair to use for budgets. The weakest group is listings without a photo: few examples, the largest error, and waits predicted about five days too short.

## Does it help share out money?

This is the job the model does in the product. Each week a pool of donations is shared among waiting animals. We draw groups of 40 unseen listings, give each group a pool worth 40% of its real need, and compare seven ways to share it.

Our rule uses the whole prediction, not just its average. It pays for care five days at a time and always picks the days most likely to be needed: almost every animal is still here next week, but only some will be here in month three. A ringgit spent on a given day is useful only if the animal is still waiting then, so the best use of the next ringgit is the day with the highest chance, whatever that animal costs per day.

With one shared pool this rule favours dogs, because they wait longer. So we first split the pool between dogs and cats by expected need.

 Money above an animal's real need counts as wasted, although the product would move it on to the next animal.
""")
code("""
r = metrics["share_of_need_met"]
label = {"newest_first": "newest first", "equal": "equal shares", "cost_only": "by daily cost only", "average_wait": "by average predicted wait", "one_pool": "days most likely needed, one pool", "model": "days most likely needed, fair pools (ours)", "perfect_knowledge": "if we knew the future"}
fig, ax = plt.subplots(figsize=(8, 3.2)); k = list(label)[::-1]
ax.barh([label[x] for x in k], [100 * r[x] for x in k], color=["#c9d3d6"] + ["#0f5c63"] + ["#9aa8ad"] * 5)
for i, x in enumerate(k): ax.text(100 * r[x] + .3, i, f"{100 * r[x]:.1f}%", va="center")
ax.set(xlabel="share of real need met", xlim=(0, 45)); plt.tight_layout(); plt.show()
g = metrics["pool"]["split_gain"]
for k, t in (("cost_only", "sharing by daily cost"), ("average_wait", "sharing by average wait"), ("equal", "equal shares")):
    print(f"gain over {t}: {100 * g[k]['mean']:.1f} points (95% range {100 * g[k]['low95']:.1f} to {100 * g[k]['high95']:.1f}, resampling whole rescuers)")
""")
md("""
Most of the gain over equal shares comes from daily cost alone. The prediction adds a smaller but steady amount on top, and using the whole prediction works better than using its average.

One worry: the test uses the same class midpoints as the model. So we repeat it with a random real wait inside each class (100 to 200 days for the last one).
""")
code("""
r2 = metrics["share_random_days"]
print("share of need met with random waits:  " + ",  ".join(f"{label[k]} {100 * r2[k]:.1f}%" for k in label))
""")
md("""

## Who gains and who loses?
""")
code("""
k = {"equal": "equal shares", "cost_only": "by daily cost only", "one_pool": "one pool", "model": "fair pools (ours)"}
pd.DataFrame({v: metrics["share_by_kind"][a] for a, v in k.items()}).map("{:.1%}".format).rename_axis("share of real need met")
""")
md("""
Splitting the pool costs almost nothing overall and lifts cats close to dogs. One gap stays: very young animals get less than older ones, because most of them find homes quickly.

## One animal is a guess, a group is a budget
""")
code("""
p = metrics["pool"]
pd.DataFrame({"model": [p["group_of_40_error"]["model"], p["large_rescuer_error"]["model"]],
              "same wait for all": [p["group_of_40_error"]["same_wait_for_all"], p["large_rescuer_error"]["same_wait_for_all"]]},
             index=["random group of 40 animals", f"one rescuer with 30+ animals ({p['large_rescuer_error']['n']} rescuers)"]).map("{:.0%}".format)
""")
md("""
The table shows the typical (median) error in the total cost of a group. For a rescuer with many animals the model cuts that error by about a third. So the website lets people pick an animal, but sends the leftover money through a shared pool.

## What we tried and dropped

Facts from the description text did not help, so the website asks for less. The cell below repeats that test on the same folds.
""")
code("""
low = df.Description.fillna("").str.lower()
words = {"rescued": "rescu|stray|abandon", "trained": "train", "playful": "playful|active", "vet work": "vaccin|deworm|spay|neuter", "urgent": "urgent|asap",
         "siblings": "mother|siblings|litter", "friendly": "friendly|manja|loving", "sick": "sick|injur|blind", "contact": "whatsapp|call|contact"}
extra = pd.DataFrame({k.replace(" ", "_"): low.str.contains(v).astype(int) for k, v in words.items()}).assign(length=low.str.len().clip(0, 3000), exclaim=low.str.count("!").clip(0, 20))
y = df.AdoptionSpeed.to_numpy(); days = {"listing facts": np.zeros(len(df)), "listing facts + text": np.zeros(len(df))}
for tr, te in rescuer_folds(df):
    br = breed_table(df.iloc[tr]); A, B = featurize(df.iloc[tr], br), featurize(df.iloc[te], br)
    days["listing facts"][te] = fit(A, y[tr]).predict(B) @ CLASS_DAYS
    days["listing facts + text"][te] = fit(A.join(extra.iloc[tr]), y[tr]).predict(B.join(extra.iloc[te])) @ CLASS_DAYS
for k, e in days.items(): print(f"{k:22s} average error {np.abs(e - CLASS_DAYS[y]).mean():.2f} days")
""")
md("""
## Export for the browser

The website needs no server for predictions. We write the trees to a small JSON file, then check that a plain tree walk (the same logic as the site's JavaScript) gives the same answers as LightGBM.
""")
code(src(model.export) + """


breeds = breed_table(df); X = featurize(df, breeds); booster = fit(X, df.AdoptionSpeed.to_numpy())
export(booster, breeds, "model.json", "real", metrics)
m = json.load(open("model.json"))

def walk(x):
    s = np.zeros(5)
    for k, tree in enumerate(m["trees"]):
        node = tree[0]
        while node[0] >= 0: node = tree[node[2] if x[node[0]] <= node[1] else node[3]]
        s[k % 5] += node[1]
    e = np.exp(s - s.max()); return e / e.sum()

sample = X.sample(200, random_state=3).to_numpy()
gap = np.abs(np.array([walk(x) for x in sample]) - booster.predict(sample)).max()
print(f"model.json: {os.path.getsize('model.json') / 1024:.0f} KB, largest difference from LightGBM on 200 listings: {gap:.1e}")
assert gap < 1e-4
""")
md("""
## Limits

- **Old data from one site.** Waits may differ today, or for shelters that don't use PetFinder.my.
- **Not cause and effect.** Animals with more photos wait less, but this data can't show that adding photos shortens the wait.
- **The longest waits are cut off** at 100 days, so real costs for those animals are higher than our goals.
- **Daily costs are our assumptions.** They change the ringgit amounts and the shares above.
- **Fairness.** Our rule sends more money to animals that wait longer. It never decides which animal is shown or adopted.
- **Rescuers could enter false details** to raise a goal. The product caps each goal and each rescuer's share of the weekly pool.
""")
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]): c["id"] = f"c{i:02d}"
json.dump(nb, open(os.path.join(HERE, "covered-till-home.ipynb"), "w"), indent=1)
print(len(cells), "cells written")
if "--run" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    os.makedirs(os.path.join(HERE, "..", "out", "nb"), exist_ok=True); os.chdir(os.path.join(HERE, "..")); ns = {"__name__": "nb"}
    import ast, matplotlib.pyplot as plt
    figs = [0]
    def show(): plt.savefig(f"out/nb/fig{figs[0]}.png", dpi=80); figs[0] += 1; plt.close()
    plt.show = show
    for c in cells:
        if c["cell_type"] != "code": continue
        t = ast.parse(c["source"]); last = t.body.pop() if isinstance(t.body[-1], ast.Expr) else None
        if "model.json" in c["source"]: os.chdir("out/nb")
        exec(compile(t, c["id"], "exec"), ns)
        if last is not None:
            v = eval(compile(ast.Expression(last.value), c["id"], "eval"), ns)
            if v is not None: print(v.to_string() if hasattr(v, "to_string") else v)
    a, b = json.load(open("model.json")), json.load(open("../../web/model.json")); print("same trees as the website:", a["trees"] == b["trees"], "| same metrics:", a["metrics"] == b["metrics"])
