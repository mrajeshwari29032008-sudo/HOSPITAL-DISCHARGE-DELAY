"""
Discharge time prediction model.

Predicts (1) how long each step will take and (2) how many minutes are left until the
whole discharge is complete, from what is known right now.

Run:   python train_model.py          (needs numpy, pandas, scikit-learn)
Data:  if dataset.csv exists it is used. Otherwise SYNTHETIC data is generated and saved.
       To train on real data, replace dataset.csv with one row per finished discharge:
       start_hour (0-24), weekend (0/1), cashless (0/1), d_doctor, d_nurse, d_pharmacy,
       d_insurance, d_billing   (minutes each step took)
Output: model.json (used by the web app), results.txt (accuracy report)
"""
import json, math, os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

STEPS = ['doctor', 'nurse', 'pharmacy', 'insurance', 'billing']
rng = np.random.default_rng(42)


def base(step, cashless):
    if step == 'insurance':
        return 45.0 if cashless else 10.0
    return {'doctor': 20.0, 'nurse': 15.0, 'pharmacy': 25.0, 'billing': 20.0}[step]


# ---------- 1. data (synthetic, built from assumptions: replace with real hospital data) ----------
def hour_factor(step, h):
    f = 1.0
    if step in ('pharmacy', 'billing') and (11 <= h < 14 or 16 <= h < 19): f *= 1.3
    if step == 'nurse' and h in (7, 8, 14, 15, 19, 20): f *= 1.25
    if step == 'doctor' and 8 <= h < 11: f *= 1.2
    if h >= 21 or h < 6: f *= 1.2
    return f


def make_case():
    start = rng.uniform(8, 19)
    weekend = int(rng.random() < 0.28)
    cashless = int(rng.random() < 0.6)
    complexity = rng.lognormal(0, 0.25)          # a slow patient tends to stay slow
    t, row = start, {}
    for s in STEPS:
        m = base(s, cashless)
        if s in ('insurance', 'billing') and weekend: m *= 1.25
        mean = m * hour_factor(s, int(t) % 24) * complexity
        d = float(rng.lognormal(math.log(mean) - 0.045, 0.3))
        row['d_' + s] = round(d, 1)
        t += d / 60
    return dict(start_hour=round(start, 2), weekend=weekend, cashless=cashless, **row)


if os.path.exists('dataset.csv'):
    df = pd.read_csv('dataset.csv')
    print('Using dataset.csv:', len(df), 'discharges')
else:
    df = pd.DataFrame([make_case() for _ in range(4000)])
    df.to_csv('dataset.csv', index=False)
    print('Generated synthetic dataset.csv:', len(df), 'discharges')

# ---------- 2. features ----------
def feats(hour, weekend, cashless, speed):
    hour = hour % 24
    f = []
    for k in (1, 2, 3):                           # time-of-day pattern (daily cycle)
        f += [math.sin(2 * math.pi * k * hour / 24), math.cos(2 * math.pi * k * hour / 24)]
    return f + [weekend, cashless, speed]


def speed_of(took, cashless):                     # is this patient faster/slower than usual so far?
    if not took: return 0.0
    s = np.mean([math.log(max(t, 0.5) / base(STEPS[j], cashless)) for j, t in enumerate(took)])
    return float(min(0.8, max(-0.8, s)))


# ---------- 3. train: one model per step, predicting log(minutes) ----------
idx = rng.permutation(len(df))
cut = int(len(df) * 0.8)
train, test = df.iloc[idx[:cut]], df.iloc[idx[cut:]]

X = {s: [] for s in STEPS}; y = {s: [] for s in STEPS}
for r in train.itertuples(index=False):
    d = [getattr(r, 'd_' + s) for s in STEPS]
    t = r.start_hour
    for k, s in enumerate(STEPS):
        X[s].append(feats(t, r.weekend, r.cashless, speed_of(d[:k], r.cashless)))
        y[s].append(math.log(max(d[k], 0.5)))
        t += d[k] / 60

models = {}
for s in STEPS:
    m = Ridge(alpha=1.0).fit(X[s], y[s])
    res = np.array(y[s]) - m.predict(X[s])
    models[s] = {'intercept': round(float(m.intercept_), 6),
                 'coef': [round(float(c), 6) for c in m.coef_],
                 'sigma': round(float(res.std()), 6)}

# ---------- 4. predict minutes left (same logic is used in the web app) ----------
def Phi(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def predict_remaining(c, took, w, h_now, weekend, cashless):
    """c = index of the step in progress, took = minutes of finished steps, w = minutes already waited."""
    sp = speed_of(took, cashless)
    t, left, dur = h_now, 0.0, {}
    for k in range(c, len(STEPS)):
        m = models[STEPS[k]]
        mu = m['intercept'] + sum(a * b for a, b in zip(m['coef'], feats(h_now - w / 60 if k == c else t, weekend, cashless, sp)))
        sg = m['sigma']; mean = math.exp(mu + sg * sg / 2); rem = mean
        if k == c and w > 0.05:                    # already waited w: expected time given it is still running
            z = (math.log(w) - mu) / sg; den = 1 - Phi(z)
            rem = 5.0 if den < 1e-6 else max(1.0, mean * Phi(sg - z) / den - w)
        dur[STEPS[k]] = mean; left += rem; t += rem / 60
    return left, dur


# ---------- 5. evaluate on unseen discharges, against the plain "average of past discharges" method ----------
avg = {s: float(train['d_' + s].mean()) for s in STEPS}
err_m, err_b, by_c = [], [], {c: ([], []) for c in range(5)}
r2 = np.random.default_rng(7)
for r in test.itertuples(index=False):
    d = [getattr(r, 'd_' + s) for s in STEPS]
    for c in range(5):
        for _ in range(3):
            w = r2.uniform(0, 1) * d[c]
            true_left = (d[c] - w) + sum(d[c + 1:])
            h = r.start_hour + (sum(d[:c]) + w) / 60
            pm, _ = predict_remaining(c, d[:c], w, h, r.weekend, r.cashless)
            pb = max(avg[STEPS[c]] - w, 0) + sum(avg[s] for s in STEPS[c + 1:])
            err_m.append(abs(pm - true_left)); err_b.append(abs(pb - true_left))
            by_c[c][0].append(abs(pm - true_left)); by_c[c][1].append(abs(pb - true_left))
err_m, err_b = np.array(err_m), np.array(err_b)
lines = [
    'Discharge time prediction: accuracy on unseen discharges',
    f'Training discharges: {len(train)}   Test discharges: {len(test)}   Test predictions: {len(err_m)}',
    '(error = predicted minutes left versus the real minutes left)', '',
    f'Plain averages (old method):  mean error {err_b.mean():.1f} min   within 15 min: {(err_b <= 15).mean() * 100:.0f}%',
    f'Trained model:                mean error {err_m.mean():.1f} min   within 15 min: {(err_m <= 15).mean() * 100:.0f}%',
    f'Improvement: {(1 - err_m.mean() / err_b.mean()) * 100:.0f}% smaller error', '',
    'Mean error by step in progress (model / averages):']
for c in range(5):
    lines.append(f'  {STEPS[c]:<10} {np.mean(by_c[c][0]):5.1f} / {np.mean(by_c[c][1]):5.1f} min')
lines += ['', 'NOTE: this data is synthetic (built from assumptions). Retrain on real discharge times before relying on the numbers.']
report = '\n'.join(lines)
print(report)
open('results.txt', 'w').write(report + '\n')

# ---------- 6. export for the web app ----------
json.dump({'steps': STEPS,
           'base': {'doctor': 20, 'nurse': 15, 'pharmacy': 25, 'billing': 20, 'insurance_cashless': 45, 'insurance_self': 10},
           'features': ['sin1', 'cos1', 'sin2', 'cos2', 'sin3', 'cos3', 'weekend', 'cashless', 'speed'],
           'models': models, 'trained_on': int(len(train))}, open('model.json', 'w'), indent=1)
json.dump({'models': models, 'avg': avg}, open('/tmp/py_model_for_parity.json', 'w'))
print('\nSaved model.json')
