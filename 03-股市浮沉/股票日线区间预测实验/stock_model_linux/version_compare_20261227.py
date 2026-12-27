"""Fixed-candidate comparison with shared out-of-fold splits and calibration."""
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
import catboost
import sklearn
from sklearn.model_selection import KFold, train_test_split
from train import CandidateModels, calibration_q, bounds, evaluate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'version_comparison_20261227'
OUT.mkdir(exist_ok=False)
df = pd.read_csv(ROOT/'data/train.csv')
y = df[['target_low', 'target_high']].to_numpy()
seed = 20261101
names = ['last_day', 'mean9', 'ewma', 'cat_center_mean9', 'cat_center_blend_width']
oof = {name: np.full((len(df), 2), np.nan) for name in names}
records = []
assignment = np.zeros(len(df), dtype=int)

for fold, (other, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(df), 1):
    dev, cal = train_test_split(other, test_size=.2, random_state=seed+100*fold)
    assert not (set(dev) & set(cal) or set(dev) & set(val) or set(cal) & set(val))
    model = CandidateModels(seed+100*fold, 4, 400).fit(df.iloc[dev], y[dev])
    centers_cal, scales_cal = model.predict(df.iloc[cal])
    centers_val, scales_val = model.predict(df.iloc[val])
    oof['last_day'][val] = df.iloc[val][['day9_low', 'day9_high']].to_numpy()
    configs = {'mean9': ('last_close', 'mean9'), 'ewma': ('last_close', 'ewma'),
               'cat_center_mean9': ('blend_catboost', 'mean9'),
               'cat_center_blend_width': ('blend_catboost', 'blend_radius')}
    qs = {}
    for name, (c, s) in configs.items():
        q = calibration_q(y[cal], centers_cal[c], scales_cal[s], .95)
        qs[name] = q
        oof[name][val] = bounds(centers_val[c], scales_val[s], q)
    assignment[val] = fold
    for name in names:
        row = dict(version=name, fold=fold, n=len(val), q=qs.get(name), **evaluate(y[val], oof[name][val]))
        records.append(row)
    print('Fold', fold, 'complete.', flush=True)

assert (assignment > 0).all()
folds = pd.DataFrame(records)
rows = []
for name in names:
    assert np.isfinite(oof[name]).all()
    rows.append(dict(version=name, **evaluate(y, oof[name]),
                     folds_below_90=int((folds.loc[folds.version == name, 'PICP_percent'] < 90).sum())))
summary = pd.DataFrame(rows)
summary.to_csv(OUT/'summary.csv', index=False, float_format='%.9f')
folds.to_csv(OUT/'folds.csv', index=False, float_format='%.9f')
predictions = pd.DataFrame(dict(sample_id=df.sample_id, fold=assignment,
                                 true_low=y[:,0], true_high=y[:,1]))
for name in names:
    predictions[name+'_low'] = oof[name][:,0]
    predictions[name+'_high'] = oof[name][:,1]
predictions.to_csv(OUT/'oof_predictions.csv', index=False, float_format='%.9f')
(OUT/'environment.json').write_text(json.dumps(dict(seed=seed, python=platform.python_version(),
    numpy=np.__version__, pandas=pd.__version__, catboost=catboost.__version__, sklearn=sklearn.__version__,
    train_rows=len(df), coverage=.95, folds=5), indent=2), encoding='utf-8')
print(summary.to_string(index=False), flush=True)
