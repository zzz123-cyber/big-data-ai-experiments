#!/usr/bin/env python3
"""CPU stock interval prediction; Python 3.11/3.12. See README.md."""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIELDS = ('open', 'high', 'low', 'close')
FEATURE_COLUMNS = [f'day{d}_{v}' for d in range(1, 10) for v in FIELDS]
REF = (1.104245, 1.127963, 39.065748)


def evaluate(y, bounds):
    """PPT metrics: MAE/MAPE are on midpoint, PICP covers BOTH endpoints."""
    m, p = y.mean(axis=1), bounds.mean(axis=1)
    w, pw = np.diff(y, axis=1).ravel(), np.diff(bounds, axis=1).ravel()
    mae = float(np.mean(np.abs(m-p)))
    mape = float(100*np.mean(np.abs(m-p)/m))
    picp = float(100*np.mean((bounds[:, 0] <= y[:, 0]) & (bounds[:, 1] >= y[:, 1])))
    ws = float(100*np.mean(2*np.abs(pw-w)/(pw+w+1e-12)))
    score = 0.0
    if picp >= 90:
        score = float(100*(REF[0]/max(mae, 1e-12))**.35
                      *(REF[1]/max(mape, 1e-12))**.15
                      *(min(picp, 95)/95)**.35*(REF[2]/max(ws, 1e-12))**.15)
    return dict(MAE=mae, MAPE_percent=mape, PICP_percent=picp,
                WSMAPE_percent=ws, Score=score)


def features(df):
    a = df[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(-1, 9, 4)
    close = a[:, -1, 3]
    z = a/close[:, None, None]
    o, h, l, c = [z[:, :, k] for k in range(4)]
    span = h-l
    returns = np.diff(c, axis=1)
    data = {}
    for d in range(9):
        for j, field in enumerate(FIELDS):
            data[f'd{d+1}_{field}_pct'] = 100*(z[:, d, j]-1)
        data[f'd{d+1}_range_pct'] = 100*span[:, d]
        data[f'd{d+1}_body_pct'] = 100*(c[:, d]-o[:, d])
        data[f'd{d+1}_close_location'] = (c[:, d]-l[:, d])/np.maximum(span[:, d], 1e-8)
    for k in (3, 5, 9):
        data[f'range_mean_{k}'] = 100*span[:, -k:].mean(axis=1)
        data[f'range_std_{k}'] = 100*span[:, -k:].std(axis=1)
        data[f'close_mean_{k}'] = 100*(c[:, -k:].mean(axis=1)-1)
        data[f'close_std_{k}'] = 100*c[:, -k:].std(axis=1)
        data[f'momentum_{k}'] = 100*(c[:, -1]-c[:, -k])
    data['return_std'] = 100*returns.std(axis=1)
    data['absolute_return_mean'] = 100*np.abs(returns).mean(axis=1)
    data['last_gap'] = 100*(o[:, -1]-c[:, -2])
    data['range_ratio_3_9'] = span[:, -3:].mean(axis=1)/np.maximum(span.mean(axis=1), 1e-8)
    x = pd.DataFrame(data, index=df.index).to_numpy()
    weights = .8**np.arange(8, -1, -1)
    raw_scales = dict(
        mean9=span.mean(axis=1)*close,
        mean3=span[:, -3:].mean(axis=1)*close,
        ewma=(span@weights/weights.sum())*close)
    raw_scales = {k: np.maximum(v, .001*close) for k, v in raw_scales.items()}
    return x, close, raw_scales, list(data)


class CandidateModels:
    """Fold-local preprocessing and two shallow, regularized boosting models."""
    def __init__(self, seed, threads, iterations):
        self.seed, self.threads, self.iterations = seed, threads, iterations

    def fit(self, df, y):
        x, c, _, names = features(df)
        target = 100*(y.mean(axis=1)/c-1)
        weights = (c/c.mean())**.7
        self.feature_names = names
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=1000))
        self.ridge.fit(x, target, ridge__sample_weight=weights)
        settings = dict(iterations=self.iterations, depth=3, learning_rate=.025,
                        l2_leaf_reg=30, random_seed=self.seed, thread_count=self.threads,
                        verbose=False, allow_writing_files=False)
        self.center = CatBoostRegressor(loss_function='MAE', **settings)
        self.center.fit(x, target, sample_weight=weights)
        # Radius around last close; the separate calibration corrects for the chosen center.
        radius = 100*np.maximum(c-y[:, 0], y[:, 1]-c)/c
        self.radius = CatBoostRegressor(loss_function='Quantile:alpha=0.8', **settings)
        self.radius.fit(x, radius)
        return self

    def predict(self, df):
        x, c, scales, _ = features(df)
        ridge = c*(1+self.ridge.predict(x)/100)
        cat = c*(1+self.center.predict(x)/100)
        centers = dict(last_close=c, ridge=ridge, catboost=cat,
                       blend_ridge=.75*c+.25*ridge, blend_catboost=.75*c+.25*cat)
        learned = np.maximum(self.radius.predict(x)*c/100, .001*c)
        scales['catboost_radius'] = learned
        scales['blend_radius'] = .5*learned+.5*scales['mean9']
        return centers, scales


def calibration_q(y, center, scale, coverage):
    residuals = np.maximum(center-y[:, 0], y[:, 1]-center)/scale
    rank = math.ceil((len(y)+1)*coverage)
    if rank > len(y):
        raise ValueError('Calibration set too small for requested coverage.')
    return max(float(np.sort(residuals)[rank-1]), 1e-8)


def bounds(center, scale, q):
    half = q*scale
    # Keep midpoint positive without silently allowing inverted intervals.
    center = np.maximum(center, 1e-8)
    return np.column_stack((np.maximum(center-half, 0), center+half))


def select_configuration(df, y, args, seed):
    """Selection sees development labels only; never calibration/outer validation."""
    oof_centers, oof_scales = {}, {}
    for fold, (tr, va) in enumerate(KFold(4, shuffle=True, random_state=seed).split(df)):
        model = CandidateModels(seed+fold, args.threads, args.iterations).fit(df.iloc[tr], y[tr])
        centers, scales = model.predict(df.iloc[va])
        for key, val in centers.items():
            oof_centers.setdefault(key, np.zeros(len(df)))[va] = val
        for key, val in scales.items():
            oof_scales.setdefault(key, np.zeros(len(df)))[va] = val
    rows = []
    for ck, center in oof_centers.items():
        for sk, scale in oof_scales.items():
            q = calibration_q(y, center, scale, args.coverage)
            rows.append(dict(center=ck, scale=sk, q=q, **evaluate(y, bounds(center, scale, q))))
    table = pd.DataFrame(rows).sort_values('Score', ascending=False).reset_index(drop=True)
    best = table.iloc[0]
    simple = table[(table.center == 'last_close') & (table.scale == 'mean9')].iloc[0]
    # Avoid selecting complexity for a less-than-1% estimated score gain.
    if simple.Score >= .99*best.Score:
        best = simple
    return str(best.center), str(best.scale), table


def fit_calibrated(df, y, args, seed):
    dev, cal = train_test_split(np.arange(len(df)), test_size=.2, random_state=seed)
    ck, sk, selection = select_configuration(df.iloc[dev], y[dev], args, seed)
    model = CandidateModels(seed, args.threads, args.iterations).fit(df.iloc[dev], y[dev])
    centers, scales = model.predict(df.iloc[cal])
    q = calibration_q(y[cal], centers[ck], scales[sk], args.coverage)
    base_q = calibration_q(y[cal], centers['last_close'], scales['mean9'], args.coverage)
    return dict(model=model, center=ck, scale=sk, q=q, baseline_q=base_q,
                dev=dev, cal=cal, selection=selection, coverage=args.coverage)


def predict(bundle, df, baseline=False):
    centers, scales = bundle['model'].predict(df)
    ck = 'last_close' if baseline else bundle['center']
    sk = 'mean9' if baseline else bundle['scale']
    q = bundle['baseline_q'] if baseline else bundle['q']
    return bounds(centers[ck], scales[sk], q)


def check_data(train, test, template):
    needed = ['sample_id']+FEATURE_COLUMNS
    for name, df in [('train', train), ('test', test)]:
        missing = set(needed)-set(df.columns)
        if missing:
            raise ValueError(f'{name}: missing columns {sorted(missing)}')
        if df.sample_id.isna().any() or not df.sample_id.is_unique:
            raise ValueError(f'{name}: missing/duplicate IDs')
        a = df[FEATURE_COLUMNS].to_numpy(float).reshape(-1, 9, 4)
        if not np.isfinite(a).all() or (a <= 0).any():
            raise ValueError(f'{name}: nonfinite or nonpositive prices')
        if ((a[:, :, 2] > a[:, :, 0]) | (a[:, :, 2] > a[:, :, 3]) |
            (a[:, :, 1] < a[:, :, 0]) | (a[:, :, 1] < a[:, :, 3])).any():
            raise ValueError(f'{name}: invalid OHLC relationships')
    y = train[['target_low', 'target_high']].to_numpy(float)
    if not np.isfinite(y).all() or (y <= 0).any() or (y[:, 0] > y[:, 1]).any():
        raise ValueError('Invalid targets')
    if 'target_midpoint' in train and not np.allclose(train.target_midpoint, y.mean(axis=1), atol=1e-6):
        raise ValueError('Midpoint target inconsistent with low/high')
    if set(train.sample_id) & set(test.sample_id):
        raise ValueError('Train/test IDs overlap')
    if template.columns.tolist() != ['sample_id', 'pred_low', 'pred_high']:
        raise ValueError('Incorrect submission columns')
    if not template.sample_id.is_unique or set(template.sample_id) != set(test.sample_id):
        raise ValueError('Submission IDs do not match test')
    return y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('data'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs'))
    p.add_argument('--seed', type=int, default=20261101)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--iterations', type=int, default=400)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--coverage', type=float, default=.95)
    p.add_argument('--skip-cv', action='store_true', help='Skip outer evaluation; still select/calibrate final model')
    args = p.parse_args()
    if not .90 <= args.coverage < .99 or args.folds < 2 or args.iterations < 1 or args.threads < 1:
        p.error('Use coverage in [0.90,0.99), folds>=2, iterations>=1, threads>=1')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train, test, template = [pd.read_csv(args.data_dir/name) for name in
                             ('train.csv', 'test.csv', 'sample_submission.csv')]
    y = check_data(train, test, template)
    summary = dict(seed=args.seed, coverage=args.coverage, train_rows=len(train), test_rows=len(test),
                   python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                   args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   source_hashes={name: hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()
                                  for name in ('train.csv', 'test.csv', 'sample_submission.csv')})
    if not args.skip_cv:
        oof, base = np.zeros_like(y), np.zeros_like(y)
        fold_ids, rows = np.zeros(len(train), dtype=int), []
        for fold, (tr, va) in enumerate(KFold(args.folds, shuffle=True, random_state=args.seed).split(train), 1):
            print(f'Outer fold {fold}/{args.folds}: selecting and calibrating...', flush=True)
            bundle = fit_calibrated(train.iloc[tr], y[tr], args, args.seed+100*fold)
            oof[va], base[va] = predict(bundle, train.iloc[va]), predict(bundle, train.iloc[va], True)
            fold_ids[va] = fold
            row = dict(fold=fold, center=bundle['center'], scale=bundle['scale'], q=bundle['q'],
                       train_n=len(bundle['dev']), calibration_n=len(bundle['cal']), validation_n=len(va),
                       **evaluate(y[va], oof[va]))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        summary['nested_cv'] = evaluate(y, oof)
        summary['baseline_same_splits'] = evaluate(y, base)
        summary['folds_below_90_percent'] = sum(r['PICP_percent'] < 90 for r in rows)
        pd.DataFrame(rows).to_csv(args.output_dir/'fold_metrics.csv', index=False)
        pd.DataFrame(dict(sample_id=train.sample_id, fold=fold_ids, true_low=y[:, 0], true_high=y[:, 1],
                          pred_low=oof[:, 0], pred_high=oof[:, 1], baseline_low=base[:, 0], baseline_high=base[:, 1]))\
            .to_csv(args.output_dir/'oof_predictions.csv', index=False)
    print('Selecting and calibrating final model...', flush=True)
    final = fit_calibrated(train, y, args, args.seed)
    final['selection'].to_csv(args.output_dir/'development_comparison.csv', index=False)
    prediction = predict(final, test)
    if not np.isfinite(prediction).all() or (prediction[:, 0] > prediction[:, 1]).any():
        raise ValueError('Invalid prediction bounds')
    prediction_frame = pd.DataFrame(dict(sample_id=test.sample_id, pred_low=prediction[:, 0], pred_high=prediction[:, 1]))
    submission = template[['sample_id']].merge(prediction_frame, on='sample_id', how='left', validate='one_to_one')
    submission.to_csv(args.output_dir/'sample_submission.csv', index=False, float_format='%.6f')
    reread = pd.read_csv(args.output_dir/'sample_submission.csv')
    if reread.isna().any().any() or reread.sample_id.tolist() != template.sample_id.tolist():
        raise ValueError('Export verification failed')
    summary['final_model'] = dict(center=final['center'], scale=final['scale'], q=final['q'],
                                  development_n=len(final['dev']), calibration_n=len(final['cal']))
    joblib.dump(final, args.output_dir/'model.joblib')
    restored = joblib.load(args.output_dir/'model.joblib')
    if not np.allclose(predict(restored, test), prediction):
        raise ValueError('Model serialization check failed')
    roles = np.full(len(train), 'development', dtype=object)
    roles[final['cal']] = 'calibration'
    pd.DataFrame(dict(sample_id=train.sample_id, role=roles)).to_csv(args.output_dir/'final_split.csv', index=False)
    (args.output_dir/'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f'Done. Submission: {args.output_dir / "sample_submission.csv"}', flush=True)


if __name__ == '__main__':
    main()
