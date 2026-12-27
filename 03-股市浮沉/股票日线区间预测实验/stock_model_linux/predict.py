#!/usr/bin/env python3
"""Reuse a trusted model.joblib produced by train.py in the same environment."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
# Also exposes CandidateModels for files created with `python train.py`.
from train import CandidateModels, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('outputs/model.joblib'))
    parser.add_argument('--test', type=Path, default=Path('data/test.csv'))
    parser.add_argument('--output', type=Path, default=Path('outputs/prediction_again.csv'))
    args = parser.parse_args()
    df = pd.read_csv(args.test)
    if df.sample_id.isna().any() or not df.sample_id.is_unique:
        raise ValueError('Missing or duplicate sample IDs')
    result = predict(joblib.load(args.model), df)
    if not np.isfinite(result).all() or (result[:, 0] > result[:, 1]).any():
        raise ValueError('Invalid predictions')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(sample_id=df.sample_id, pred_low=result[:, 0], pred_high=result[:, 1])).to_csv(
        args.output, index=False, float_format='%.6f')
    print(f'Saved {len(df)} predictions to {args.output}')


if __name__ == '__main__':
    main()
