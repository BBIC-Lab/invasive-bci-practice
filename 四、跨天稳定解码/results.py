"""读取训练结束后保存的成绩和预测。"""
import json
import numpy as np
import common as c

METHODS = ['CycleGAN', 'NoMAD', 'PDA', 'FDA']


def save_comparison(directory):
    rows, targets, predictions = load_comparison(directory)
    c.write_json(directory / 'comparison.json', dict(methods=rows, experiment=c.SETTINGS))
    for row in rows:
        suffix = f" ± {row['std']:.4f}" if row['std'] is not None else ''
        print(f"{row['method']:10s} {row['mean']:.4f}{suffix}")
    return rows, targets, predictions


def load_comparison(directory, names=METHODS):
    rows = [json.loads((directory / name / 'summary.json').read_text(encoding='utf-8'))
            for name in names]
    c.configure(rows[0]['experiment'])
    seed = min(record['subset_seed'] for record in rows[0]['records'])
    targets, predictions = None, {}
    for name in names:
        with np.load(directory / name / f'subset_{seed}/final_predictions.npz') as data:
            if targets is None:
                targets = data['targets'].copy()
            predictions[name] = data['preds'].copy()
    return rows, targets, predictions
