"""共同数据、划分、计分和源域解码器。"""
import json
import os
import random
from copy import deepcopy
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import torch

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(2)

def configure(settings=None):
    """读取实验配置。"""
    global SETTINGS, SOURCE, TARGET, SEED
    if settings is None:
        path = Path(os.environ.get('BCI_CONFIG_PATH', ROOT / 'configs/experiment.json'))
        settings = json.loads(path.read_text(encoding='utf-8'))
    settings = deepcopy(settings)
    SETTINGS = settings
    SOURCE, TARGET, SEED = str(settings['source_date']), str(settings['target_date']), settings['training_seed']

configure()

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def windows(xs, ys=None, lag=4, dtype=np.float32):
    features, targets = [], []
    for i, x in enumerate(xs):
        features.append(np.stack([x[t-lag+1:t+1].reshape(-1) for t in range(lag-1, len(x))]))
        if ys is not None:
            targets.append(ys[i][lag-1:])
    return np.concatenate(features).astype(dtype), np.concatenate(targets) if ys is not None else None

def fit_ridge_trials(features, labels, directory, window_dtype=np.float32):
    # Wiener解码器的正则化系数由源域trial内交叉验证选择，随后用全部源域训练trial拟合。
    candidates = np.logspace(1, 5, 20)
    folds = []
    for train, valid in KFold(4, shuffle=False).split(features):
        x, y = windows([features[i] for i in train], [labels[i] for i in train], dtype=window_dtype)
        vx, vy = windows([features[i] for i in valid], [labels[i] for i in valid], dtype=window_dtype)
        x = np.c_[np.ones(len(x)), x].astype(np.float64)
        vx = np.c_[np.ones(len(vx)), vx].astype(np.float64)
        folds.append((x.T @ x, x.T @ y, vx, vy))

    def fit(gram, rhs, c):
        penalty = c * np.eye(len(gram))
        penalty[0, 0] = 0
        return solve(gram + penalty, rhs, assume_a='pos')

    records = []
    for c in candidates:
        scores = [float(r2_score(y, x @ fit(g, b, c))) for g, b, x, y in folds]
        records.append(dict(regularization=float(c), fold_r2=scores, mean_r2=float(np.mean(scores))))
    best = max(records, key=lambda r: r['mean_r2'])
    x, y = windows(features, labels, dtype=window_dtype)
    x = np.c_[np.ones(len(x)), x].astype(np.float64)
    decoder = fit(x.T @ x, x.T @ y, best['regularization'])
    np.save(directory / 'source_decoder.npy', decoder)
    write_json(directory / 'source_decoder_cv.json', dict(candidates=records,
        selected_regularization=best['regularization'], trials=len(features), windows=len(y),
        lag=4))
    return decoder

def load_data(date, labels=True, dtype=np.float32):
    with np.load(ROOT / 'data' / f'{date}.npz') as data:
        cuts = np.cumsum(data['lengths'])[:-1]
        spikes = [x.astype(dtype) for x in np.split(data['spikes'], cuts)]
        velocities = [y.astype(dtype) for y in np.split(data['velocities'], cuts)] if labels else None
        return spikes, velocities, data['train_indices'].copy(), data['holdout_indices'].copy()

def common_ids():
    spikes, _, _, indices = load_data(TARGET, labels=False)
    return (np.concatenate([np.full(len(spikes[i])-5, i) for i in indices]),
            np.concatenate([np.arange(5, len(spikes[i])) for i in indices]))

def truth():
    _, labels, _, test = load_data(TARGET)
    return np.concatenate([labels[i][5:] for i in test]).astype(np.float64)

def subset(seed):
    return SETTINGS['trial_indices'][str(seed)]

def save_predictions(path, prediction, step):
    target = truth()
    prediction = np.asarray(prediction, dtype=np.float64)
    trials, times = common_ids()
    score = float(r2_score(target, prediction))
    np.savez_compressed(path, targets=target, preds=prediction, trial_indices=trials,
                        time_bins=times, step=step, r2=score)
    return score
