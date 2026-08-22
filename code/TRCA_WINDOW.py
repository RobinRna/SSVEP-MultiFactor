import math
from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from scipy import linalg, signal
from sklearn.metrics import accuracy_score

MODEL_PARAM_GRIDS: list[dict[str, list[Any]]] = [
    {
        'ensemble': [False, True],
        'reg': [0.0001, 0.001, 0.01],
        'n_components': [1, 2],
        'template_mode': ['mean'],
        'component_score_mode': ['joint_flat', 'mean_component'],
        'smooth_win': [3, 5],
    },
]
METHOD_SPEC = {
    'METHOD_NAME': 'TRCA_WINDOW',
    'MODEL_NAME': 'Task-Related Component Analysis (six non-overlapping 1 s windows)',
    'METHOD_KIND': 'TRCA',
    'CONFIG_OVERRIDES': {'CCA_FILTER_LOW_HZ': 6.0, 'CCA_FILTER_HIGH_HZ': 45.0},
}
BASE_CONFIG: dict[str, Any] = {
    'SAMPLING_RATE': 300,
    'NUM_CLASSES': 4,
    'TRIAL_SECONDS': 6.0,
    'WINDOW_SECONDS': 1.0,
    'ITR_TRIAL_SECONDS': 6.0,
    'FILTER_ORDER': 4,
    'CCA_FILTER_LOW_HZ': 6.0,
    'CCA_FILTER_HIGH_HZ': 45.0,
    'ML_FILTER_LOW_HZ': 4.0,
    'ML_FILTER_HIGH_HZ': 55.0,
    'ZSCORE_EPS': 1e-08,
    'SCALP_CHANNEL_INDEX_MAP': {
        'P3': 0,
        'C3': 1,
        'F3': 2,
        'Fz': 3,
        'F4': 4,
        'C4': 5,
        'P4': 6,
        'Cz': 7,
        'Fp1': 10,
        'Fp2': 11,
        'T3': 12,
        'T5': 13,
        'O1': 14,
        'O2': 15,
        'F7': 18,
        'F8': 19,
        'T6': 22,
        'T4': 23,
    },
}
CHANNEL_COMBINATIONS: dict[str, list[str]] = {'C': ['O1', 'O2', 'P3', 'P4', 'T5', 'T6']}

def merge_dict(base: dict[str, Any], update: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(base)
    if update:
        out.update(update)
    return out

def folds_5cv_tt() -> list[dict[str, Any]]:
    groups = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    all_blocks = set(range(1, 11))
    return [{'fold': i, 'test_blocks': test_blocks, 'train_blocks': sorted(all_blocks.difference(test_blocks))} for i, test_blocks in enumerate(groups, start=1)]

def scalp_names(cfg: dict[str, Any]) -> list[str]:
    return list(cfg['SCALP_CHANNEL_INDEX_MAP'].keys())

def zscore_trial_channels(X: np.ndarray, eps: float) -> np.ndarray:
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((X - mean) / std).astype(np.float32)

def bandpass_bank(X: np.ndarray, low: float, high: float, cfg: dict[str, Any]) -> np.ndarray:
    fs = float(cfg['SAMPLING_RATE'])
    high = min(float(high), fs / 2.0 - 0.001)
    if not 0 < float(low) < high:
        raise ValueError(f'Invalid bandpass: {low}-{high}')
    sos = signal.butter(int(cfg['FILTER_ORDER']), [float(low), high], btype='bandpass', fs=fs, output='sos')
    return signal.sosfiltfilt(sos, X, axis=-1).astype(np.float32)

def select_channels(clean_trials: np.ndarray, combo: str, cfg: dict[str, Any]) -> np.ndarray:
    names = scalp_names(cfg)
    lookup = {name: idx for idx, name in enumerate(names)}
    selected = CHANNEL_COMBINATIONS[combo]
    missing = [name for name in selected if name not in lookup]
    if missing:
        raise KeyError(f'Selected channels missing from scalp bank: {missing}')
    return clean_trials[:, [lookup[name] for name in selected], :].astype(np.float32, copy=False)

def prepare_signal_bank(clean_trials: np.ndarray, combo: str, method_kind: str, cfg: dict[str, Any]) -> np.ndarray:
    X = select_channels(clean_trials, combo, cfg)
    X = zscore_trial_channels(X, float(cfg['ZSCORE_EPS']))
    if method_kind in {'RF', 'SVM'}:
        return bandpass_bank(X, float(cfg['ML_FILTER_LOW_HZ']), float(cfg['ML_FILTER_HIGH_HZ']), cfg)
    if method_kind in {'CCA', 'RCCA', 'TRCA'}:
        return bandpass_bank(X, float(cfg['CCA_FILTER_LOW_HZ']), float(cfg['CCA_FILTER_HIGH_HZ']), cfg)
    if method_kind == 'FBCCA':
        return X
    raise ValueError(f'Unsupported method kind: {method_kind}')

def window_slices(cfg: dict[str, Any]) -> list[tuple[int, int, int]]:
    fs = int(cfg['SAMPLING_RATE'])
    win = int(round(float(cfg['WINDOW_SECONDS']) * fs))
    total = int(round(float(cfg['TRIAL_SECONDS']) * fs))
    if total % win != 0:
        raise ValueError('TRIAL_SECONDS must be divisible by WINDOW_SECONDS for non-overlap windows')
    return [(i + 1, i * win, (i + 1) * win) for i in range(total // win)]

def sample_bank(signal_bank: np.ndarray, trial_meta: pd.DataFrame, mode: str, cfg: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    if mode == 'fulltrial':
        meta = trial_meta.copy().reset_index(drop=True)
        meta['sample_id'] = meta['trial_id']
        meta['window_index'] = 0
        meta['start_sample'] = 0
        meta['end_sample'] = signal_bank.shape[-1]
        return (signal_bank.astype(np.float32, copy=False), meta)
    if mode != 'window':
        raise ValueError(f'Unknown evaluation mode: {mode}')
    X_rows: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for trial_idx, trial_row in trial_meta.reset_index(drop=True).iterrows():
        for win_idx, start, stop in window_slices(cfg):
            X_rows.append(signal_bank[trial_idx, :, start:stop])
            row = dict(trial_row)
            row.update({'sample_id': f"{trial_row['trial_id']}_w{win_idx}", 'window_index': int(win_idx), 'start_sample': int(start), 'end_sample': int(stop)})
            rows.append(row)
    return (np.stack(X_rows).astype(np.float32), pd.DataFrame(rows))

def smooth_time_axis(samples: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 1:
        return np.asarray(samples, dtype=np.float64)
    if window % 2 == 0:
        raise ValueError(f'smooth_win must be odd, got {window}')
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return signal.convolve(np.asarray(samples, dtype=np.float64), kernel.reshape((1,) * (samples.ndim - 1) + (-1,)), mode='same')

@dataclass
class TRCAModel:
    templates: np.ndarray
    filters: list[np.ndarray]
    ensemble_filter: np.ndarray

def fit_trca(train_trials: np.ndarray, train_labels: np.ndarray, params: dict[str, Any], cfg: dict[str, Any]) -> TRCAModel:
    n_classes = int(cfg['NUM_CLASSES'])
    n_components = max(1, int(params.get('n_components', 1)))
    reg = float(params.get('reg', 1e-06))
    templates: list[np.ndarray] = []
    filters: list[np.ndarray] = []
    for cls in range(n_classes):
        Xc = train_trials[train_labels == cls].astype(np.float64)
        if len(Xc) < 2:
            raise ValueError(f'TRCA requires at least 2 training trials for class {cls}')
        Xc = Xc - Xc.mean(axis=2, keepdims=True)
        template_mode = str(params.get('template_mode', 'mean'))
        if template_mode == 'mean':
            templates.append(Xc.mean(axis=0))
        elif template_mode == 'median':
            templates.append(np.median(Xc, axis=0))
        else:
            raise ValueError(f'Unsupported template_mode: {template_mode}')
        Q = np.einsum('nct,ndt->cd', Xc, Xc)
        Xsum = Xc.sum(axis=0)
        S = Xsum @ Xsum.T - Q
        Q = 0.5 * (Q + Q.T) + reg * np.trace(Q) / max(Q.shape[0], 1) * np.eye(Q.shape[0])
        S = 0.5 * (S + S.T)
        try:
            vals, vecs = linalg.eigh(S, Q, check_finite=False)
            order = np.argsort(vals)[::-1]
            k = min(n_components, vecs.shape[1])
            W = vecs[:, order[:k]]
        except linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(np.linalg.pinv(Q) @ S)
            order = np.argsort(vals.real)[::-1]
            k = min(n_components, vecs.shape[1])
            W = vecs[:, order[:k]].real
        filters.append(np.asarray(W, dtype=np.float64))
    ensemble_filter = np.concatenate(filters, axis=1)
    return TRCAModel(np.stack(templates), filters, ensemble_filter)

def corr_flat(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64).reshape(-1)
    b = np.asarray(B, dtype=np.float64).reshape(-1)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if denom < 1e-12 else float(np.dot(a, b) / denom)

def predict_trca_scores(model: TRCAModel, samples: np.ndarray, sample_meta: pd.DataFrame, params: dict[str, Any], cfg: dict[str, Any]) -> np.ndarray:
    ensemble = bool(params.get('ensemble', True))
    scores = np.zeros((len(samples), int(cfg['NUM_CLASSES'])), dtype=np.float64)
    for i, sample in enumerate(samples):
        start = int(sample_meta.iloc[i]['start_sample'])
        stop = int(sample_meta.iloc[i]['end_sample'])
        for cls in range(int(cfg['NUM_CLASSES'])):
            template = model.templates[cls, :, start:stop]
            W = model.ensemble_filter if ensemble else model.filters[cls]
            sample_smoothed = smooth_time_axis(sample[None, ...], int(params.get('smooth_win', 1)))[0]
            template_smoothed = smooth_time_axis(template[None, ...], int(params.get('smooth_win', 1)))[0]
            projected_sample = W.T @ sample_smoothed
            projected_template = W.T @ template_smoothed
            component_mode = str(params.get('component_score_mode', 'joint_flat'))
            if component_mode == 'joint_flat':
                scores[i, cls] = corr_flat(projected_sample, projected_template)
            elif component_mode == 'mean_component':
                component_corrs = [corr_flat(projected_sample[j], projected_template[j]) for j in range(projected_sample.shape[0])]
                scores[i, cls] = float(np.mean(component_corrs))
            else:
                raise ValueError(f'Unsupported component_score_mode: {component_mode}')
    return scores

def calculate_itr(n_classes: int, accuracy: float, seconds: float) -> float:
    if accuracy <= 1.0 / n_classes:
        return 0.0
    if accuracy >= 1.0:
        return float(math.log2(n_classes) * 60.0 / seconds)
    bits = math.log2(n_classes) + accuracy * math.log2(accuracy) + (1.0 - accuracy) * math.log2((1.0 - accuracy) / (n_classes - 1.0))
    return float(bits * 60.0 / seconds)

def aggregate_trial_predictions(sample_meta: pd.DataFrame, true_labels: np.ndarray, scores: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    local_meta = sample_meta.reset_index(drop=True)
    for trial_id, grp in local_meta.groupby('trial_id', sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        labels = true_labels[idx]
        if len(np.unique(labels)) != 1:
            raise ValueError(f'Inconsistent labels in trial {trial_id}')
        mean_score = np.mean(scores[idx], axis=0)
        pred = int(np.argmax(mean_score))
        row0 = grp.iloc[0]
        row = {'trial_id': str(trial_id), 'block': int(row0['block']), 'class_idx': int(labels[0]), 'pred_class': pred, 'correct': int(pred == int(labels[0])), 'n_windows': int(len(idx))}
        for cls, value in enumerate(mean_score):
            row[f'score_{cls}'] = float(value)
        rows.append(row)
        y_true.append(int(labels[0]))
        y_pred.append(pred)
    return (pd.DataFrame(rows), np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64))

def metric_bundle(sample_meta: pd.DataFrame, true_labels: np.ndarray, scores: np.ndarray, mode: str, cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    pred = np.argmax(scores, axis=1).astype(np.int64)
    sample_acc = float(accuracy_score(true_labels, pred))
    trial_df, y_trial, pred_trial = aggregate_trial_predictions(sample_meta, true_labels, scores)
    trial_acc = float(accuracy_score(y_trial, pred_trial))
    sample_df = sample_meta.copy().reset_index(drop=True)
    sample_df['true_class'] = true_labels.astype(int)
    sample_df['pred_class'] = pred.astype(int)
    sample_df['correct'] = (true_labels == pred).astype(int)
    for cls in range(scores.shape[1]):
        sample_df[f'score_{cls}'] = scores[:, cls]
    metrics = {'n_test_samples': int(len(true_labels)), 'n_test_trials': int(len(y_trial)), 'test_acc_sample': sample_acc, 'test_acc_window': sample_acc if mode == 'window' else float('nan'), 'test_acc_trial': trial_acc, 'test_itr_window_diagnostic': calculate_itr(int(cfg['NUM_CLASSES']), sample_acc, float(cfg['WINDOW_SECONDS'])) if mode == 'window' else float('nan'), 'test_itr_trial': calculate_itr(int(cfg['NUM_CLASSES']), trial_acc, float(cfg['ITR_TRIAL_SECONDS']))}
    return (metrics, sample_df, trial_df)

def train_and_evaluate_fold(train_trials: np.ndarray, train_labels: np.ndarray, test_samples: np.ndarray, test_labels: np.ndarray, test_meta: pd.DataFrame, params: dict[str, Any], cfg: dict[str, Any] | None=None):
    local_cfg = merge_dict(BASE_CONFIG, METHOD_SPEC.get('CONFIG_OVERRIDES'))
    if cfg is not None:
        local_cfg = merge_dict(local_cfg, cfg)
    model = fit_trca(np.asarray(train_trials, dtype=np.float32), np.asarray(train_labels, dtype=np.int64), params, local_cfg)
    scores = predict_trca_scores(model, np.asarray(test_samples, dtype=np.float32), test_meta.reset_index(drop=True), params, local_cfg)
    mode = 'window'
    metrics, sample_predictions, trial_predictions = metric_bundle(test_meta.reset_index(drop=True), np.asarray(test_labels, dtype=np.int64), scores, mode, local_cfg)
    return {'model': model, 'metrics': metrics, 'sample_predictions': sample_predictions, 'trial_predictions': trial_predictions, 'scores': scores}
