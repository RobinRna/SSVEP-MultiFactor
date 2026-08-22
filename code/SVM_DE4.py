import math
from typing import Any
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_PARAM_GRIDS: list[dict[str, list[Any]]] = [
    {
        'kernel': ['rbf'],
        'C': [1.0, 3.0, 10.0, 30.0, 100.0],
        'gamma': ['scale', 0.25, 0.5, 2.0],
        'class_weight': [None],
    },
    {'kernel': ['linear'], 'C': [0.01, 0.1, 1.0, 10.0], 'class_weight': [None]},
]
METHOD_SPEC = {
    'METHOD_NAME': 'SVM-DE4',
    'MODEL_NAME': 'SVM with FFT real/imag + DE4',
    'METHOD_KIND': 'SVM',
    'DE_SCHEME': 'DE4',
    'CONFIG_OVERRIDES': {'ML_FILTER_LOW_HZ': 4.0, 'ML_FILTER_HIGH_HZ': 55.0, 'FFT_LOW_HZ': 5.0, 'FFT_HIGH_HZ': 55.0},
}
BASE_CONFIG: dict[str, Any] = {
    'SAMPLING_RATE': 300,
    'NUM_CLASSES': 4,
    'TRIAL_SECONDS': 6.0,
    'WINDOW_SECONDS': 1.0,
    'ITR_TRIAL_SECONDS': 6.0,
    'FILTER_ORDER': 4,
    'ML_FILTER_LOW_HZ': 4.0,
    'ML_FILTER_HIGH_HZ': 55.0,
    'FFT_LOW_HZ': 5.0,
    'FFT_HIGH_HZ': 55.0,
    'FFT_N_SECONDS': 6.0,
    'POWER_EPS': 1e-20,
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
DE_SCHEMES: dict[str, list[list[float]]] = {
    'DE1': [
        [4.0, 8.0],
        [8.0, 13.0],
        [13.0, 30.0],
        [30.0, 45.0],
    ],
    'DE2': [
        [10.0, 10.5],
        [11.0, 11.5],
        [12.0, 12.5],
        [13.0, 13.5],
    ],
    'DE3': [
        [10.0, 10.5],
        [11.0, 11.5],
        [12.0, 12.5],
        [13.0, 13.5],
        [20.25, 20.75],
        [22.25, 22.75],
        [24.25, 24.75],
        [26.25, 26.75],
        [30.5, 31.0],
        [33.5, 34.0],
        [36.5, 37.0],
        [39.5, 40.0],
    ],
    'DE4': [
        [4.0, 8.0],
        [8.0, 13.0],
        [13.0, 30.0],
        [30.0, 45.0],
        [10.0, 10.5],
        [11.0, 11.5],
        [12.0, 12.5],
        [13.0, 13.5],
        [20.25, 20.75],
        [22.25, 22.75],
        [24.25, 24.75],
        [26.25, 26.75],
        [30.5, 31.0],
        [33.5, 34.0],
        [36.5, 37.0],
        [39.5, 40.0],
    ],
}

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

def prepare_signal_bank(clean_trials: np.ndarray, combo: str, cfg: dict[str, Any]) -> np.ndarray:
    X = select_channels(clean_trials, combo, cfg)
    X = zscore_trial_channels(X, float(cfg['ZSCORE_EPS']))
    return bandpass_bank(X, float(cfg['ML_FILTER_LOW_HZ']), float(cfg['ML_FILTER_HIGH_HZ']), cfg)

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

def fft_de_features(samples: np.ndarray, de_bands: list[list[float]], cfg: dict[str, Any]) -> np.ndarray:
    fs = int(cfg['SAMPLING_RATE'])
    n_fft = int(round(float(cfg['FFT_N_SECONDS']) * fs))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    fft_mask = (freqs >= float(cfg['FFT_LOW_HZ'])) & (freqs <= float(cfg['FFT_HIGH_HZ']))
    features: list[np.ndarray] = []
    eps = float(cfg['POWER_EPS'])
    for sample in samples:
        per_channel: list[np.ndarray] = []
        for channel in sample:
            spec = np.fft.rfft(channel, n=n_fft) / float(channel.size)
            psd = np.abs(spec) ** 2
            de_values = []
            for low, high in de_bands:
                mask = (freqs >= float(low)) & (freqs <= float(high))
                power = float(np.sum(psd[mask])) if np.any(mask) else 0.0
                de_values.append(math.log(power + eps))
            per_channel.append(np.concatenate([np.real(spec)[fft_mask], np.imag(spec)[fft_mask], np.asarray(de_values, dtype=np.float64)]))
        features.append(np.concatenate(per_channel))
    return np.asarray(features, dtype=np.float32)

def build_model(params: dict[str, Any], seed: int):
    kernel = str(params['kernel'])
    kwargs: dict[str, Any] = {'kernel': kernel, 'C': float(params['C']), 'probability': False, 'decision_function_shape': 'ovr', 'class_weight': params.get('class_weight'), 'random_state': int(seed)}
    if kernel in {'rbf', 'poly', 'sigmoid'}:
        kwargs['gamma'] = params.get('gamma', 'scale')
    if kernel == 'poly':
        kwargs['degree'] = int(params.get('degree', 3))
    return Pipeline([('scaler', StandardScaler()), ('svc', SVC(**kwargs))])

def predict_scores(model: Any, X: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    raw = model.decision_function(X)
    if raw.ndim == 1:
        raw = np.vstack([-raw, raw]).T
    classes = model.named_steps['svc'].classes_
    aligned = np.full((len(X), int(cfg['NUM_CLASSES'])), -1000000000.0, dtype=np.float64)
    for col, cls in enumerate(classes):
        aligned[:, int(cls)] = raw[:, col]
    return aligned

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

def train_and_evaluate_fold(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, test_meta: pd.DataFrame, params: dict[str, Any], seed: int, cfg: dict[str, Any] | None=None):
    local_cfg = merge_dict(BASE_CONFIG, METHOD_SPEC.get('CONFIG_OVERRIDES'))
    if cfg is not None:
        local_cfg = merge_dict(local_cfg, cfg)
    model = build_model(params, int(seed))
    model.fit(np.asarray(X_train, dtype=np.float32), np.asarray(y_train, dtype=np.int64))
    scores = predict_scores(model, np.asarray(X_test, dtype=np.float32), local_cfg)
    metrics, sample_predictions, trial_predictions = metric_bundle(test_meta.reset_index(drop=True), np.asarray(y_test, dtype=np.int64), scores, 'window', local_cfg)
    return {'model': model, 'metrics': metrics, 'sample_predictions': sample_predictions, 'trial_predictions': trial_predictions, 'scores': scores}
