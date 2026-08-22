import math
from typing import Any
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import accuracy_score

FBCCA_SUBBAND_SETS: list[list[list[float]]] = [
    [
        [6.0, 45.0],
        [14.0, 45.0],
        [22.0, 45.0],
        [30.0, 45.0],
    ],
]
MODEL_PARAM_GRIDS: list[dict[str, list[Any]]] = [
    {
        'n_harmonics': [2, 3],
        'fbcca_subbands': FBCCA_SUBBAND_SETS,
        'weight_a': [1.0, 1.25, 1.5],
        'weight_b': [0.0, 0.25],
        'cca_n_components': [1],
        'cca_score_mode': ['first'],
        'cca_reg': [1e-08],
        'smooth_win': [1, 3],
    },
]
METHOD_SPEC = {
    'METHOD_NAME': 'FBCCA_WINDOW',
    'MODEL_NAME': 'Filter-Bank Canonical Correlation Analysis (six non-overlapping 1 s windows)',
    'METHOD_KIND': 'FBCCA',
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
    'TARGET_FREQUENCIES': [10.25, 11.25, 12.25, 13.25],
    'FBCCA_SUBBANDS': [
        [6.0, 45.0],
        [14.0, 45.0],
        [22.0, 45.0],
        [30.0, 45.0],
    ],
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

def references(freq: float, n_samples: int, n_harmonics: int, cfg: dict[str, Any]) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / float(cfg['SAMPLING_RATE'])
    rows = []
    for harmonic in range(1, int(n_harmonics) + 1):
        angle = 2.0 * np.pi * harmonic * float(freq) * t
        rows.extend([np.sin(angle), np.cos(angle)])
    return np.asarray(rows, dtype=np.float64)

def inv_sqrt_psd(matrix: np.ndarray, eps: float=1e-10) -> np.ndarray:
    matrix = 0.5 * (matrix + matrix.T)
    vals, vecs = np.linalg.eigh(matrix)
    vals = np.maximum(vals, eps)
    return vecs * (1.0 / np.sqrt(vals)) @ vecs.T

def smooth_time_axis(samples: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 1:
        return np.asarray(samples, dtype=np.float64)
    if window % 2 == 0:
        raise ValueError(f'smooth_win must be odd, got {window}')
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return signal.convolve(np.asarray(samples, dtype=np.float64), kernel.reshape((1,) * (samples.ndim - 1) + (-1,)), mode='same')

def cca_correlations(X_ct: np.ndarray, Y_rt: np.ndarray, n_components: int=1, reg_x: float=1e-08, reg_y: float=1e-08) -> np.ndarray:
    X = np.asarray(X_ct, dtype=np.float64).T
    Y = np.asarray(Y_rt, dtype=np.float64).T
    X -= X.mean(axis=0, keepdims=True)
    Y -= Y.mean(axis=0, keepdims=True)
    sx = X.std(axis=0, keepdims=True)
    sy = Y.std(axis=0, keepdims=True)
    sx[sx < 1e-12] = 1.0
    sy[sy < 1e-12] = 1.0
    X /= sx
    Y /= sy
    denom = max(X.shape[0] - 1, 1)
    Cxx = X.T @ X / denom + float(reg_x) * np.eye(X.shape[1])
    Cyy = Y.T @ Y / denom + float(reg_y) * np.eye(Y.shape[1])
    Cxy = X.T @ Y / denom
    try:
        K = inv_sqrt_psd(Cxx) @ Cxy @ inv_sqrt_psd(Cyy)
        singular = np.linalg.svd(K, compute_uv=False)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros(max(1, int(n_components)), dtype=np.float64)
    k = min(max(1, int(n_components)), singular.size)
    result = np.zeros(max(1, int(n_components)), dtype=np.float64)
    if k:
        result[:k] = np.clip(np.nan_to_num(singular[:k]), 0.0, 1.0)
    return result

def aggregate_cca_correlations(corrs: np.ndarray, mode: str) -> float:
    corrs = np.asarray(corrs, dtype=np.float64)
    if mode == 'first':
        return float(corrs[0])
    if mode == 'mean':
        return float(np.mean(corrs))
    if mode == 'sum_sq':
        return float(np.sum(corrs * corrs))
    raise ValueError(f'Unsupported cca_score_mode: {mode}')

def predict_cca_like(samples: np.ndarray, params: dict[str, Any], method_kind: str, cfg: dict[str, Any]) -> np.ndarray:
    freqs = [float(x) for x in cfg['TARGET_FREQUENCIES']]
    n_harmonics = int(params.get('n_harmonics', 3))
    n_components = int(params.get('cca_n_components', 1))
    score_mode = str(params.get('cca_score_mode', 'first'))
    smooth_win = int(params.get('smooth_win', 1))
    samples_work = smooth_time_axis(samples, smooth_win)
    scores = np.zeros((len(samples_work), int(cfg['NUM_CLASSES'])), dtype=np.float64)
    ref_cache = {cls: smooth_time_axis(references(freq, samples_work.shape[-1], n_harmonics, cfg)[None, ...], smooth_win)[0] for cls, freq in enumerate(freqs)}
    base_reg = float(params.get('cca_reg', 1e-08))
    if method_kind == 'RCCA':
        base_reg = float(params.get('rcca_reg', 0.0001))
    if method_kind == 'FBCCA':
        raw_subbands = params.get('fbcca_subbands', cfg['FBCCA_SUBBANDS'])
        subbands = [tuple(map(float, band)) for band in raw_subbands]
        weights = np.asarray([(i + 1) ** (-float(params.get('weight_a', 1.25))) + float(params.get('weight_b', 0.25)) for i in range(len(subbands))], dtype=np.float64)
        filtered = [bandpass_bank(samples_work, low, high, cfg) for low, high in subbands]
        for sample_idx in range(len(samples_work)):
            for cls in range(int(cfg['NUM_CLASSES'])):
                band_scores = []
                for band_samples in filtered:
                    corrs = cca_correlations(band_samples[sample_idx], ref_cache[cls], n_components, base_reg, base_reg)
                    band_scores.append(aggregate_cca_correlations(corrs, score_mode))
                scores[sample_idx, cls] = float(np.dot(weights, np.square(np.asarray(band_scores))))
        return scores
    for sample_idx, sample in enumerate(samples_work):
        for cls in range(int(cfg['NUM_CLASSES'])):
            corrs = cca_correlations(sample, ref_cache[cls], n_components, base_reg, base_reg)
            scores[sample_idx, cls] = aggregate_cca_correlations(corrs, score_mode)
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

def evaluate_fold(samples: np.ndarray, true_labels: np.ndarray, sample_meta: pd.DataFrame, params: dict[str, Any], cfg: dict[str, Any] | None=None):
    local_cfg = merge_dict(BASE_CONFIG, METHOD_SPEC.get('CONFIG_OVERRIDES'))
    if cfg is not None:
        local_cfg = merge_dict(local_cfg, cfg)
    scores = predict_cca_like(np.asarray(samples, dtype=np.float32), params, str(METHOD_SPEC['METHOD_KIND']), local_cfg)
    mode = 'window'
    metrics, sample_predictions, trial_predictions = metric_bundle(sample_meta.reset_index(drop=True), np.asarray(true_labels, dtype=np.int64), scores, mode, local_cfg)
    return {'metrics': metrics, 'sample_predictions': sample_predictions, 'trial_predictions': trial_predictions, 'scores': scores}
