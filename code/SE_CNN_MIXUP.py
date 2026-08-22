import math
from typing import Any
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import accuracy_score, log_loss

MODEL_CANDIDATES: list[dict[str, Any]] = [
    {
        'filters1': 16,
        'filters2': 32,
        'dropout': 0.1,
        'se_bottleneck': 2,
        'l2': 0.001,
        'optimizer': 'adam',
        'learning_rate': 0.001,
        'batch_size': 32,
    },
]
MODEL_KIND = 'SE_CNN_MIXUP'
METHOD_NAME = 'SE_CNN_MIXUP'
MODEL_NAME = 'SE-CNN + Mixup'
FEATURE_MODE = 'FFT_REAL_IMAG'
CONFIG: dict[str, Any] = {
    'MAX_EPOCHS': 300,
    'CHANNEL_COMBINATION': 'C',
    'CHANNELS': ['O1', 'O2', 'P3', 'P4', 'T5', 'T6'],
    'SAMPLING_RATE': 300,
    'NUM_CLASSES': 4,
    'TRIAL_SECONDS': 6.0,
    'WINDOW_SECONDS': 1.0,
    'ITR_TRIAL_SECONDS': 6.0,
    'FILTER_LOW_HZ': 6.0,
    'FILTER_HIGH_HZ': 45.0,
    'FILTER_ORDER': 4,
    'FFT_N_SECONDS': 6.0,
    'FFT_LOW_HZ': 6.0,
    'FFT_HIGH_HZ': 45.0,
    'POWER_EPS': 1e-20,
    'FILTER_BANK_ORDER': 6,
    'FILTER_BANK_BANDS': [
        [6.0, 45.0],
        [14.0, 45.0],
        [22.0, 45.0],
    ],
    'TRAIN_ONLY_FEATURE_STANDARDIZE': False,
    'ZSCORE_EPS': 1e-08,
    'PROBABILITY_CLIP_EPS': 1e-12,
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
    'MIXUP_ALPHA': 0.2,
    'TRIAL_CHANNEL_ZSCORE': True,
    'KERNEL_INIT_MEAN': 0.0,
    'KERNEL_INIT_STDDEV': 0.01,
}

def channel_combinations() -> dict[str, list[str]]:
    return {CONFIG['CHANNEL_COMBINATION']: list(CONFIG['CHANNELS'])}

def folds_5cv_tt() -> list[dict[str, Any]]:
    groups = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    all_blocks = set(range(1, 11))
    folds = []
    for index, test_blocks in enumerate(groups, start=1):
        folds.append({'fold': index, 'test_blocks': test_blocks, 'train_blocks': sorted(all_blocks.difference(test_blocks))})
    return folds

def scalp_names() -> list[str]:
    return list(CONFIG['SCALP_CHANNEL_INDEX_MAP'].keys())

def zscore_trial_channels(trial: np.ndarray) -> np.ndarray:
    mean = np.mean(trial, axis=1, keepdims=True)
    std = np.std(trial, axis=1, keepdims=True)
    if np.any(~np.isfinite(std) | (std <= float(CONFIG['ZSCORE_EPS']))):
        raise ValueError('Near-zero/nonfinite channel std')
    return (trial - mean) / std

def model_input_shape(channel_combo: str) -> tuple[int, int, int]:
    n_channels = len(channel_combinations()[channel_combo])
    fs = int(CONFIG['SAMPLING_RATE'])
    if FEATURE_MODE == 'TIME_RAW':
        return (n_channels, int(round(CONFIG['WINDOW_SECONDS'] * fs)), 1)
    if FEATURE_MODE == 'FILTER_BANK_TIME':
        return (n_channels, int(round(CONFIG['WINDOW_SECONDS'] * fs)), len(CONFIG['FILTER_BANK_BANDS']))
    n_fft = int(round(float(CONFIG['FFT_N_SECONDS']) * fs))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mask = (freqs >= float(CONFIG['FFT_LOW_HZ'])) & (freqs <= float(CONFIG['FFT_HIGH_HZ']))
    n_bins = int(mask.sum())
    if FEATURE_MODE == 'FFT_LOG_POWER':
        return (n_channels, n_bins, 1)
    if FEATURE_MODE == 'FFT_REAL_IMAG':
        return (n_channels, n_bins * 2, 1)
    raise ValueError(f'Unsupported FEATURE_MODE={FEATURE_MODE}')

def build_feature_bank(clean_trials: np.ndarray, trial_meta: pd.DataFrame, channel_combo: str) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any]]:
    names = scalp_names()
    lookup = {name: idx for idx, name in enumerate(names)}
    channels = channel_combinations()[channel_combo]
    selected_indices = [lookup[name] for name in channels]
    fs = int(CONFIG['SAMPLING_RATE'])
    win_samples = int(round(float(CONFIG['WINDOW_SECONDS']) * fs))
    n_windows = int(round(float(CONFIG['TRIAL_SECONDS']) / float(CONFIG['WINDOW_SECONDS'])))
    if win_samples * n_windows != clean_trials.shape[-1]:
        raise ValueError('Only non-overlapping windows that exactly cover the 6-s trial are supported')
    broad_sos = butter(int(CONFIG['FILTER_ORDER']), [float(CONFIG['FILTER_LOW_HZ']), float(CONFIG['FILTER_HIGH_HZ'])], btype='bandpass', fs=float(fs), output='sos')
    filter_bank = [butter(int(CONFIG['FILTER_BANK_ORDER']), [float(lo), float(hi)], btype='bandpass', fs=float(fs), output='sos') for lo, hi in CONFIG['FILTER_BANK_BANDS']] if FEATURE_MODE == 'FILTER_BANK_TIME' else []
    n_fft = int(round(float(CONFIG['FFT_N_SECONDS']) * fs))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    fft_mask = (freqs >= float(CONFIG['FFT_LOW_HZ'])) & (freqs <= float(CONFIG['FFT_HIGH_HZ']))
    features: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for trial_idx, meta_row in trial_meta.reset_index(drop=True).iterrows():
        selected = np.asarray(clean_trials[trial_idx, selected_indices], dtype=np.float64)
        if bool(CONFIG['TRIAL_CHANNEL_ZSCORE']):
            selected = zscore_trial_channels(selected)
        if FEATURE_MODE == 'FILTER_BANK_TIME':
            filtered_bands = [sosfiltfilt(sos, selected, axis=1) for sos in filter_bank]
        else:
            selected = sosfiltfilt(broad_sos, selected, axis=1)
        for window_idx in range(n_windows):
            start, stop = (window_idx * win_samples, (window_idx + 1) * win_samples)
            if FEATURE_MODE == 'TIME_RAW':
                feature = selected[:, start:stop, None]
            elif FEATURE_MODE == 'FILTER_BANK_TIME':
                feature = np.stack([band[:, start:stop] for band in filtered_bands], axis=-1)
            else:
                window = selected[:, start:stop]
                spectrum = np.fft.rfft(window, n=n_fft, axis=1)
                if FEATURE_MODE == 'FFT_LOG_POWER':
                    feature = np.log(np.abs(spectrum) ** 2 + float(CONFIG['POWER_EPS']))[:, fft_mask, None]
                elif FEATURE_MODE == 'FFT_REAL_IMAG':
                    real = np.real(spectrum)[:, fft_mask]
                    imag = np.imag(spectrum)[:, fft_mask]
                    feature = np.concatenate([real, imag], axis=1)[:, :, None]
                else:
                    raise ValueError(FEATURE_MODE)
            features.append(np.asarray(feature, dtype=np.float32))
            rows.append({**meta_row.to_dict(), 'window_idx': int(window_idx), 'channel_combo': channel_combo, 'channels': '/'.join(channels)})
    X = np.stack(features).astype(np.float32, copy=False)
    meta = pd.DataFrame(rows)
    expected_shape = (len(trial_meta) * n_windows, *model_input_shape(channel_combo))
    if X.shape != expected_shape:
        raise ValueError(f'Feature bank shape mismatch: {X.shape} != {expected_shape}')
    if not np.all(np.isfinite(X)):
        raise ValueError('Feature bank contains nonfinite values')
    info = {'feature_mode': FEATURE_MODE, 'channel_combo': channel_combo, 'channels': channels, 'input_shape': list(model_input_shape(channel_combo)), 'n_windows': int(len(X)), 'trial_channel_zscore': bool(CONFIG['TRIAL_CHANNEL_ZSCORE'])}
    return (X, meta, info)

def prepare_split_inputs(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not bool(CONFIG['TRAIN_ONLY_FEATURE_STANDARDIZE']):
        return (X_train, X_test, {'feature_standardize': False})
    mean = np.mean(X_train, axis=0, keepdims=True, dtype=np.float64)
    std = np.std(X_train, axis=0, keepdims=True, dtype=np.float64)
    std = np.maximum(std, float(CONFIG['ZSCORE_EPS']))
    return (((X_train - mean) / std).astype(np.float32), ((X_test - mean) / std).astype(np.float32), {'feature_standardize': True, 'fit_scope': 'TRAIN_WINDOWS_ONLY', 'mean_abs': float(np.mean(np.abs(mean))), 'std_mean': float(np.mean(std))})

def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = np.clip(probs, float(CONFIG['PROBABILITY_CLIP_EPS']), 1.0)
    sums = probs.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(sums)) or np.any(sums <= 0):
        raise ValueError('Invalid probability sums')
    return probs / sums

def calculate_itr(accuracy: float, seconds: float | None=None) -> float:
    n_classes = int(CONFIG['NUM_CLASSES'])
    p = float(accuracy)
    t = float(CONFIG['ITR_TRIAL_SECONDS'] if seconds is None else seconds)
    if not np.isfinite(p) or p <= 1.0 / n_classes:
        return 0.0
    if p >= 1.0:
        return float(math.log2(n_classes) * 60.0 / t)
    bits = math.log2(n_classes) + p * math.log2(p) + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1.0))
    return float(bits * 60.0 / t)

def safe_log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    return float(log_loss(y_true, normalize_probabilities(probabilities), labels=list(range(int(CONFIG['NUM_CLASSES'])))))

def aggregate_trial_probabilities(y_true: np.ndarray, probabilities: np.ndarray, meta: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    probs = normalize_probabilities(probabilities)
    records = meta[['subject', 'condition', 'block', 'class_idx', 'trial_id']].copy()
    records['true_label'] = np.asarray(y_true, dtype=int)
    for cls in range(int(CONFIG['NUM_CLASSES'])):
        records[f'prob_{cls}'] = probs[:, cls]
    rows: list[dict[str, Any]] = []
    trial_probs: list[np.ndarray] = []
    expected_windows = int(round(float(CONFIG['TRIAL_SECONDS']) / float(CONFIG['WINDOW_SECONDS'])))
    for trial_id, group in records.groupby('trial_id', sort=True):
        if len(group) != expected_windows:
            raise AssertionError(f'Trial={trial_id} windows={len(group)} expected={expected_windows}')
        labels = group['true_label'].unique()
        if len(labels) != 1:
            raise AssertionError(f'Inconsistent labels in trial={trial_id}')
        mean_probs = normalize_probabilities(np.asarray([[group[f'prob_{c}'].mean() for c in range(int(CONFIG['NUM_CLASSES']))]]))[0]
        row = {'subject': int(group['subject'].iloc[0]), 'condition': str(group['condition'].iloc[0]), 'block': int(group['block'].iloc[0]), 'class_idx': int(group['class_idx'].iloc[0]), 'trial_id': str(trial_id), 'true_label': int(labels[0]), 'pred_label': int(np.argmax(mean_probs))}
        for cls in range(int(CONFIG['NUM_CLASSES'])):
            row[f'prob_{cls}'] = float(mean_probs[cls])
        rows.append(row)
        trial_probs.append(mean_probs)
    return (pd.DataFrame(rows), np.asarray(trial_probs, dtype=np.float64))

def metrics_from_predictions(y_true: np.ndarray, probabilities: np.ndarray, meta: pd.DataFrame) -> dict[str, Any]:
    probs = normalize_probabilities(probabilities)
    pred = np.argmax(probs, axis=1)
    trial_df, trial_probs = aggregate_trial_probabilities(y_true, probs, meta)
    window_acc = float(accuracy_score(y_true, pred))
    trial_acc = float(accuracy_score(trial_df['true_label'], trial_df['pred_label']))
    return {'probs': probs, 'pred': pred, 'trial_df': trial_df, 'trial_probs': trial_probs, 'window_acc': window_acc, 'loss': safe_log_loss(y_true, probs), 'trial_acc': trial_acc, 'trial_itr': calculate_itr(trial_acc)}

def set_global_seed(tf, seed: int) -> None:
    np.random.seed(int(seed))
    tf.keras.utils.set_random_seed(int(seed))

def one_hot(y: np.ndarray) -> np.ndarray:
    return np.eye(int(CONFIG['NUM_CLASSES']), dtype=np.float32)[np.asarray(y, dtype=int)]

def build_optimizer(tf, params: dict[str, Any]):
    if str(params.get('optimizer', 'adam')).lower() != 'adam':
        raise ValueError('Only Adam is retained in the public training configuration')
    return tf.keras.optimizers.Adam(learning_rate=float(params['learning_rate']))

def _new_kernel_initializer(tf):
    return tf.keras.initializers.RandomNormal(mean=float(CONFIG['KERNEL_INIT_MEAN']), stddev=float(CONFIG['KERNEL_INIT_STDDEV']))

def build_model(tf, input_shape: tuple[int, int, int], params: dict[str, Any]):
    layers, regularizers = (tf.keras.layers, tf.keras.regularizers)
    filters1, filters2 = (int(params['filters1']), int(params['filters2']))
    dropout, se_bottleneck, decay = (float(params['dropout']), int(params['se_bottleneck']), float(params['l2']))
    inputs = layers.Input(shape=input_shape, name='fft_input')
    x = layers.Conv2D(filters1, kernel_size=(input_shape[0], 1), padding='valid', kernel_regularizer=regularizers.l2(decay), kernel_initializer=_new_kernel_initializer(tf), name='spatial_conv')(inputs)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.Activation('relu', name='relu1')(x)
    x = layers.Dropout(dropout, name='dropout1')(x)
    x = layers.Conv2D(filters2, kernel_size=(1, 10), padding='valid', kernel_regularizer=regularizers.l2(decay), kernel_initializer=_new_kernel_initializer(tf), name='frequency_conv')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.Activation('relu', name='relu2')(x)
    x = layers.Dropout(dropout, name='dropout2')(x)
    se = layers.GlobalAveragePooling2D(name='se_squeeze')(x)
    se = layers.Dense(se_bottleneck, activation='relu', use_bias=False, kernel_regularizer=regularizers.l2(decay), name='se_dense_relu')(se)
    se = layers.Dense(filters2, activation='sigmoid', use_bias=False, kernel_regularizer=regularizers.l2(decay), name='se_dense_sigmoid')(se)
    se = layers.Reshape((1, 1, filters2), name='se_reshape')(se)
    x = layers.Multiply(name='se_scale')([x, se])
    x = layers.Flatten(name='flatten')(x)
    outputs = layers.Dense(int(CONFIG['NUM_CLASSES']), activation='softmax', dtype='float32', kernel_regularizer=regularizers.l2(decay), kernel_initializer=_new_kernel_initializer(tf), name='classifier')(x)
    model = tf.keras.Model(inputs, outputs, name='SE_CNN')
    model.compile(optimizer=build_optimizer(tf, params), loss='categorical_crossentropy', metrics=['accuracy'], jit_compile=False)
    return model

def model_probabilities(model, X: np.ndarray) -> np.ndarray:
    outputs = model(np.asarray(X, dtype=np.float32), training=False).numpy()
    return normalize_probabilities(np.asarray(outputs, dtype=np.float64))

def mixup_once(X: np.ndarray, y_onehot: np.ndarray, alpha: float, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    if alpha <= 0:
        return (X, y_onehot, {'mixup_alpha': float(alpha), 'mixup_lambda_mean': 1.0, 'mixup_lambda_std': 0.0})
    rng = np.random.default_rng(int(seed))
    n = len(X)
    lam = rng.beta(alpha, alpha, size=n).astype(np.float32)
    pair = rng.permutation(n)
    lam_x = lam.reshape((n,) + (1,) * (X.ndim - 1))
    lam_y = lam[:, None]
    X_mix = (lam_x * X + (1.0 - lam_x) * X[pair]).astype(np.float32)
    y_mix = (lam_y * y_onehot + (1.0 - lam_y) * y_onehot[pair]).astype(np.float32)
    return (X_mix, y_mix, {'mixup_alpha': float(alpha), 'mixup_lambda_mean': float(lam.mean()), 'mixup_lambda_std': float(lam.std()), 'mixup_lambda_min': float(lam.min()), 'mixup_lambda_max': float(lam.max())})

def build_tt_callback(tf, X_test: np.ndarray, y_test: np.ndarray, meta_test: pd.DataFrame):

    class TTCallback(tf.keras.callbacks.Callback):

        def __init__(self):
            super().__init__()
            self.records: list[dict[str, Any]] = []
            self.epoch_trial_probs = np.zeros((int(CONFIG['MAX_EPOCHS']), meta_test['trial_id'].nunique(), int(CONFIG['NUM_CLASSES'])), dtype=np.float32)

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            epoch_no = int(epoch) + 1
            metrics = metrics_from_predictions(y_test, model_probabilities(self.model, X_test), meta_test)
            self.epoch_trial_probs[epoch_no - 1] = np.asarray(metrics['trial_probs'], dtype=np.float32)
            self.records.append({'epoch': epoch_no, 'train_loss': float(logs.get('loss', np.nan)), 'train_window_acc': float(logs.get('accuracy', np.nan)), 'test_loss': float(metrics['loss']), 'test_window_acc': float(metrics['window_acc']), 'test_trial_acc': float(metrics['trial_acc']), 'test_trial_itr': float(metrics['trial_itr'])})

        def history_frame(self) -> pd.DataFrame:
            return pd.DataFrame(self.records)
    return TTCallback()

def train_fold(tf, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, meta_test: pd.DataFrame, params: dict[str, Any], seed: int):
    set_global_seed(tf, int(seed))
    X_train_fit, X_test_eval, transform_state = prepare_split_inputs(np.asarray(X_train, dtype=np.float32), np.asarray(X_test, dtype=np.float32))
    model = build_model(tf, tuple(X_train_fit.shape[1:]), params)
    callback = build_tt_callback(tf, X_test_eval, np.asarray(y_test, dtype=np.int64), meta_test.reset_index(drop=True))
    y_fit = one_hot(np.asarray(y_train, dtype=np.int64))
    X_train_fit, y_fit, mixup_stats = mixup_once(X_train_fit, y_fit, float(CONFIG['MIXUP_ALPHA']), int(seed))
    model.fit(X_train_fit, y_fit, epochs=int(CONFIG['MAX_EPOCHS']), batch_size=int(params['batch_size']), shuffle=True, verbose=0, callbacks=[callback])
    return {'model': model, 'epoch_metrics': callback.history_frame(), 'epoch_trial_probabilities': callback.epoch_trial_probs, 'transform_state': transform_state, 'mixup_stats': mixup_stats}
