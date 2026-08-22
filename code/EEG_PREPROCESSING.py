from pathlib import Path
from typing import Any
import mne
import numpy as np
import pandas as pd
from mne.channels.interpolation import _make_interpolation_matrix
from scipy.signal import butter, sosfiltfilt

CONFIG: dict[str, Any] = {
    'SAMPLING_RATE': 300,
    'NUM_CLASSES': 4,
    'CUE_SECONDS': 1.5,
    'STIM_SECONDS': 6.0,
    'TRIAL_INTERVAL_SECONDS': 9.0,
    'FILTER_LOW_HZ': 6.0,
    'FILTER_HIGH_HZ': 45.0,
    'FILTER_ORDER': 4,
    'MNE_MONTAGE': 'standard_1020',
    'MNE_INTERPOLATION_MODE': 'accurate',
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
    'QC_INTERPOLATE_ACTION': 'INTERPOLATE_CHANNEL_IN_TRIAL',
    'QC_GLOBAL_FLAG_ACTION': 'KEEP_GLOBAL_FLAG',
}
QC_CONFIG: dict[str, Any] = {
    'FLATLINE_MIN_SECONDS': 0.5,
    'NEAR_ZERO_STD': 1e-06,
    'AMPLITUDE_Z_THRESHOLD': 4.5,
    'SPATIAL_Z_THRESHOLD': 4.5,
    'GLOBAL_HIGH_AMPLITUDE_Z_THRESHOLD': 5.0,
    'GLOBAL_MIN_CHANNELS': 4,
    'GLOBAL_MIN_FRACTION': 0.3,
    'MAX_FOCAL_INTERPOLATION_CANDIDATES': 2,
}

def load_numeric_csv(path: Path | str) -> np.ndarray:
    arr = pd.read_csv(path, header=None).apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
    arr = arr[~np.all(~np.isfinite(arr), axis=1)]
    arr = arr[:, ~np.all(~np.isfinite(arr), axis=0)]
    if arr.ndim != 2:
        raise ValueError(f'Invalid CSV shape: {arr.shape}')
    return arr

def scalp_channel_names() -> list[str]:
    return list(CONFIG['SCALP_CHANNEL_INDEX_MAP'].keys())

def extract_stimulation_trials(raw: np.ndarray) -> np.ndarray:
    fs = int(CONFIG['SAMPLING_RATE'])
    names = scalp_channel_names()
    indices = [int(CONFIG['SCALP_CHANNEL_INDEX_MAP'][name]) for name in names]
    trials = []
    for class_idx in range(int(CONFIG['NUM_CLASSES'])):
        start = int(round((class_idx * float(CONFIG['TRIAL_INTERVAL_SECONDS']) + float(CONFIG['CUE_SECONDS'])) * fs))
        stop = start + int(round(float(CONFIG['STIM_SECONDS']) * fs))
        if stop > raw.shape[0] or raw.shape[1] <= max(indices):
            raise ValueError('Raw block does not contain the required stimulation segment or EEG columns')
        trials.append(raw[start:stop, indices].T.astype(np.float64, copy=True))
    return np.stack(trials)

def longest_flatline_samples(x: np.ndarray) -> int:
    x = np.asarray(x, dtype=np.float64)
    if x.size <= 1:
        return int(x.size)
    finite = np.isfinite(x)
    scale = float(np.std(x[finite])) if finite.any() else 0.0
    tolerance = max(1e-12, 1e-06 * scale)
    stable = finite[:-1] & finite[1:] & (np.abs(np.diff(x)) <= tolerance)
    longest = 0
    current = 0
    for flag in stable:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest + 1 if longest else 1

def build_bandpass_sos() -> np.ndarray:
    return butter(int(CONFIG['FILTER_ORDER']), [float(CONFIG['FILTER_LOW_HZ']), float(CONFIG['FILTER_HIGH_HZ'])], btype='bandpass', fs=float(CONFIG['SAMPLING_RATE']), output='sos')

def fill_nonfinite(x: np.ndarray) -> tuple[np.ndarray, float]:
    finite = np.isfinite(x)
    ratio = 1.0 - float(finite.mean())
    if finite.all():
        return (x.copy(), ratio)
    out = x.copy()
    if not finite.any():
        out[:] = 0.0
    else:
        idx = np.arange(len(x))
        out[~finite] = np.interp(idx[~finite], idx[finite], x[finite])
    return (out, ratio)

def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    finite = np.isfinite(x)
    if not finite.any():
        return out
    values = x[finite]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad <= 1e-12:
        out[finite] = 0.0
    else:
        out[finite] = 0.6744897501960817 * (values - median) / mad
    return out

def add_grouped_robust_z(df: pd.DataFrame, source: str, target: str) -> None:
    df[target] = np.nan
    for _, idx in df.groupby(['subject', 'channel'], sort=False).groups.items():
        idx = list(idx)
        df.loc[idx, target] = robust_z(df.loc[idx, source].to_numpy(dtype=np.float64))

def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])

def spatial_prediction_matrix(names: list[str] | None=None) -> np.ndarray:
    names = scalp_channel_names() if names is None else list(names)
    montage = mne.channels.make_standard_montage(str(CONFIG['MNE_MONTAGE']))
    positions = montage.get_positions()['ch_pos']
    pos = np.asarray([positions[name] for name in names], dtype=np.float64)
    matrix = np.zeros((len(names), len(names)), dtype=np.float64)
    for target in range(len(names)):
        good = np.ones(len(names), dtype=bool)
        good[target] = False
        matrix[target, good] = _make_interpolation_matrix(pos[good], pos[[target]])[0]
    return matrix

def compute_qc_metrics(trials: np.ndarray, trial_meta: pd.DataFrame) -> pd.DataFrame:
    trials = np.asarray(trials, dtype=np.float64)
    meta = trial_meta.reset_index(drop=True)
    names = scalp_channel_names()
    if trials.ndim != 3 or trials.shape[0] != len(meta) or trials.shape[1] != len(names):
        raise ValueError('Expected trials with shape [n_trials, 18, n_samples] and matching metadata')
    prediction_matrix = spatial_prediction_matrix(names)
    sos = build_bandpass_sos()
    rows: list[dict[str, Any]] = []
    for trial_idx, meta_row in meta.iterrows():
        trial = trials[trial_idx]
        filled = np.empty_like(trial)
        nonfinite_ratios = np.zeros(len(names), dtype=np.float64)
        for channel_idx in range(len(names)):
            filled[channel_idx], nonfinite_ratios[channel_idx] = fill_nonfinite(trial[channel_idx])
        filtered = sosfiltfilt(sos, filled, axis=1)
        predicted = prediction_matrix @ filtered
        for channel_idx, channel in enumerate(names):
            pred_rms = float(np.sqrt(np.mean(np.square(predicted[channel_idx]))))
            rows.append({'subject': int(meta_row['subject']), 'condition': str(meta_row['condition']), 'block': int(meta_row['block']), 'class_idx': int(meta_row['class_idx']), 'channel': channel, 'nonfinite_ratio': float(nonfinite_ratios[channel_idx]), 'longest_flatline_samples': longest_flatline_samples(trial[channel_idx]), 'raw_std': float(np.std(filled[channel_idx])), 'filt_std': float(np.std(filtered[channel_idx])), 'filt_p2p': float(np.ptp(filtered[channel_idx])), 'pred_std': float(np.std(predicted[channel_idx])), 'pred_p2p': float(np.ptp(predicted[channel_idx])), 'prediction_corr': safe_corr(filtered[channel_idx], predicted[channel_idx]), 'prediction_nrmse': float(np.sqrt(np.mean(np.square(filtered[channel_idx] - predicted[channel_idx]))) / max(pred_rms, 1e-12))})
    return pd.DataFrame(rows)

def classify_qc(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = detail.copy()
    eps = 1e-12
    out['log_filt_std'] = np.log(np.maximum(out['filt_std'], eps))
    out['log_filt_p2p'] = np.log(np.maximum(out['filt_p2p'], eps))
    out['log_std_ratio'] = np.log(np.maximum(out['filt_std'], eps) / np.maximum(out['pred_std'], eps))
    out['log_p2p_ratio'] = np.log(np.maximum(out['filt_p2p'], eps) / np.maximum(out['pred_p2p'], eps))
    for source, target in (('log_filt_std', 'z_filt_std'), ('log_filt_p2p', 'z_filt_p2p'), ('log_std_ratio', 'z_std_ratio'), ('log_p2p_ratio', 'z_p2p_ratio'), ('prediction_nrmse', 'z_prediction_nrmse'), ('prediction_corr', 'z_prediction_corr')):
        add_grouped_robust_z(out, source, target)
    flatline_samples = int(round(float(QC_CONFIG['FLATLINE_MIN_SECONDS']) * float(CONFIG['SAMPLING_RATE'])))
    out['hard_nonfinite'] = out['nonfinite_ratio'] > 0
    out['hard_flatline'] = out['longest_flatline_samples'] >= flatline_samples
    out['hard_near_zero_std'] = out['raw_std'] <= float(QC_CONFIG['NEAR_ZERO_STD'])
    out['hard_integrity_flag'] = out['hard_nonfinite'] | out['hard_flatline'] | out['hard_near_zero_std']
    amp_z = float(QC_CONFIG['AMPLITUDE_Z_THRESHOLD'])
    spatial_z = float(QC_CONFIG['SPATIAL_Z_THRESHOLD'])
    global_z = float(QC_CONFIG['GLOBAL_HIGH_AMPLITUDE_Z_THRESHOLD'])
    out['positive_amplitude_flag'] = (out['z_filt_std'] >= amp_z) | (out['z_filt_p2p'] >= amp_z) | (out['z_std_ratio'] >= amp_z) | (out['z_p2p_ratio'] >= amp_z)
    out['spatial_mismatch_flag'] = (out['z_prediction_nrmse'] >= spatial_z) | (out['z_prediction_corr'] <= -spatial_z)
    out['focal_candidate'] = out['positive_amplitude_flag'] & out['spatial_mismatch_flag']
    out['global_high_amplitude_flag'] = (out['z_filt_std'] >= global_z) | (out['z_filt_p2p'] >= global_z)
    keys = ['subject', 'condition', 'block', 'class_idx']
    trial = out.groupby(keys, as_index=False).agg(total_channels=('channel', 'size'), hard_integrity_channels=('hard_integrity_flag', 'sum'), focal_candidate_channels=('focal_candidate', 'sum'), global_high_amplitude_channels=('global_high_amplitude_flag', 'sum'))
    trial['global_high_amplitude_fraction'] = trial['global_high_amplitude_channels'] / trial['total_channels']
    trial['global_trial_flag'] = trial['global_high_amplitude_channels'].ge(int(QC_CONFIG['GLOBAL_MIN_CHANNELS'])) & trial['global_high_amplitude_fraction'].ge(float(QC_CONFIG['GLOBAL_MIN_FRACTION']))
    trial['focal_overflow_flag'] = trial['focal_candidate_channels'] > int(QC_CONFIG['MAX_FOCAL_INTERPOLATION_CANDIDATES'])
    trial['preserve_global_flag'] = trial['global_trial_flag'] | trial['focal_overflow_flag']
    out = out.merge(trial[keys + ['preserve_global_flag', 'global_trial_flag', 'focal_overflow_flag']], on=keys, how='left')
    out['interpolate_channel_in_trial'] = out['hard_integrity_flag'] | out['focal_candidate'] & ~out['preserve_global_flag']
    actions = []
    reasons = []
    for row in out.itertuples(index=False):
        reason = []
        if row.hard_nonfinite:
            reason.append('NONFINITE')
        if row.hard_flatline:
            reason.append('CONTINUOUS_FLATLINE')
        if row.hard_near_zero_std:
            reason.append('NEAR_ZERO_STD')
        if row.positive_amplitude_flag:
            reason.append('POSITIVE_AMPLITUDE_OUTLIER')
        if row.spatial_mismatch_flag:
            reason.append('SPATIAL_MISMATCH')
        if row.global_trial_flag:
            reason.append('GLOBAL_MULTI_CHANNEL_AMPLITUDE')
        if row.focal_overflow_flag:
            reason.append('FOCAL_CANDIDATES_GT_MAX')
        if row.interpolate_channel_in_trial:
            action = str(CONFIG['QC_INTERPOLATE_ACTION'])
        elif row.preserve_global_flag:
            action = str(CONFIG['QC_GLOBAL_FLAG_ACTION'])
        elif reason:
            action = 'KEEP_WITH_FLAG'
        else:
            action = 'KEEP'
        actions.append(action)
        reasons.append('|'.join(reason) if reason else 'KEEP')
    out['action'] = actions
    out['qc_reason'] = reasons
    return (out, trial)

def build_qc_manifest(detail: pd.DataFrame, trial_summary: pd.DataFrame) -> pd.DataFrame:
    columns = ['subject', 'condition', 'block', 'class_idx', 'channel', 'action', 'qc_reason']
    manifest = detail.loc[detail['action'] == str(CONFIG['QC_INTERPOLATE_ACTION']), columns].copy()
    global_rows = trial_summary.loc[trial_summary['preserve_global_flag']]
    if not global_rows.empty:
        extra = global_rows[['subject', 'condition', 'block', 'class_idx']].copy()
        extra['channel'] = '__TRIAL__'
        extra['action'] = str(CONFIG['QC_GLOBAL_FLAG_ACTION'])
        extra['qc_reason'] = 'GLOBAL_OR_FOCAL_OVERFLOW_PROTECTION'
        manifest = pd.concat([manifest, extra], ignore_index=True)
    return manifest.sort_values(['subject', 'condition', 'block', 'class_idx', 'channel'], kind='stable').reset_index(drop=True)[columns]

def interpolate_flagged_trial(trial: np.ndarray, bad_channels: set[str] | list[str]) -> np.ndarray:
    names = scalp_channel_names()
    bad_channels = set(bad_channels)
    if not bad_channels:
        return np.asarray(trial, dtype=np.float64).copy()
    clean = np.asarray(trial, dtype=np.float64).copy()
    for channel_idx, channel in enumerate(names):
        finite = np.isfinite(clean[channel_idx])
        if not finite.all():
            values = clean[channel_idx, finite]
            clean[channel_idx, ~finite] = float(np.median(values)) if values.size else 0.0
    info = mne.create_info(names, sfreq=float(CONFIG['SAMPLING_RATE']), ch_types=['eeg'] * len(names), verbose='ERROR')
    raw_obj = mne.io.RawArray(clean, info, verbose='ERROR')
    raw_obj.set_montage(mne.channels.make_standard_montage(str(CONFIG['MNE_MONTAGE'])), on_missing='raise', verbose='ERROR')
    raw_obj.info['bads'] = sorted(bad_channels)
    raw_obj.interpolate_bads(reset_bads=True, mode=str(CONFIG['MNE_INTERPOLATION_MODE']), origin='auto', verbose='ERROR')
    return raw_obj.get_data().astype(np.float64, copy=False)

def apply_qc_manifest(trials: np.ndarray, trial_meta: pd.DataFrame, manifest: pd.DataFrame) -> np.ndarray:
    output = np.asarray(trials, dtype=np.float64).copy()
    local_meta = trial_meta.reset_index(drop=True)
    selected = manifest.loc[manifest['action'].astype(str) == str(CONFIG['QC_INTERPOLATE_ACTION'])]
    for trial_idx, row in local_meta.iterrows():
        mask = (selected['subject'].astype(int) == int(row['subject'])) & (selected['condition'].astype(str) == str(row['condition'])) & (selected['block'].astype(int) == int(row['block'])) & (selected['class_idx'].astype(int) == int(row['class_idx']))
        bad_channels = set(selected.loc[mask, 'channel'].astype(str))
        if bad_channels:
            output[trial_idx] = interpolate_flagged_trial(output[trial_idx], bad_channels)
    return output
