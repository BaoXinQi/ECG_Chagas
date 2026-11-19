"""Decode a 12-lead WFDB record and reproduce the PL physical-input pipeline."""
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from helper_code import load_signals


LEADS = ('I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6')
UNIT_TO_MV = {'mv': 1., 'uv': .001, 'v': 1000.}
TRAINING_SCALE = {'CODE15': 2., 'SAMITROP': 2., 'PTBXL': 1.}
FILTER = butter(2, (.5, 60.), btype='bandpass', fs=409.6, output='sos')


class UnusableSignal(ValueError):
    """The input has insufficient or invalid ECG measurements."""


def read_signal(record, *, source=None):
    physical, fields = load_signals(str(record))
    names = [str(name).strip().upper() for name in fields['sig_name']]
    if len(names) != len(set(names)) or not set(LEADS).issubset(names):
        raise UnusableSignal('Expected distinct standard ECG leads')
    order = [names.index(lead) for lead in LEADS]
    signal = np.asarray(physical, dtype=np.float32).T[order]
    for index, column in enumerate(order):
        unit = str(fields['units'][column]).lower().strip().replace('μ', 'u').replace('µ', 'u')
        if unit not in UNIT_TO_MV:
            raise UnusableSignal(f'Unsupported ECG unit {unit!r}')
        signal[index] *= UNIT_TO_MV[unit]
    fs = float(fields['fs'])
    if not fs.is_integer() or fs <= 0 or signal.shape[1] < fs:
        raise UnusableSignal('Expected at least one second of recorded ECG at an integer sampling rate')
    if (~np.isfinite(signal)).mean() > .01:
        raise UnusableSignal('More than one percent of the ECG is non-finite')
    signal = np.nan_to_num(signal, nan=0., posinf=0., neginf=0.)

    scale = TRAINING_SCALE[source] if source is not None else 1.
    ratio = Fraction(2048, 5 * int(fs))
    signal = resample_poly(signal.astype(np.float64) * scale, ratio.numerator, ratio.denominator, axis=1)
    signal = sosfiltfilt(FILTER, signal, axis=1)
    start = max(0, (signal.shape[1] - 4096) // 2)
    # Preserve the precision boundaries and recorded support of the frozen model.
    signal = signal[:, start:start + 4096].astype(np.float16).astype(np.float32)
    signal = resample_poly(signal, 125, 512, axis=1, window=('kaiser', 5.), padtype='constant', cval=0.)
    length = signal.shape[1]
    output = np.zeros((12, 1000), np.float16)
    output[:, :length] = signal.astype(np.float16)
    assert 0 < length <= 1000
    if not np.isfinite(output).all():
        raise UnusableSignal('ECG overflowed the supported physical input range')
    valid = output[:, :length].astype(np.float64)
    if float(np.std(valid - valid.mean(axis=1, keepdims=True))) < 1e-6:
        raise UnusableSignal('No usable ECG variation after preprocessing')
    return output, 0, length
