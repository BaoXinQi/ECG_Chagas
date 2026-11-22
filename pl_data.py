"""Prepare all supplied, labelled WFDB records for the fixed PL training recipe.

Inputs are read only.  There are no research split lists, patient-history targets,
or source-derived labels here.  The only waveform transformation is read_signal,
which is shared with inference.  Cached files live below the caller's cache_dir.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from helper_code import find_records, get_label, get_source, load_header
from demographics import header_values
from signal_io import UnusableSignal, read_signal


VERSION = 'ecg-chagas-public-supervised-data-v2'
FIELDS = ('cache_index', 'record_id', 'source', 'raw_label', 'target',
          'valid_start', 'valid_samples', 'age', 'is_male')
SOURCE_ALIASES = {'code15': 'CODE15', 'samitrop': 'SAMITROP', 'ptbxl': 'PTBXL'}


def canonical_source(value):
    key = ''.join(c for c in str(value or '').casefold() if c.isalnum())
    if key not in SOURCE_ALIASES:
        raise ValueError(f'Unknown or missing training Source header: {value!r}')
    return SOURCE_ALIASES[key]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    os.replace(temporary, path)


class _CacheLock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.stream = self.path.open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                if self.path.stat().st_size == 0:
                    self.stream.write(b'0'); self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.stream.close()
            raise
        return self

    def __exit__(self, *_):
        self.stream.close()


def _inventory(folder):
    """Hash headers and waveform file stats, without rereading waveform bytes."""
    inventory = hashlib.sha256()
    candidates = []
    skipped = Counter()
    records = find_records(str(folder))
    for relative in records:
        record = folder / relative
        header = load_header(str(record))
        inventory.update(_json([relative.replace('\\', '/'), header]).encode())
        raw = float(get_label(header, allow_missing=True))
        if not np.isfinite(raw) or raw not in (0., 1.):
            skipped['missing_or_invalid_label'] += 1
            continue
        source = canonical_source(get_source(header))
        lines = header.splitlines()
        channels = int(lines[0].split()[1])
        if len(lines) < channels + 1:
            raise ValueError(f'Incomplete WFDB header: {record}')
        # One stat per distinct signal file; no second header read or waveform hash.
        names = sorted({line.split()[0] for line in lines[1:channels + 1]})
        for name in names:
            if name == '~':  # WFDB's explicit missing-signal marker.
                inventory.update(b'missing-signal')
                continue
            path = record.parent / name
            stat = path.stat()  # Broken/missing files are I/O failures, never label exclusions.
            inventory.update(_json([name, stat.st_size, stat.st_mtime_ns]).encode())
        age, is_male = header_values(header)
        candidates.append((relative, source, int(raw), age, is_male))
    if not candidates:
        raise ValueError('No labelled WFDB records from the three supported public sources')
    return candidates, inventory.hexdigest(), skipped, len(records)


def _cached_result(directory, expected):
    metadata_path = directory / 'metadata.json'
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding='utf8'))
    if not metadata.get('complete') or metadata.get('input_fingerprint') != expected:
        raise ValueError('Incomplete or mismatched PL training cache metadata')
    manifest = directory / 'manifest.csv'
    signals = directory / 'signals.npy'
    if _sha(manifest) != metadata['manifest_sha256']:
        raise ValueError('PL training cache manifest changed')
    wave = np.load(signals, mmap_mode='r')
    if wave.dtype != np.float16 or list(wave.shape) != metadata['shape']:
        raise ValueError('PL training cache array schema changed')
    del wave
    return {'manifest_path': manifest, 'signals_path': signals, 'metadata': metadata}


def prepare_training_cache(data_folder, cache_dir, verbose=False):
    """Build/reuse a single cache of every usable labelled supplied record.

    All records belong to training.  File changes or preprocessing changes create
    a separate fingerprint directory.  A completed cache is reused after checking
    the lightweight header/file-stat inventory, with no waveform reread.  An
    interrupted, uncommitted cache is rebuilt; metadata is committed last.
    """
    start_time = time.perf_counter()
    folder = Path(data_folder).resolve()
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    base = Path(__file__).resolve().parent
    code = {name: _sha(base / name) for name in
            ('pl_data.py', 'signal_io.py', 'helper_code.py', 'demographics.py')}
    candidates, inventory, skipped, discovered = _inventory(folder)
    identity = {'version': VERSION, 'input_folder': str(folder),
                'inventory_sha256': inventory, 'code_sha256': code}
    fingerprint = hashlib.sha256(_json(identity).encode()).hexdigest()
    directory = cache / fingerprint[:24]
    directory.mkdir(parents=True, exist_ok=True)
    with _CacheLock(directory / 'prepare.lock'):
        existing = _cached_result(directory, fingerprint)
        if existing is not None:
            return existing
        signals_tmp = directory / 'signals.partial.npy'
        manifest_tmp = directory / 'manifest.partial.csv'
        # At most len(candidates) rows; invalid records are compacted out of the
        # manifest.  Any unused allocated tail is zero and is never a dataset row.
        signals = np.lib.format.open_memmap(signals_tmp, mode='w+', dtype=np.float16,
                                           shape=(len(candidates), 12, 1000))
        counts = defaultdict(Counter)
        deviations = Counter()
        accepted = 0
        try:
            with manifest_tmp.open('w', newline='', encoding='utf8') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for number, (relative, source, raw, age, is_male) in enumerate(candidates, 1):
                    try:
                        wave, valid_start, valid_samples = read_signal(folder / relative, source=source)
                    except UnusableSignal as exc:
                        skipped['unusable_signal:' + str(exc)] += 1
                        continue
                    wave = np.asarray(wave)
                    valid_start, valid_samples = int(valid_start), int(valid_samples)
                    if (wave.shape != (12, 1000) or wave.dtype != np.float16 or
                            not np.isfinite(wave).all() or valid_start < 0 or
                            valid_samples <= 0 or valid_start + valid_samples > 1000 or
                            np.any(wave[:, :valid_start]) or
                            np.any(wave[:, valid_start + valid_samples:])):
                        raise ValueError(f'read_signal returned an invalid cache payload: {relative}')
                    target = np.float32(.2 + .6 * raw) if source == 'CODE15' else np.float32(raw)
                    signals[accepted] = wave
                    writer.writerow({'cache_index': accepted, 'record_id': relative.replace('\\', '/'),
                                     'source': source, 'raw_label': raw, 'target': float(target),
                                     'valid_start': valid_start, 'valid_samples': valid_samples,
                                     'age': age, 'is_male': is_male})
                    counts[source]['records'] += 1
                    counts[source]['positive'] += raw
                    counts[source]['negative'] += 1 - raw
                    if (source == 'SAMITROP' and raw == 0) or (source == 'PTBXL' and raw == 1):
                        deviations[source] += 1
                    accepted += 1
                    if verbose and number % 1000 == 0:
                        print(f'Prepared {accepted}/{number} usable labelled ECGs', flush=True)
                stream.flush(); os.fsync(stream.fileno())
            if accepted == 0:
                raise ValueError('Every labelled supplied record has an unusable ECG')
            signals.flush()
        finally:
            del signals
        os.replace(signals_tmp, directory / 'signals.npy')
        os.replace(manifest_tmp, directory / 'manifest.csv')
        metadata = {**identity, 'input_fingerprint': fingerprint, 'complete': True,
                    'scope': 'all_supplied_labelled_usable_records', 'validation_selection': False,
                    'records': accepted, 'allocated_records': len(candidates),
                    'discovered_records': discovered, 'labelled_candidates': len(candidates),
                    'shape': [len(candidates), 12, 1000], 'dtype': 'float16',
                    'physical_unit': 'mV', 'target_fs': 100., 'normalization': 'none',
                    'target_policy': 'CODE15:.2+.6*supplied_label;SAMITROP/PTBXL:supplied_label',
                    'source_counts': {key: dict(value) for key, value in counts.items()},
                    'skipped': dict(skipped), 'noncanonical_strong_source_labels': dict(deviations),
                    'input_integrity': 'header contents plus signal path/size/mtime_ns; no full waveform hash',
                    'manifest_sha256': _sha(directory / 'manifest.csv'),
                    'elapsed_seconds': time.perf_counter() - start_time}
        _atomic_json(directory / 'metadata.json', metadata)
        return _cached_result(directory, fingerprint)


def prepare_training_data(data_folder, cache_dir, verbose=False):
    """Convenience bundle for offline callers; the official entry uses cache paths."""
    import pandas as pd
    from pl_training import TrainingCacheDataset

    prepared = prepare_training_cache(data_folder, cache_dir, verbose)
    frame = pd.read_csv(prepared['manifest_path'], dtype={'record_id': str})
    return {**prepared, 'manifest': frame,
            'dataset': TrainingCacheDataset(prepared['signals_path'], frame.to_dict('records'))}
