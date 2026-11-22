"""Offline, full-corpus training of the fixed PL and DEMO model branches.

The supplied public records are all fitting data.  There is no validation
selection, new SSL, ranking, or pseudo-labelling.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

VERSION = 'ecg-chagas-pl-full-training-v1'
FORMAT = 'ecg-chagas-pl-v1'
DEMO_FORMAT = 'ecg-chagas-demo-v1'
MODEL_FILES = {'PL': 'pl_model.pt', 'DEMO': 'demo_model.pt'}
SEED = 20261110
SOURCE_SSL_SHA = '7456d5937433372d552025e1a02cc45b029d78862d571bbaa3cbf108e5e0b5ff'
SOURCE_SSL_FINGERPRINT = '7d774e91a1333477b6396045a323eb82cc135004e08e485ece559fdb89d49385'
INITIAL_SHAS = {
    'encoder': '832405466a771a270f4e6fb576c48e25ec7ce06b631675f0c9458b516be0a5ab',
    'readout': '19c4c572389757f9a8af1eb46b521aa5c45dac0e2e8c155ea48ed1bd83ce1aa9',
    'decoder': '2735e407555a216931fb3d5675d1f277749bd0a5be2b9dfd038299353ae88658',
}
FROZEN_SOURCES = {
    'f0_model.py': '6b7f06a6180c80d73732d1fe7f3123fee98aba8ff512f409bc86aae6010bed82',
    'model_full.py': '49c8c9b4f96f4773afe50cff472f51c1f2ec54268fd7936452479daa4e5b6829',
    'f0_transforms.py': '66f48d191aed139439d0738ddffa730c83af7c4da0535956e2370f15901a7c0f',
    'transforms_full.py': 'e4040a32a423487c69f2092d7c23934f4fd00b2d4cf0595fb2751ad0ca68d178',
}
SOURCES = ('CODE15', 'SAMITROP', 'PTBXL')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode()); h.update(value.numpy().tobytes())
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n', encoding='utf8')
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path); temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary); os.replace(temporary, path)


def load_torch(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def seed_all(threads):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def rng_state():
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': {
        'algorithm': n[0], 'keys': torch.as_tensor(n[1].astype(np.int64)),
        'position': n[2], 'has_gauss': n[3], 'cached_gaussian': n[4]},
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, *, allow_cpu_parent=False):
    random.setstate(state['python'])
    n = state['numpy']
    if isinstance(n, dict):
        n = (n['algorithm'], np.asarray(n['keys'], dtype=np.uint32), n['position'], n['has_gauss'], n['cached_gaussian'])
    elif isinstance(n[1], torch.Tensor):
        n = (n[0], n[1].cpu().numpy().astype(np.uint32), *n[2:])
    np.random.set_state(n); torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda'):
        if torch.cuda.is_available():
            require(len(state['cuda']) == torch.cuda.device_count(), 'Checkpoint visible-GPU count differs')
            torch.cuda.set_rng_state_all(state['cuda'])
        else:
            require(allow_cpu_parent, 'A CUDA training checkpoint cannot resume on CPU')


def private_generator(phase, device):
    namespace = int.from_bytes(hashlib.sha256(('transform:' + phase).encode()).digest()[:8], 'little')
    generator = torch.Generator(device=device)
    generator.manual_seed((SEED + namespace) % (2**63 - 1))
    return generator


def epoch_indices(n, phase, cycle):
    words = np.frombuffer(hashlib.sha256(phase.encode()).digest(), dtype='<u4').tolist()
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, cycle, *words])))
    return g.permutation(n).astype(np.int64, copy=False)


def phase_lrs(phase, cycle):
    if phase == 'head':
        return [1e-3]
    require(phase == 'joint' and 0 <= cycle < 12, 'Invalid fixed training phase/cycle')
    return [1e-4, 1e-3] if cycle < 5 else ([3e-5, 3e-4] if cycle < 10 else [1e-5, 1e-4])


def configure_phase(model, phase):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    names = ('readout',) if phase == 'head' else ('encoder', 'readout')
    for name in names:
        module = getattr(model, name); module.train()
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    if phase == 'head':
        return torch.optim.AdamW(model.readout.parameters(), lr=1e-3, weight_decay=1e-4)
    return torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': 1e-4, 'name': 'encoder'},
        {'params': model.readout.parameters(), 'lr': 1e-3, 'name': 'readout'},
    ], weight_decay=1e-4)


def record_bce(logits, raw_labels, targets):
    require(logits.shape == raw_labels.shape == targets.shape, 'BCE shapes differ')
    return (torch.pow(5.0, raw_labels) * F.binary_cross_entropy_with_logits(logits, targets, reduction='none')).mean()


def read_manifest(value):
    if isinstance(value, (str, Path)):
        with Path(value).open(encoding='utf8', newline='') as stream:
            rows = list(csv.DictReader(stream))
    elif hasattr(value, 'to_dict'):
        rows = value.to_dict('records')
    else:
        rows = [dict(row) for row in value]
    require(rows, 'No labelled usable training records')
    ids = [str(row['record_id']) for row in rows]
    require(len(ids) == len(set(ids)), 'Duplicate record identities in training manifest')
    for index, row in enumerate(rows):
        row['record_id'] = str(row['record_id']); row['source'] = str(row['source'])
        require(row['source'] in SOURCES, 'Unsupported training source: ' + row['source'])
        raw = float(row['raw_label']); require(raw in (0., 1.), 'Nonbinary original training label')
        row['raw_label'] = int(raw)
        target = np.float32(.2 + .6 * raw) if row['source'] == 'CODE15' else np.float32(raw)
        if 'target' in row and str(row['target']) != '':
            require(np.float32(row['target']) == target, 'Prepared target differs from fixed source policy')
        row['target'] = float(target)
        row['cache_index'] = int(row.get('cache_index', index))
        row['valid_start'] = int(row['valid_start']); row['valid_samples'] = int(row['valid_samples'])
        require(0 <= row['valid_start'] < 1000 and 0 < row['valid_samples'] <= 1000 - row['valid_start'], 'Invalid available region')
    return rows


class TrainingCacheDataset(Dataset):
    def __init__(self, signals_path, rows, demographics=None):
        self.path = str(Path(signals_path).resolve()); self.rows = rows; self._signals = None
        self.demographics = demographics
        signals = np.load(self.path, mmap_mode='r')
        require(signals.dtype == np.float16 and signals.ndim == 3 and signals.shape[1:] == (12, 1000), 'Expected float16 N x12x1000 cache')
        require(all(0 <= row['cache_index'] < len(signals) for row in rows), 'Cache index out of range')
        del signals

    def __len__(self): return len(self.rows)

    def __getstate__(self):
        state = self.__dict__.copy(); state['_signals'] = None; return state

    def __getitem__(self, position):
        if self._signals is None: self._signals = np.load(self.path, mmap_mode='r')
        row = self.rows[position]
        wave = np.array(self._signals[row['cache_index']], dtype=np.float32, copy=True)
        require(np.isfinite(wave).all(), 'Nonfinite prepared waveform: ' + row['record_id'])
        item = {'waveform': wave, 'valid_start': row['valid_start'], 'valid_samples': row['valid_samples'],
                'raw_label': np.float32(row['raw_label']), 'target': np.float32(row['target']),
                'position': position, 'record_id': row['record_id']}
        if self.demographics is not None:
            item['demographics'] = self.demographics[position]
        return item

    def close(self): self._signals = None


def load_initialization(model, path, *, qa_fixture=False, role='PL'):
    payload = load_torch(path)
    require('model' in payload and 'rng' in payload, 'Initialization must contain complete SSL state and RNG')
    if role == 'DEMO':
        from model_full import strict_load_ssl_parent
        proof = strict_load_ssl_parent(model, payload)
        actual = {name: proof['shared_' + name + '_sha256'] for name in INITIAL_SHAS}
    else:
        model.load_state_dict(payload['model'], strict=True)
        actual = {name: state_sha(getattr(model, name).state_dict()) for name in INITIAL_SHAS}
    if qa_fixture:
        require(payload.get('qa_fixture') is True, 'Custom QA initialization must be explicitly marked')
    else:
        require(payload['source_ssl_sha256'] == SOURCE_SSL_SHA and payload['source_ssl_fingerprint'] == SOURCE_SSL_FINGERPRINT, 'Unapproved original SSL asset')
        require(actual == INITIAL_SHAS, 'SSL encoder, complete original head, or decoder differs')
        for name, value in actual.items():
            require(payload['initial_' + name + '_sha256'] == value, 'Initialization hash metadata differs: ' + name)
    return payload, actual


class TrainingLock:
    def __init__(self, path): self.path = path; self.stream = None
    def __enter__(self):
        self.stream = self.path.open('a+b'); self.stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            if self.path.stat().st_size == 0: self.stream.write(b'0'); self.stream.flush()
            self.stream.seek(0); msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self
    def __exit__(self, *_): self.stream.close()


def train_prepared(prepared, model_folder, verbose=False, *, initialization_path=None,
                   device=None, workers=4, threads=4, pause_after_cycles=0,
                   qa_model_factory=None, role='PL'):
    """Train all prepared records; cycle-boundary resume is automatic and exact.

    QA-only options require ECG_CHAGAS_SMOKE=1.  They cannot produce an artifact
    marked suitable for the full-data submission.
    """
    smoke = os.environ.get('ECG_CHAGAS_SMOKE', '') == '1'
    require(not pause_after_cycles or smoke, 'Pause injection is QA-only')
    require(qa_model_factory is None or smoke, 'Custom models are QA-only')
    require(role in MODEL_FILES, 'Select the PL or DEMO branch')
    require(role == 'PL' or qa_model_factory is None, 'DEMO QA uses its production architecture')
    require(workers >= 0 and threads > 0, 'Invalid CPU resource limits')
    from model_full import build_model
    from transforms_full import normalize_supervised_batch, augment_supervised_batch
    base = Path(__file__).resolve().parent
    source_shas = {name: file_sha(base / name) for name in FROZEN_SOURCES}
    require(source_shas == FROZEN_SOURCES, 'Frozen PL model or transform source changed')
    folder = Path(model_folder).resolve(); folder.mkdir(parents=True, exist_ok=True)
    initialization_path = Path(initialization_path or base / 'assets' / 'pl_initialization.pt')
    rows = read_manifest(prepared.get('manifest', prepared.get('manifest_path')))
    full_records = len(rows)
    manifest_sha = hashlib.sha256(canonical(rows).encode()).hexdigest()
    if smoke:
        limit = int(os.environ.get('ECG_CHAGAS_SMOKE_RECORDS', '512'))
        require(limit > 0, 'Invalid smoke record limit'); rows = rows[:limit]
    data = prepared.get('dataset')
    require(data is None or len(rows) == full_records, 'Custom datasets must already match explicit QA manifest')
    metadata = {}
    features = None
    if role == 'DEMO':
        import demographics
        require(data is None, 'DEMO uses manifest-bound demographics')
        features, stats = demographics.training_vectors(rows, qa_only=smoke)
        metadata['demographics'] = stats
        source_shas['demographics.py'] = file_sha(demographics.__file__)
    data = data if data is not None else TrainingCacheDataset(prepared['signals_path'], rows, features)
    require(len(data) == len(rows), 'Dataset and manifest lengths differ')
    batch_size = 256
    head_cycles = joint_cycles = 1 if smoke else None
    if not smoke: head_cycles, joint_cycles = 2, 12
    device = str(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    seed_all(threads)
    model = qa_model_factory() if qa_model_factory is not None else build_model(role)
    initial, initial_hashes = load_initialization(model, initialization_path, qa_fixture=qa_model_factory is not None,
                                                 role=role)
    config = {'version': VERSION, 'role': role, **metadata, 'seed': SEED, 'qa_only': smoke, 'training_records': len(rows),
              'supplied_eligible_records': full_records, 'training_manifest_sha256': manifest_sha,
              'raw_positive_records': sum(row['raw_label'] for row in rows),
              'source_counts': {source: sum(row['source'] == source for row in rows) for source in SOURCES},
              'prepared_data': prepared.get('metadata', {}), 'initialization_file_sha256': file_sha(initialization_path),
              'initial_module_sha256': initial_hashes, 'source_ssl_sha256': SOURCE_SSL_SHA,
              'reference_SSL_ledger': {'cycles': 20, 'updates': 22840, 'records': 5845920, 'original_fit_records': 292296,
                                       'new_SSL_updates': 0, 'all_public_SSL_retraining': False},
              'head_cycles': head_cycles, 'joint_cycles': joint_cycles, 'batch_size': batch_size,
              'keep_partial_batch': True, 'sampler': 'natural_once_each_record_per_cycle',
              'optimizer': 'AdamW', 'weight_decay': 1e-4, 'gradient_clip_norm': 1., 'precision': 'float32',
              'fixed_target': 'CODE float32(.2+.6*raw); strong-source supplied raw labels unchanged (actual SaMi1/PTB0)',
              'loss': 'mean(5**raw_label * BCEWithLogits(logit, fixed_target))',
              'history': False, 'ranking': False, 'OOF': False, 'self_training': False,
              'LR_calendar': {'head': [1e-3], 'joint1_5': [1e-4, 1e-3], 'joint6_10': [3e-5, 3e-4], 'joint11_12': [1e-5, 1e-4]},
              'selection': 'fixed final JOINT endpoint; no fitting-data model selection',
              'validation_records': 0, 'source_sha256': {**source_shas, 'pl_training.py': file_sha(__file__)},
              'device': device, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'workers': workers, 'threads': threads, 'torch_version': str(torch.__version__)}
    config['fingerprint'] = hashlib.sha256(canonical(config).encode()).hexdigest()
    with TrainingLock(folder / '.pl_training.lock'):
        return _train_locked(model, data, rows, initial, config, folder, verbose, pause_after_cycles,
                             normalize_supervised_batch, augment_supervised_batch)


def _train_locked(model, data, rows, initial, config, folder, verbose, pause_after_cycles, normalize, augment):
    config_path = folder / 'training_config.json'; checkpoint_path = folder / 'training_last.pt'
    role = config['role']
    model_path = folder / MODEL_FILES[role]
    if config_path.exists():
        require(json.loads(config_path.read_text()) == config, 'Existing full-training configuration changed')
    else:
        require(not checkpoint_path.exists() and not model_path.exists(), 'Unbound existing model/checkpoint')
        atomic_json(config_path, config)
    state = {'phase': 'head', 'cycle': 0, 'completed_cycles': {'head': 0, 'joint': 0}, 'global_step': 0,
             'phase_updates': {'head': 0, 'joint': 0}, 'phase_exposure': {'head': 0, 'joint': 0},
             'phase_positive_exposure': {'head': 0, 'joint': 0}, 'complete': False, 'seconds': 0.}
    model = model.to(config['device'], dtype=torch.float32)
    resumed = load_torch(checkpoint_path) if checkpoint_path.exists() else None
    if resumed is not None:
        require(resumed['fingerprint'] == config['fingerprint'] and resumed['config'] == config, 'Resume integrity differs')
        state = resumed['state']; model.load_state_dict(resumed['model'], strict=True)
    optimizer = configure_phase(model, state['phase'])
    generator = private_generator(state['phase'], config['device'])
    pl_generator = private_generator('powerline_' + state['phase'], config['device'])
    if resumed is not None:
        optimizer.load_state_dict(resumed['optimizer']); generator.set_state(resumed['transform_rng'])
        pl_generator.set_state(resumed['pl_transform_rng']); restore_rng(resumed['rng'])
    else:
        restore_rng(initial['rng'], allow_cpu_parent=True)
    clock = time.perf_counter()
    def commit(status):
        nonlocal clock
        now = time.perf_counter(); state['seconds'] += now - clock; clock = now
        payload = {'fingerprint': config['fingerprint'], 'config': config, 'state': state,
                   'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
                   'transform_rng': generator.get_state(), 'pl_transform_rng': pl_generator.get_state()}
        atomic_torch(checkpoint_path, payload)
        atomic_json(folder / 'training_status.json', {**state, 'status': status, 'fingerprint': config['fingerprint'],
                                                       'qa_only': config['qa_only'], 'validation_records': 0})
    try:
        while not state['complete']:
            phase = state['phase']; cycle = state['cycle']; start = time.perf_counter()
            rates = phase_lrs(phase, cycle)
            for group, rate in zip(optimizer.param_groups, rates): group['lr'] = rate
            order = epoch_indices(len(rows), phase, cycle)
            require(np.array_equal(np.sort(order), np.arange(len(rows))), 'Natural coverage permutation differs')
            worker_generator = torch.Generator().manual_seed(SEED + 12345 + cycle + 101 * (1 if phase == 'head' else 2))
            loader = DataLoader(data, batch_size=config['batch_size'], sampler=order.tolist(),
                                num_workers=config['workers'], drop_last=False, generator=worker_generator,
                                pin_memory=torch.device(config['device']).type == 'cuda')
            records = positives = updates = 0; loss_sum = 0.; counts = np.zeros(len(rows), np.uint8)
            for batch in loader:
                positions = np.asarray(batch['position'], dtype=np.int64); n = len(positions)
                require(np.array_equal(positions, order[records:records+n]), 'Loader order differs')
                wave = batch['waveform'].to(config['device'], dtype=torch.float32)
                starts = batch['valid_start'].to(config['device']); lengths = batch['valid_samples'].to(config['device'])
                normalized = normalize(wave, starts, lengths, record_ids=batch['record_id'])
                transformed = augment(normalized['input'], starts, lengths, generator, role=role, pl_generator=pl_generator,
                                      view='strong', record_ids=batch['record_id'])
                optimizer.zero_grad(set_to_none=True)
                kwargs = {'demographics': batch['demographics'].to(config['device'])} if role == 'DEMO' else {}
                logits = model.forward_supervised(transformed['input'], transformed['available'], **kwargs)
                require(logits.shape == (n,) and bool(torch.isfinite(logits).all()), 'Nonfinite training logits')
                raw = batch['raw_label'].to(config['device'], dtype=torch.float32)
                target = batch['target'].to(config['device'], dtype=torch.float32)
                expected_raw = torch.tensor([rows[int(p)]['raw_label'] for p in positions], device=config['device'], dtype=torch.float32)
                expected_target = torch.tensor([rows[int(p)]['target'] for p in positions], device=config['device'], dtype=torch.float32)
                require(torch.equal(raw, expected_raw) and torch.equal(target, expected_target), 'Dataset labels/targets differ from manifest')
                loss = record_bce(logits, raw, target); require(bool(torch.isfinite(loss)), 'Nonfinite BCE')
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], 1., error_if_nonfinite=True)
                optimizer.step(); np.add.at(counts, positions, 1)
                records += n; positives += int(raw.sum()); updates += 1; loss_sum += float(loss.detach()) * n
            require(records == len(rows) and np.all(counts == 1), 'Full-data cycle did not present every case exactly once')
            require(updates == math.ceil(len(rows) / config['batch_size']), 'Partial tail was dropped')
            state['cycle'] += 1; state['completed_cycles'][phase] += 1; state['global_step'] += updates
            state['phase_updates'][phase] += updates; state['phase_exposure'][phase] += records
            state['phase_positive_exposure'][phase] += positives
            payload = {'phase': phase, 'phase_cycle': state['cycle'], 'records': records, 'raw_positive': positives,
                       'updates': updates, 'last_batch_records': records % config['batch_size'] or config['batch_size'],
                       'BCE': loss_sum / records, 'lr': rates, 'seconds': time.perf_counter() - start,
                       'all_cases_exactly_once': True, 'global_step': state['global_step'], 'validation_records': 0}
            atomic_json(folder / ('training_%s_%03d.json' % (phase, state['cycle'])), payload)
            if verbose: print(json.dumps(payload), flush=True)
            if phase == 'head' and state['cycle'] == config['head_cycles']:
                atomic_torch(folder / 'head_end.pt', {'model': model.state_dict(), 'phase': phase, 'cycle': state['cycle'],
                                                     'encoder_sha256': state_sha(model.encoder.state_dict()), 'fingerprint': config['fingerprint']})
                require(state_sha(model.encoder.state_dict()) == config['initial_module_sha256']['encoder'], 'Frozen HEAD modified encoder')
                state['phase'] = 'joint'; state['cycle'] = 0; optimizer = configure_phase(model, 'joint')
                generator = private_generator('joint', config['device']); pl_generator = private_generator('powerline_joint', config['device'])
            elif phase == 'joint' and state['cycle'] == config['joint_cycles']:
                state['complete'] = True
            commit('complete' if state['complete'] else 'running')
            if pause_after_cycles and sum(state['completed_cycles'].values()) >= pause_after_cycles and not state['complete']:
                commit('paused'); return state
        model_format = DEMO_FORMAT if role == 'DEMO' else FORMAT
        artifact = {'format': model_format, 'model': {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    'qa_only': config['qa_only'], 'training_fingerprint': config['fingerprint'],
                    'training': {'records': len(rows), 'head_cycles': config['head_cycles'], 'joint_cycles': config['joint_cycles'],
                                 'new_supervised_updates': state['global_step'], 'new_SSL_updates': 0,
                                 'phase_updates': state['phase_updates'], 'phase_exposure': state['phase_exposure'],
                                 'phase_positive_exposure': state['phase_positive_exposure'],
                                 'validation_selection': False, 'source_ssl_sha256': SOURCE_SSL_SHA},
                    'model_module_sha256': {name: state_sha(getattr(model, name).state_dict()) for name in INITIAL_SHAS}}
        if role == 'DEMO':
            artifact['demographics'] = config['demographics']
        atomic_torch(model_path, artifact)
        atomic_json(folder / 'training_complete.json', {**state, 'format': model_format, 'qa_only': config['qa_only'],
                                                        'model_sha256': file_sha(model_path),
                                                        'fingerprint': config['fingerprint'], 'validation_selection': False})
        return state
    except BaseException as error:
        atomic_json(folder / 'training_failure.json', {'exception': type(error).__name__, 'message': str(error),
                                                       'last_committed_phase': state['phase'], 'last_committed_cycle': state['cycle'],
                                                       'resume_boundary': 'last complete cycle', 'fingerprint': config['fingerprint']})
        raise
    finally:
        if hasattr(data, 'close'): data.close()


def train_pl(data_folder, model_folder, verbose=False):
    """Official train_model entry: build the supplied WFDB data offline and fit."""
    from pl_data import prepare_training_cache
    prepared = prepare_training_cache(data_folder, Path(model_folder) / 'training_cache', verbose=verbose)
    return train_prepared(prepared, model_folder, verbose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-cache', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, help='Override manifest.csv with an aligned demographic manifest')
    parser.add_argument('--model-folder', type=Path, required=True)
    parser.add_argument('--initialization', type=Path)
    parser.add_argument('--role', choices=MODEL_FILES, default='PL')
    parser.add_argument('--device'); parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(); cache = args.prepared_cache
    prepared = {'manifest_path': args.manifest or cache / 'manifest.csv', 'signals_path': cache / 'signals.npy',
                'metadata': json.loads((cache / 'metadata.json').read_text())}
    train_prepared(prepared, args.model_folder, True, initialization_path=args.initialization,
                   device=args.device, workers=args.workers, threads=args.threads, role=args.role)


if __name__ == '__main__': main()
