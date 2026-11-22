"""Entry points for the George B. Moody PhysioNet Challenge 2025."""
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch

from demographics import header_values, vector
from helper_code import load_header
from model_full import build_model
from signal_io import UnusableSignal, read_signal
from transforms_full import normalize_supervised_batch


ROLE_FILES = {'PL': 'pl_model.pt', 'DEMO': 'demo_model.pt'}
ROLE_FORMATS = {'PL': 'ecg-chagas-pl-v1', 'DEMO': 'ecg-chagas-demo-v1'}
MODEL_FILE = 'ensemble.pt'
MODEL_FORMAT = 'ecg-chagas-ensemble-v1'
ENTRY = Path(__file__).resolve().parent
PACKAGED_MODEL = ENTRY / 'assets' / MODEL_FILE


class Ensemble(NamedTuple):
    pl: torch.nn.Module
    demo: torch.nn.Module
    age_median_capped: float


def _load_branches(payload):
    if payload.get('format') != MODEL_FORMAT:
        raise ValueError('Unrecognized ensemble checkpoint format')
    for role, expected in ROLE_FORMATS.items():
        if payload[role].get('format') != expected:
            raise ValueError(f'Unrecognized {role} checkpoint format')
    budget_fields = ('records', 'head_cycles', 'joint_cycles', 'new_supervised_updates')
    if (payload['PL']['qa_only'] != payload['DEMO']['qa_only'] or
            any(payload['PL']['training'][field] != payload['DEMO']['training'][field]
                for field in budget_fields)):
        raise ValueError('PL and DEMO checkpoints use different training budgets')
    median = float(payload['DEMO']['demographics']['age_median_capped'])
    if not math.isfinite(median) or not 0 <= median <= 89:
        raise ValueError('DEMO checkpoint contains an invalid training age median')
    branches = {}
    for role in ROLE_FILES:
        branch = build_model(role)
        branch.load_state_dict(payload[role]['model'], strict=True)
        branches[role] = branch.eval().requires_grad_(False)
    return Ensemble(branches['PL'], branches['DEMO'], median)


def write_ensemble(pl_path, demo_path, destination):
    """Atomically write the two validated branches as one portable checkpoint."""
    payload = {
        'format': MODEL_FORMAT,
        'PL': torch.load(pl_path, map_location='cpu', weights_only=True),
        'DEMO': torch.load(demo_path, map_location='cpu', weights_only=True),
    }
    _load_branches(payload)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ecg-chagas-stage-', dir=destination.parent) as scratch:
        staged = Path(scratch) / MODEL_FILE
        torch.save(payload, staged)
        staged.replace(destination)


def train_model(data_folder, model_folder, verbose):
    from pl_data import prepare_training_cache
    from pl_training import train_prepared

    # Persist only the successful model across stages. Training waveforms and
    # optimizer state belong to the temporary training environment.
    folder = Path(model_folder)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='ecg-chagas-train-') as scratch:
        work = Path(scratch)
        prepared = prepare_training_cache(data_folder, work / 'cache', verbose=verbose)
        states = {role: train_prepared(prepared, work / role, verbose=verbose, role=role)
                  for role in ROLE_FILES}
        write_ensemble(work / 'PL' / ROLE_FILES['PL'], work / 'DEMO' / ROLE_FILES['DEMO'],
                       folder / MODEL_FILE)
    return states


def load_model(model_folder, verbose):
    model_directory = Path(model_folder)
    trained = model_directory / MODEL_FILE
    if not trained.is_file():
        if model_directory.exists() and any(model_directory.iterdir()):
            raise FileNotFoundError(f'Missing trained model in nonempty directory {model_directory}')
        trained = PACKAGED_MODEL if PACKAGED_MODEL.is_file() else ENTRY / 'model' / MODEL_FILE
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    payload = torch.load(trained, map_location='cpu', weights_only=True)
    model = _load_branches(payload)
    if verbose:
        print(f'Loaded PL and DEMO weights from {trained}')
    return model


def run_model(record, model, verbose):
    try:
        wave, start, length = read_signal(record)
    except UnusableSignal as exc:
        if verbose:
            print(f'No usable ECG in {record}: {exc}')
        return 0, 0.0

    age, is_male = header_values(load_header(str(record)))
    demographics = torch.from_numpy(vector(age, is_male, model.age_median_capped)).unsqueeze(0)
    with torch.inference_mode():
        waveform = torch.from_numpy(wave.astype('float32')).unsqueeze(0)
        normalized = normalize_supervised_batch(waveform, torch.tensor([start]), torch.tensor([length]))
        inputs = (normalized['input'], normalized['available'])
        pl_logit = model.pl.forward_supervised(*inputs)
        demo_logit = model.demo.forward_supervised(*inputs, demographics=demographics)
        # Match the development blend before converting the score to a probability.
        logit = (pl_logit.double() + demo_logit.double()) / 2
        probability = float(logit.sigmoid().item())
    return int(probability >= .5), probability
