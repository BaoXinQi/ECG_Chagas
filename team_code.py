"""Entry points for the George B. Moody PhysioNet Challenge 2025."""
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from model_full import build_model
from signal_io import UnusableSignal, read_signal
from transforms_full import normalize_supervised_batch


MODEL_FILE = 'pl_model.pt'
MODEL_FORMAT = 'ecg-chagas-pl-v1'
ENTRY = Path(__file__).resolve().parent
PACKAGED_MODEL = ENTRY / 'assets' / MODEL_FILE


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
        state = train_prepared(prepared, work / 'output', verbose=verbose)
        staged = folder / (MODEL_FILE + '.tmp')
        shutil.copyfile(work / 'output' / MODEL_FILE, staged)
        staged.replace(folder / MODEL_FILE)
    return state


def load_model(model_folder, verbose):
    trained = Path(model_folder) / MODEL_FILE
    if not trained.is_file():
        model_directory = Path(model_folder)
        if model_directory.exists() and any(model_directory.iterdir()):
            raise FileNotFoundError(f'Missing trained model in nonempty directory {model_directory}')
        trained = PACKAGED_MODEL if PACKAGED_MODEL.is_file() else ENTRY / 'model' / MODEL_FILE
    payload = torch.load(trained, map_location='cpu', weights_only=True)
    if payload.get('format') != MODEL_FORMAT:
        raise ValueError(f'Unrecognized PL checkpoint format in {trained}')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = build_model('PL')
    model.load_state_dict(payload['model'], strict=True)
    model.eval().requires_grad_(False)
    if verbose:
        print(f'Loaded PL weights from {trained}')
    return model


def run_model(record, model, verbose):
    try:
        wave, start, length = read_signal(record)
    except UnusableSignal as exc:
        if verbose:
            print(f'No usable ECG in {record}: {exc}')
        return 0, 0.0

    with torch.inference_mode():
        waveform = torch.from_numpy(wave.astype('float32')).unsqueeze(0)
        normalized = normalize_supervised_batch(waveform, torch.tensor([start]), torch.tensor([length]))
        logit = model.forward_supervised(normalized['input'], normalized['available'])
        probability = float(logit.double().sigmoid().item())
    return int(probability >= .5), probability
