# ECG_Chagas

ECG-only screening for Chagas disease for the 2025 George B. Moody PhysioNet Challenge. The entry predicts a probability from a 12-lead WFDB record. The official scoring code ranks those probabilities at the 5% referral capacity. The required secondary binary output uses a fixed probability threshold of 0.5.

## Model and data

PL uses a small, 100 Hz residual CNN with features pooled from the final two encoder stages. The starting encoder was trained for 20 cycles to reconstruct masked ECG segments from 292,296 public Challenge recordings in our original development training split (273,573 CODE-15%, 1,305 SaMi-Trop and 17,418 PTB-XL). The initialization also contains the original untrained classification head. The pretraining did not use Chagas labels or private Challenge data. The 12-lead model uses no demographic, database, or patient identifier at inference.

Training uses all eligible labeled WFDB records supplied in `data_folder`. In our full-data run we use the union of public training, development-validation and development-test records, including readable cross-split duplicates previously excluded solely to keep the development splits independent. We use the provided labels, with CODE-15% targets of 0.8 for reported positives and 0.2 for reported negatives. SaMi-Trop and PTB-XL retain their binary targets. Training samples each record once per cycle and multiplies positive-record BCE terms by five. Augmentation includes temporal crop/shift, gain, baseline drift and power-line interference. The fixed recipe trains the classifier for two cycles and then jointly fine-tunes the encoder and classifier for twelve. The final checkpoint is fixed in advance. The previous development validation score is not a score of the full-data checkpoint.

The packaged run used 366,163 records, including 8,190 positive labels. The source totals were 342,733 CODE-15% (6,559 positives), 1,631 SaMi-Trop (all positive), and 21,799 PTB-XL (all negative). We excluded records without a supplied Chagas label, 669 all-zero ECGs and 22 ECGs with less than one second of recorded signal. Training completed 20,034 supervised updates. The SHA-256 of `model/pl_model.pt` is `f7a7e1aac471d3792b41cdc481a1d299ee66ff43a545f2afba2787f38f404a49`.

Training uses the header's source annotation to apply the CODE label policy and reproduce the public-source preprocessing scales. At inference, the same physical-unit pipeline is used for all records, with a common scale and no source annotation. WFDB gains, baselines and named leads are decoded before filtering and resampling. The model masks padding and normalizes only over recorded samples.

## Run

The Challenge wrappers `train_model.py`, `run_model.py`, and `helper_code.py` are unchanged from the official Python example at `6d26eec583200734bb03e08955df430f65ed2bc5`. The Docker image contains the weights and dependencies needed for network-free execution. Mount the WFDB training data read-only and use a writable output directory for generated models.

```sh
python train_model.py -d /path/to/training_wfdb -m /path/to/model -v
python run_model.py -d /path/to/blind_wfdb -m /path/to/model -o /path/to/outputs
```

The train wrapper writes `pl_model.pt` into the supplied model directory. Inference loads that file when present. If the supplied directory is absent or empty, inference uses the packaged full-data checkpoint in `model/pl_model.pt`. The Docker image copies it to `assets/` so that the standard mount at `/challenge/model` cannot hide it. `assets/pl_initialization.pt` is only used for training. The wrapper stores its temporary waveform cache outside the persistent model directory. No training recordings or patient-level outputs are included.

```sh
docker build -t ecg-chagas .
```

Use an NVIDIA-compatible container runtime for GPU training. Inference is supported on CPU. The repository's container check uses generated WFDB inputs and separate network-disabled containers for training and inference.

Dataset references: [CODE-15%](https://zenodo.org/records/4916206), [SaMi-Trop](https://zenodo.org/records/4905618), [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), and the [official training data and labels](https://moody-challenge.physionet.org/2025/#data).
