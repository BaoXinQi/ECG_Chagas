# ECG_Chagas

An ensemble of two small 100 Hz residual CNNs for Chagas screening in the
2025 George B. Moody PhysioNet Challenge. PL uses the ECG waveform alone.
DEMO conditions the projected ECG features on the age and sex fields in the WFDB
header. The entry averages their two logits with equal weights and applies a
sigmoid. The official score uses the highest-scoring 5% of the cohort. The
required secondary binary output uses a probability threshold of 0.5.

## Model and training

Both branches pool the final two encoder stages over observed samples, excluding
padding. PL uses power-line harmonics as its additive noise augmentation. DEMO
uses Gaussian noise and modulates the ECG features with a small network taking
age, sex and two missingness indicators. Age is capped at 89 and missing age is
imputed with the median capped age of the fitting records. Sex is encoded as 0
for female, 1 for male and 0.5 when unavailable. When age and sex are both
unavailable, DEMO bypasses demographic modulation for that recording.

Both branches use the same encoder and original untrained classification head
initialization. The encoder was pretrained for 20 cycles to reconstruct masked
segments on 292,296 public Challenge training recordings in the original
development split (273,573 CODE-15%, 1,305 SaMi-Trop and 17,418 PTB-XL).
Pretraining used neither Chagas labels nor private Challenge data.

The bundled branches were each fitted on the same 366,163 usable public labeled
records, including the public data that served as local development holdouts.
There were 342,733 CODE-15% records (6,559 positive), 1,631 SaMi-Trop records
(all positive) and 21,799 PTB-XL records (all negative). We excluded records
without a supplied binary Chagas label, 669 all-zero records, and 22 records
with less than one second of recorded signal. WFDB gains, baselines and named
leads are decoded before filtering and resampling. Training uses the supplied
source fields for signal scale and target construction. Inference uses a
common physical-unit pipeline and requires no dataset or patient identifier.

CODE-15% targets are 0.8 for reported positives and 0.2 for reported negatives.
SaMi-Trop and PTB-XL retain their supplied binary labels. Each cycle presents
each ECG once and weights each positive term in the binary cross-entropy by
five. Training uses AdamW, batch size 256 and two cycles of head fitting
followed by twelve cycles of joint fine-tuning. The full-data fits each used
20,034 supervised updates. The initial head learning rate is 0.001. During
joint fine-tuning, encoder and head learning rates are respectively
(0.0001, 0.001) for cycles 1–5, (0.00003, 0.0003) for cycles 6–10, and
(0.00001, 0.0001) for cycles 11–12. The final cycle was fixed before fitting,
with the two branches combined in logit space as in the development comparison.

## Run

The Challenge wrappers `train_model.py`, `run_model.py` and `helper_code.py`
are from the official Python example at commit
`6d26eec583200734bb03e08955df430f65ed2bc5`.

```sh
docker build -t ecg-chagas .
python train_model.py -d /path/to/training_wfdb -m /path/to/model -v
python run_model.py -d /path/to/evaluation_wfdb -m /path/to/model -o /path/to/outputs -v
```

The training command reads the supplied WFDB data, fits both branches with the
bundled SSL initialization, and writes `ensemble.pt` to the requested model
directory. GPU is recommended for full-corpus training. Both training and
inference run without network access once the image is built. Use a writable
temporary location with at least 10 GB of free space during training.

For direct evaluation of the bundled frozen full-data checkpoint, point
`run_model.py` to an empty model directory. This route is available if the
organizers choose to score the prebuilt checkpoint. Inference supports CPU and logs
which checkpoint it loaded in verbose mode. The Docker image copies the frozen
checkpoint to `assets/` so it remains available when the runner mounts a model
directory over `/challenge/model`. The package contains no training records or
patient-level predictions.

The SHA-256 of the bundled `model/ensemble.pt` is
`e5dfd3f7843efd73825520873526f5e7c7310de0154a66b41bdf030356e9f8be`.

Datasets: [CODE-15%](https://zenodo.org/records/4916206),
[SaMi-Trop](https://zenodo.org/records/4905618),
[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), and
[the official Challenge data and labels](https://moody-challenge.physionet.org/2025/#data).
