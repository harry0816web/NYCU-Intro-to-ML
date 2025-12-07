GTZAN Music Genre Classification
================================

Overview
- Uses GTZAN dataset with automatic Kaggle download.
- Waveforms are transformed to 64-bin Mel spectrograms and fed to a CNN (or any model you define in `model.py`).
- Training/validation/test splits are created on the fly; best checkpoint is saved during training.

Setup
- Place your Kaggle API token at `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME`/`KAGGLE_KEY`).
- Install deps (example): `pip install torch torchaudio kaggle`.
- Repository ignores `Final_Project/data/` in `.gitignore`; data stays local.

Usage
- Define your model class in `model.py`. It should accept `n_classes` (or `num_classes`) and optionally `n_mels`, and output logits for `CrossEntropyLoss`.
- Run training:
  ```
  python Final_Project/main.py --model CNNBaseline --epochs 10 --batch-size 32
  ```
  Common flags:
  - `--model`: class name from `model.py`
  - `--epochs`: default 10
  - `--batch-size`: default 32
  - `--lr`: learning rate (default 1e-3)
  - `--weight-decay`: default 1e-4
  - `--val-split` / `--test-split`: fractions (default 0.1 / 0.1)
  - `--checkpoint`: path to save best model (default `checkpoints/best.pt`)
  - `--sample-rate` and `--n-mels`: audio preprocessing (defaults 22050, 64)

Notes
- Data download: first run will pull GTZAN via Kaggle into `./data/Data/genres_original`.
- Input shape to models when using the default transform: `[batch, 1, n_mels, time]`.
- Checkpointing: best validation accuracy is saved to the path in `--checkpoint`.
