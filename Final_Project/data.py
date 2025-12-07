import os
import glob
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader, random_split
from kaggle.api.kaggle_api_extended import KaggleApi

# --- Part 1: Auto-Downloader ---
def download_gtzan_if_missing(download_path='./data'):
    """
    Downloads GTZAN from Kaggle automatically if not present.
    """
    # The Kaggle dataset extracts into this specific subfolder structure
    target_folder = os.path.join(download_path, 'Data', 'genres_original')
    
    if os.path.exists(target_folder):
        print(f"✅ Data found at {target_folder}.")
        return

    print("⬇️  Data not found. Starting download from Kaggle...")
    
    try:
        api = KaggleApi()
        api.authenticate()
    except OSError:
        raise RuntimeError("❌ Authentication failed. Ensure 'kaggle.json' is in ~/.kaggle/ or env vars are set.")

    if not os.path.exists(download_path):
        os.makedirs(download_path)

    try:
        # This specific dataset ID extracts as Data/genres_original/...
        api.dataset_download_files(
            'andradaolteanu/gtzan-dataset-music-genre-classification',
            path=download_path,
            unzip=True
        )
        print("✅ Download and extraction complete!")
    except Exception as e:
        print(f"❌ Download failed: {e}")

# --- Part 2: The Dataset Class ---
class GTZANKaggle(Dataset):
    def __init__(self, root_dir='./data/Data/genres_original', target_sample_rate=22050, num_samples=661500):
        self.root_dir = root_dir
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples 
        
        # Verify the directory exists before searching
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Directory {root_dir} does not exist. Did you run download_gtzan_if_missing()?")

        # recursive=True ensures we find files even if structure varies slightly
        self.files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
        
        # Remove the known corrupted file
        # We filter by filename regardless of full path to be safe
        self.files = [f for f in self.files if "jazz.00054.wav" not in f]
            
        # Extract classes from folder names safely (works on Windows & Linux)
        # Assumes structure: .../genre_name/filename.wav
        self.classes = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in self.files])))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        audio_path = self.files[idx]
        
        # Load audio
        # torchaudio loads as (Channels, Time) -> (1, 661500)
        signal, sr = torchaudio.load(audio_path)
        
        # Resample
        if sr != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.target_sample_rate)
            signal = resampler(signal)

        # Mix to mono if necessary (some GTZAN files might be stereo, though rare)
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)

        # Cut or Pad
        if signal.shape[1] > self.num_samples:
            signal = signal[:, :self.num_samples]
        elif signal.shape[1] < self.num_samples:
            pad_amount = self.num_samples - signal.shape[1]
            # Pad format is (left, right, top, bottom...)
            signal = torch.nn.functional.pad(signal, (0, pad_amount))

        # Get Label
        genre_name = os.path.basename(os.path.dirname(audio_path))
        label = self.class_to_idx[genre_name]
        
        return signal, label

def get_kaggle_loader(batch_size=32, val_ratio=0.2):
    """
    Build DataLoaders for train/validation with a configurable split ratio.

    Args:
        batch_size (int): batch size for both loaders.
        val_ratio (float): fraction of the dataset to use for validation (0 < val_ratio < 1).
    Returns:
        (train_loader, val_loader): DataLoaders for training and validation.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1 (exclusive)")

    # Ensure data is there before trying to load
    download_gtzan_if_missing()
    
    dataset = GTZANKaggle()
    
    # Train/validation split
    val_size = int(val_ratio * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    
    # num_workers=2 speeds up data loading on Linux/WSL significantly
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader

if __name__ == "__main__":
    # Test the pipeline
    train_loader, val_loader = get_kaggle_loader()
    print(f"Train loader: {len(train_loader.dataset)} samples | Val loader: {len(val_loader.dataset)} samples")
    
    # Check one batch
    X, y = next(iter(train_loader))
    print(f"Input Shape: {X.shape}") # Should be [32, 1, 661500]
    print(f"Labels: {y}")
