import os
import glob
import torch
import torchaudio
import pandas as pd
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split
from kaggle.api.kaggle_api_extended import KaggleApi

# --- Part 1: Auto-Downloader ---
def download_gtzan_if_missing(download_path='./data'):
    """
    Downloads GTZAN from Kaggle automatically if not present.
    """
    # The Kaggle dataset extracts into this specific subfolder structure
    sounds_folder = os.path.join(download_path, 'Data', 'genres_original')
    images_folder = os.path.join(download_path, 'Data', 'images_original')
    
    if os.path.exists(sounds_folder) and os.path.exists(images_folder):
        print(f"✅ Data found at {sounds_folder} and {images_folder}.")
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
class GTZANSounds(Dataset):
    def __init__(self, root_dir='./data/Data/genres_original', target_sample_rate=22050, num_samples=661500, csv_path=None):
        self.root_dir = root_dir
        self.target_sample_rate = target_sample_rate
        self.num_samples = num_samples 
        
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Directory {root_dir} does not exist. Did you run download_gtzan_if_missing()?")

        if csv_path:
            df = pd.read_csv(csv_path)
            path_col = next((c for c in ['path', 'filepath', 'file', 'filename'] if c in df.columns), None)
            label_col = next((c for c in ['label', 'genre', 'class'] if c in df.columns), None)
            if path_col is None or label_col is None:
                raise ValueError("CSV must contain path/file/filename and label/genre/class columns")
            paths = df[path_col].astype(str).tolist()
            labels = df[label_col].astype(str).tolist()
            self.files = [p if os.path.isabs(p) else os.path.join(root_dir, p) for p in paths]
            self.classes = sorted(list(set(labels)))
            self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
            self.labels = [self.class_to_idx[lbl] for lbl in labels]
        else:
            # recursive=True ensures we find files even if structure varies slightly
            self.files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
            # Remove the known corrupted file
            self.files = [f for f in self.files if "jazz.00054.wav" not in f]
            # folder name as label
            self.classes = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in self.files])))
            self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
            self.labels = [self.class_to_idx[os.path.basename(os.path.dirname(f))] for f in self.files]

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
        label = self.labels[idx]
        
        return signal, label

def get_sound_loaders(batch_size=32, val_ratio=0.2, csv_path=None, root_dir='./data/Data/genres_original'):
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
    
    dataset = GTZANSounds(root_dir=root_dir, target_sample_rate=22050, num_samples=661500, csv_path=csv_path)
    
    # Train/validation split
    val_size = int(val_ratio * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    
    # num_workers=2 speeds up data loading on Linux/WSL significantly
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader

# --- Part 3: Image Dataset ---
class GTZANImages(Dataset):
    def __init__(
        self,
        root_dir='./data/Data/images_original',
        csv_path=None,
        image_size=224,
    ):
        self.root_dir = root_dir
        self.csv_path = csv_path

        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Directory {root_dir} does not exist. Did you run download_gtzan_if_missing()?")

        if csv_path:
            df = pd.read_csv(csv_path)
            # try common column names
            path_col = next((c for c in ['path', 'filepath', 'file', 'filename'] if c in df.columns), None)
            label_col = next((c for c in ['label', 'genre', 'class'] if c in df.columns), None)
            if path_col is None or label_col is None:
                raise ValueError("CSV must contain path/file/filename and label/genre/class columns")
            paths = df[path_col].astype(str).tolist()
            labels = df[label_col].astype(str).tolist()
            # make paths absolute relative to root_dir if they are not already
            self.files = [p if os.path.isabs(p) else os.path.join(root_dir, p) for p in paths]
            self.classes = sorted(list(set(labels)))
            self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
            self.labels = [self.class_to_idx[lbl] for lbl in labels]
        else:
            # discover images by folder name as label
            self.files = glob.glob(os.path.join(root_dir, "**", "*.jpg"), recursive=True)
            self.files += glob.glob(os.path.join(root_dir, "**", "*.png"), recursive=True)
            if not self.files:
                raise FileNotFoundError(f"No images found under {root_dir}")
            self.classes = sorted(list(set([os.path.basename(os.path.dirname(f)) for f in self.files])))
            self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
            self.labels = [self.class_to_idx[os.path.basename(os.path.dirname(f))] for f in self.files]

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        label = self.labels[idx]
        with Image.open(img_path) as img:
            img = img.convert('RGB')
            img = self.transform(img)
        return img, label

def get_image_loaders(batch_size=32, val_ratio=0.2, image_size=224, csv_path=None, root_dir='./data/Data/images_original'):
    """
    Build DataLoaders for GTZAN images.

    Args:
        batch_size (int): batch size for both loaders.
        val_ratio (float): fraction of data for validation.
        image_size (int): resize target for square images.
        csv_path (str|None): optional CSV with file paths and labels.
        root_dir (str): root directory containing images_original.
    Returns:
        (train_loader, val_loader): DataLoaders for training and validation.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1 (exclusive)")

    download_gtzan_if_missing(os.path.dirname(os.path.dirname(root_dir)))

    dataset = GTZANImages(root_dir=root_dir, csv_path=csv_path, image_size=image_size)

    val_size = int(val_ratio * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader

if __name__ == "__main__":
    # Test the pipeline
    train_loader, val_loader = get_image_loaders()
    print(f"Train loader: {len(train_loader.dataset)} samples | Val loader: {len(val_loader.dataset)} samples")
    
    # Check one batch
    X, y = next(iter(train_loader))
    print(f"Input Shape: {X.shape}") # Should be [32, 1, 661500]
    print(f"Labels: {y}")
