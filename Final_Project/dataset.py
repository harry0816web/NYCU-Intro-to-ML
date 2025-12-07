import os
import glob
import torch
import torchaudio
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence

class GTZANMelDataset(Dataset):
    def __init__(self, root_dir, sample_rate=22050, n_mels=128, n_fft=1024, hop_length=512, segment_seconds=3):
        self.root_dir = root_dir
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.segment_seconds = segment_seconds
        
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB()
        
        self.genres = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {genre: i for i, genre in enumerate(self.genres)}
        
        self.segments = []
        self._prepare_data()

    def _prepare_data(self):
        print("Preprocessing data... this might take a minute.")
        for genre in self.genres:
            genre_dir = os.path.join(self.root_dir, genre)
            file_list = glob.glob(os.path.join(genre_dir, "*.wav"))
            
            for file_path in file_list:
                if "jazz.00054.wav" in file_path:
                    # Skip known corrupted file
                    continue
                try:
                    label = self.class_to_idx[genre]
                    segs = self._load_and_segment(file_path)
                    for seg in segs:
                        self.segments.append((seg, label))
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")
        print(f"Processed {len(self.segments)} segments.")

    def _load_and_segment(self, path):
        wav, sr = torchaudio.load(path)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        
        # Convert to mono if stereo
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
            
        seg_len = int(self.segment_seconds * self.sample_rate)
        segments = []
        
        # If audio is shorter than segment length, pad it
        if wav.shape[-1] < seg_len:
            pad_len = seg_len - wav.shape[-1]
            wav = torch.nn.functional.pad(wav, (0, pad_len))
            
        for start in range(0, wav.shape[-1] - seg_len + 1, seg_len):
            seg = wav[:, start:start+seg_len]
            spec = self.mel_transform(seg)
            spec_db = self.db_transform(spec)
            # [1, n_mels, T] -> [T, n_mels]
            spec_db = spec_db.squeeze(0).transpose(0, 1)
            segments.append(spec_db)
            
        return segments

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]

def mel_collate_fn(batch):
    # batch is list of (spec, label)
    specs, labels = zip(*batch)
    # specs: list of [T, n_mels]
    # Pad just in case, though we fixed segment length
    specs_padded = pad_sequence(specs, batch_first=True) 
    labels = torch.tensor(labels, dtype=torch.long)
    return specs_padded, labels

def download_gtzan_if_missing(download_path='./data'):
    """
    Downloads GTZAN from Kaggle automatically if not present.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi
    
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

def get_dataloaders(root_dir, dataset_cls=GTZANMelDataset, collate_fn=mel_collate_fn, batch_size=32, split_ratio=(0.8, 0.1, 0.1), **dataset_kwargs):
    # Check if we need to download based on root_dir parent
    # Assuming root_dir is like .../Data/genres_original
    # We can try to infer the download path or just rely on the user calling download separately.
    # But to be safe, let's just check if root_dir exists.
    if not os.path.exists(root_dir):
        # Try to download to a default location if root_dir looks like the default one
        # or just warn.
        # Let's try to download to './data' if the path contains 'data'
        print(f"⚠️ Directory {root_dir} does not exist.")
        # Heuristic: if root_dir is relative and starts with ./data, try downloading
        if 'data' in root_dir:
             download_base = root_dir.split('Data')[0] # simple heuristic
             if not download_base: download_base = './data'
             print(f"Attempting to download to {download_base}...")
             download_gtzan_if_missing(download_base)
    
    dataset = dataset_cls(root_dir, **dataset_kwargs)
    
    total_size = len(dataset)
    train_size = int(total_size * split_ratio[0])
    val_size = int(total_size * split_ratio[1])
    test_size = total_size - train_size - val_size
    
    # Handle rounding errors
    if train_size + val_size + test_size != total_size:
        train_size = total_size - val_size - test_size

    train_set, val_set, test_set = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    return train_loader, val_loader, test_loader
