import torch
import torchaudio
from torch.utils.data import DataLoader
from .config import * # Imports constants from config.py

# 1. Transformations
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
)
amplitude_to_db = torchaudio.transforms.AmplitudeToDB(top_db=80.0)

def waveform_to_log_mel(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.dim() == 2:
        waveform = waveform.squeeze(0)
    m = mel_transform(waveform)
    db = amplitude_to_db(m)
    return db

# 2. Collate Function (Handles batching)
def get_labels(train_ds):
    # Helper to get class labels from the dataset
    return sorted(list(set(sample[2] for sample in train_ds)))

def get_collate_fn(label_to_index):
    def collate_fn(batch):
        waveforms = [item[0].squeeze(0) for item in batch]
        labels_str = [item[2] for item in batch]
        
        # Pad waveforms
        lengths = [w.shape[-1] for w in waveforms]
        max_len = max(lengths)
        padded = []
        for w in waveforms:
            if w.shape[-1] < max_len:
                pad = torch.zeros(max_len - w.shape[-1])
                padded.append(torch.cat([w, pad], dim=0))
            else:
                padded.append(w)
        
        waveforms_tensor = torch.stack(padded) # [B, T]
        
        # Compute Log-Mels
        log_mels = []
        for w in waveforms_tensor:
            log_mel = waveform_to_log_mel(w)
            log_mels.append(log_mel)
        
        log_mels = torch.stack(log_mels).unsqueeze(1) # [B, 1, n_mels, time]
        label_ids = torch.tensor([label_to_index[s] for s in labels_str], dtype=torch.long)
        
        return waveforms_tensor, log_mels, label_ids
    return collate_fn

# 3. Data Loader Builder
def get_dataloaders():
    print("Initializing Datasets...")
    # Using download=True only for training to ensure data exists
    train_ds = torchaudio.datasets.SPEECHCOMMANDS(root="./", subset="training", download=True)
    val_ds = torchaudio.datasets.SPEECHCOMMANDS(root="./", subset="validation", download=True)
    test_ds = torchaudio.datasets.SPEECHCOMMANDS(root="./", subset="testing", download=True)
    
    labels = get_labels(train_ds)
    label_to_index = {label: i for i, label in enumerate(labels)}
    num_classes = len(labels)
    
    collate = get_collate_fn(label_to_index)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=NUM_WORKERS)
    
    return train_loader, val_loader, test_loader, num_classes, labels