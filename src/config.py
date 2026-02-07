import torch

# Audio Settings
SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160

# Training Settings
BATCH_SIZE = 128
TEACHER_LR = 1e-4
STUDENT_LR = 1e-3
EPOCHS_TEACHER = 4
EPOCHS_STUDENT = 12
TEMPERATURE = 4.0
ALPHA = 0.7
SEED = 42
NUM_WORKERS = 0 # Set to 0 for Windows, 2 or 4 for Linux

# Compute
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

