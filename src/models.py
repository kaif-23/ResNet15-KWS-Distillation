import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model

# --- TEACHER MODEL ---
class Wav2KWSTeacher(nn.Module):
    def __init__(self, num_classes: int, wav2vec_model_name: str = "facebook/wav2vec2-base"):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained(wav2vec_model_name)
        # Freeze backbone
        for param in self.wav2vec.parameters():
            param.requires_grad = False
            
        hidden_dim = self.wav2vec.config.hidden_size 
        self.conv1 = nn.Conv1d(hidden_dim, 512, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(512)
        self.conv2 = nn.Conv1d(512, 256, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(256)
        self.conv3 = nn.Conv1d(256, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, waveforms):
        outputs = self.wav2vec(waveforms, return_dict=True)
        hidden = outputs.last_hidden_state 
        hidden = hidden.transpose(1, 2) # [B, C, T]
        x = F.relu(self.bn1(self.conv1(hidden)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

# --- STUDENT HELPERS ---
class BasicBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

# --- STUDENT MODEL (ResNet-15 Wide) ---
class ResNetStudent15(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.in_ch = 48
        self.conv1 = nn.Conv2d(1, 48, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.layer1 = self._make_layer(48, 2, stride=1)
        self.layer2 = self._make_layer(96, 2, stride=2)
        self.layer3 = self._make_layer(192, 2, stride=2)
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(192, num_classes)

    def _make_layer(self, out_ch, num_blocks, stride):
        layers = []
        strides = [stride] + [1]*(num_blocks-1)
        for s in strides:
            layers.append(BasicBlock2D(self.in_ch, out_ch, stride=s))
            self.in_ch = out_ch
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x).view(x.size(0), -1)
        return self.fc(x)