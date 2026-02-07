# Efficient Keyword Spotting via Knowledge Distillation

## Project Overview
This project implements **Knowledge Distillation (KD)** to train a lightweight **ResNet-15** "Student" model for Keyword Spotting (KWS), guided by a large pre-trained **Wav2Vec 2.0** "Teacher" model.


## Key Results
| Model | Architecture | Input | Accuracy (Test) |
| :--- | :--- | :--- | :--- |
| **Teacher** | Wav2Vec 2.0 (Frozen) + Conv Head | Raw Waveform | ~84.5% |
| **Student** | **ResNet-15 (Wide)** | **Log-Mel Spectrogram** | **94.82%** |

> **Note:** The Student model outperformed the Teacher, demonstrating that a specialized CNN architecture (ResNet) operating on Spectrograms captures phonetic features better than a lightly fine-tuned Transformer for this specific task.

## Tech Stack
* **Framework:** PyTorch, Torchaudio
* **Models:** Wav2Vec 2.0 (HuggingFace Transformers), Custom ResNet-15
* **Dataset:** Google Speech Commands (v0.02)
* **Techniques:** Knowledge Distillation, Transfer Learning, Mel-Spectrogram Signal Processing

## How It Works
1. **Teacher:** A `facebook/wav2vec2-base` model extracts features from raw audio. A small convolutional head is trained on top of it.
2. **Student:** A ResNet-15 model takes **Log-Mel Spectrograms** as input (treating audio like an image).
3. **Distillation:** The Student learns from two sources:
    * **Ground Truth:** Standard Cross-Entropy Loss.
    * **Teacher's Soft Labels:** Kullback-Leibler (KL) Divergence Loss to mimic the Teacher's reasoning.

## Performance & Loss Function
The training pipeline uses a weighted loss function:

$$Loss = \alpha \cdot L_{CE} + (1 - \alpha) \cdot T^2 \cdot L_{KD}$$

* **Temperature (T):** 4.0
* **Alpha ($\alpha$):** 0.7

## Project Structure
```text
ResNet15-KWS-Distillation/
├── main.ipynb             # Driver notebook (Training & Evaluation)
├── requirements.txt       # Dependencies
├── src/
│   ├── config.py          # Hyperparameters (LR, Epochs, Alpha)
│   ├── dataset.py         # Data loading & Spectrogram transformation
│   ├── models.py          # Wav2VecTeacher & ResNetStudent architectures
│   ├── trainer.py         # Training loops & KD logic
│   └── utils.py           # Plotting & Visualization tools
```
## Installation & Usage

**Clone the repository:**
   ```bash
   git clone [https://github.com/kaif-23/ResNet15-KWS-Distillation.git]
  
```
 ```
 cd ResNet15-KWS-Distillation
```
```
pip install -r requirements.txt
```
**Run the Project:**

Open main.ipynb in Jupyter Notebook or VS Code. Run all cells to download the dataset and start training.

## References
**Wav2Vec 2.0:** Baevski, A., et al. "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations." NeurIPS 2020.

**ResNet:** He, K., et al. "Deep Residual Learning for Image Recognition." CVPR 2016.

**Dataset:** Warden, P. "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition." arXiv 2018.
