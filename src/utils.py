import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from .config import DEVICE

def plot_history(history):
    plt.figure(figsize=(10,4))
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title("Student Training Accuracy")
    plt.legend()
    plt.show()

def plot_confusion_matrix(model, loader, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for _, log_mels, labels in loader:
            log_mels = log_mels.to(DEVICE)
            logits = model(log_mels)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(12,12))
    disp.plot(xticks_rotation='vertical', cmap='Blues', ax=ax)
    plt.show()