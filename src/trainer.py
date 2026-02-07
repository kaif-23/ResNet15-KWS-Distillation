import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from .config import DEVICE

def accuracy_from_logits(logits, labels):
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()

def train_teacher(teacher_model, train_loader, val_loader, epochs, lr):
    print(f"--- Training Teacher for {epochs} epochs ---")
    teacher_model.to(DEVICE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, teacher_model.parameters()), lr=lr)
    ce = nn.CrossEntropyLoss()
    
    for ep in range(epochs):
        teacher_model.train()
        running_loss = 0.0
        running_acc = 0.0
        steps = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {ep+1}/{epochs}")
        for waveforms, _, labels in loop:
            waveforms, labels = waveforms.to(DEVICE), labels.to(DEVICE)
            
            logits = teacher_model(waveforms)
            loss = ce(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            running_acc += accuracy_from_logits(logits, labels)
            steps += 1
            loop.set_postfix(loss=running_loss/steps, acc=100*running_acc/steps)
            
    return teacher_model

def train_student_kd(student_model, teacher_model, train_loader, val_loader, epochs, lr, temp, alpha):
    print(f"--- Distilling Student for {epochs} epochs ---")
    student_model.to(DEVICE)
    teacher_model.to(DEVICE)
    teacher_model.eval()
    
    optimizer = torch.optim.Adam(student_model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    kld = nn.KLDivLoss(reduction="batchmean")
    
    history = {"train_acc": [], "val_acc": []}
    
    for ep in range(epochs):
        student_model.train()
        running_loss = 0.0
        running_acc = 0.0
        steps = 0
        
        loop = tqdm(train_loader, desc=f"KD Epoch {ep+1}/{epochs}")
        for waveforms, log_mels, labels in loop:
            waveforms = waveforms.to(DEVICE)
            log_mels = log_mels.to(DEVICE)
            labels = labels.to(DEVICE)
            
            with torch.no_grad():
                teacher_logits = teacher_model(waveforms)
            
            student_logits = student_model(log_mels)
            
            # KD Loss Logic
            log_p_student = F.log_softmax(student_logits / temp, dim=1)
            p_teacher = F.softmax(teacher_logits / temp, dim=1)
            loss_kd = kld(log_p_student, p_teacher) * (temp ** 2)
            loss_ce = ce(student_logits, labels)
            loss = loss_kd + alpha * loss_ce
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            running_acc += accuracy_from_logits(student_logits, labels)
            steps += 1
            loop.set_postfix(loss=running_loss/steps, acc=100*running_acc/steps)
            
        history["train_acc"].append(100*running_acc/steps)
        
        # Validation
        val_acc = evaluate_model(student_model, val_loader)
        history["val_acc"].append(val_acc)
        print(f"Val Acc: {val_acc:.2f}%")
        
    return student_model, history

def evaluate_model(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for waveforms, log_mels, labels in loader:
            log_mels = log_mels.to(DEVICE)
            labels = labels.to(DEVICE)
            logits = model(log_mels)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total