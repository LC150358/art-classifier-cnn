import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import time

# ============================================================
# CONFIGURAZIONE
# ============================================================

CONFIG = {
    'data_dir': 'art_dataset_cleaned_augmented',
    'output_model': 'best_model_cleaned.pth',
    'batch_size': 32,
    'num_epochs': 30,  # Ridotto da 50 a 30
    'learning_rate': 0.001,
    'image_size': 224,
    'validation_split': 0.2,
    'early_stopping_patience': 7,  # Stop se no miglioramento per 7 epoche
    'device': 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
}

print(f"\n{'='*60}")
print("TRAINING CONFIGURATION")
print(f"{'='*60}")
for key, value in CONFIG.items():
    print(f"{key:25s}: {value}")
print(f"{'='*60}\n")

# ============================================================
# DATA PREPARATION
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((CONFIG['image_size'], CONFIG['image_size'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

full_dataset = datasets.ImageFolder(CONFIG['data_dir'], transform=train_transform)

val_size = int(CONFIG['validation_split'] * len(full_dataset))
train_size = len(full_dataset) - val_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

val_dataset.dataset.transform = val_transform

# FIX: num_workers=0 per evitare errori multiprocessing su Mac
train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], 
                         shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], 
                       shuffle=False, num_workers=0)

class_names = full_dataset.classes
num_classes = len(class_names)

print(f"Dataset loaded:")
print(f"  Classes: {class_names}")
print(f"  Total images: {len(full_dataset)}")
print(f"  Training: {train_size}")
print(f"  Validation: {val_size}")
print(f"  Images per class: ~{len(full_dataset) // num_classes}\n")

# ============================================================
# MODEL
# ============================================================

model = models.resnet50(pretrained=True)

for param in list(model.parameters())[:-20]:
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, num_classes)
)

model = model.to(CONFIG['device'])

print(f"Model: ResNet50")
print(f"Device: {CONFIG['device']}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

# ============================================================
# TRAINING SETUP
# ============================================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                       lr=CONFIG['learning_rate'])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                  factor=0.5, patience=5)

# ============================================================
# TRAINING LOOP
# ============================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                         'acc': f'{100*correct/total:.2f}%'})
    
    return running_loss / len(loader), 100 * correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Validation'):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return running_loss / len(loader), 100 * correct / total

history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

best_val_acc = 0.0
patience_counter = 0

print(f"\n{'='*60}")
print("STARTING TRAINING")
print(f"{'='*60}\n")

start_time = time.time()

for epoch in range(CONFIG['num_epochs']):
    print(f"\nEpoch {epoch+1}/{CONFIG['num_epochs']}")
    print('-' * 60)
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                       optimizer, CONFIG['device'])
    
    val_loss, val_acc = validate(model, val_loader, criterion, CONFIG['device'])
    
    scheduler.step(val_loss)
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"\nResults:")
    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'class_names': class_names
        }, CONFIG['output_model'])
        print(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")
        patience_counter = 0
    else:
        patience_counter += 1
        print(f"  No improvement ({patience_counter}/{CONFIG['early_stopping_patience']})")
    
    if patience_counter >= CONFIG['early_stopping_patience']:
        print(f"\nEarly stopping triggered after {epoch+1} epochs")
        break

training_time = time.time() - start_time

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}")
print(f"Total time: {training_time/60:.2f} minutes")
print(f"Best validation accuracy: {best_val_acc:.2f}%")
print(f"Model saved: {CONFIG['output_model']}")
print(f"{'='*60}\n")

# ============================================================
# PLOT TRAINING HISTORY
# ============================================================

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train Acc')
plt.plot(history['val_acc'], label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history_cleaned.png', dpi=150)
print(f"Training plot saved: training_history_cleaned.png\n")
