"""
Script d'entraînement du modèle Vision Transformer (ViT)
pour la prédiction de configurations d'antennes circulaires
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from PIL import Image
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights

# ------------------------- PATH FIX -------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

# ------------------------- PROJECT PATHS -------------------------
DATA_DIR = os.path.join(script_dir, 'data')
MODELS_DIR = os.path.join(script_dir, 'models')
RESULTS_DIR = os.path.join(script_dir, 'results')
IMAGE_SIZE = 256

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ------------------------- MODEL -------------------------
class AntennaViT(nn.Module):
    def __init__(self, num_rings=5, pretrained=True, dropout=0.1):
        super(AntennaViT, self).__init__()
        self.num_rings = num_rings
        if pretrained:
            self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            self.vit = vit_b_16(weights=None)
        in_features = self.vit.heads.head.in_features
        self.vit.heads = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_rings),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.vit(x)

    def freeze_encoder(self):
        for param in self.vit.conv_proj.parameters():
            param.requires_grad = False
        for param in self.vit.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        for param in self.parameters():
            param.requires_grad = True

# ------------------------- DATASET CLASSES -------------------------
class AntennaSpecsImageDataset(Dataset):
    def __init__(self, image_dir, Moutput, transform=None, prefix='spec_image'):
        self.image_dir = image_dir
        self.Moutput = Moutput.T
        self.transform = transform
        self.prefix = prefix
        self.image_paths = [os.path.join(self.image_dir, f'{self.prefix}_{idx}.png')
                            for idx in range(len(self.Moutput))]
        for path in self.image_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Image introuvable: {path}")

    def __len__(self):
        return len(self.Moutput)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        config = torch.tensor(self.Moutput[idx], dtype=torch.float32)
        return image, config

class AntennaSpecsNumpyDataset(Dataset):
    def __init__(self, images_npy_path, Moutput, transform=None):
        self.images = np.load(images_npy_path)
        self.Moutput = Moutput.T
        self.transform = transform
        if len(self.images) != len(self.Moutput):
            raise ValueError(f"Nombre d'images ({len(self.images)}) != nombre de configs ({len(self.Moutput)})")

    def __len__(self):
        return len(self.Moutput)

    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx])
        if self.transform:
            image = self.transform(image)
        config = torch.tensor(self.Moutput[idx], dtype=torch.float32)
        return image, config

# ------------------------- TRANSFORMS -------------------------
def get_vit_transforms(training=True):
    if training:
        return transforms.Compose([
            transforms.Resize((224,224)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(10),
            transforms.ColorJitter(0.1,0.1,0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

# ------------------------- CREATE DATALOADERS -------------------------
def create_dataloaders(data_dir, batch_size=16, num_workers=0, use_npy=False):
    Moutput_training = np.load(os.path.join(data_dir, 'Moutput_training.npy'))
    Moutput_test = np.load(os.path.join(data_dir, 'Moutput_test.npy'))
    Moutput_training_norm = Moutput_training / 10.0
    Moutput_test_norm = Moutput_test / 10.0

    if use_npy:
        train_dataset = AntennaSpecsNumpyDataset(
            os.path.join(data_dir, 'training_images_matrix.npy'),
            Moutput_training_norm,
            transform=get_vit_transforms(True)
        )
        test_dataset = AntennaSpecsNumpyDataset(
            os.path.join(data_dir, 'test_images_matrix.npy'),
            Moutput_test_norm,
            transform=get_vit_transforms(False)
        )
    else:
        train_dataset = AntennaSpecsImageDataset(
            os.path.join(data_dir, 'training_images'),
            Moutput_training_norm,
            transform=get_vit_transforms(True)
        )
        test_dataset = AntennaSpecsImageDataset(
            os.path.join(data_dir, 'test_images'),
            Moutput_test_norm,
            transform=get_vit_transforms(False)
        )

    pin_memory = torch.cuda.is_available()
    persistent_workers = False
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory,
                              persistent_workers=persistent_workers if num_workers>0 else False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory,
                             persistent_workers=persistent_workers if num_workers>0 else False)

    return train_loader, test_loader

# ------------------------- TRAIN / VALIDATE -------------------------
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, accumulation_steps=4):
    model.train()
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
    optimizer.zero_grad()
    for batch_idx, (images, targets) in enumerate(pbar):
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets) / accumulation_steps
        loss.backward()
        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
            optimizer.step()
            optimizer.zero_grad()
        running_loss += loss.item() * accumulation_steps
        pbar.set_postfix({'loss': f'{loss.item() * accumulation_steps:.4f}'})
    return running_loss / len(train_loader)

def validate(model, test_loader, criterion, device):
    model.eval()
    running_loss, running_mae = 0.0, 0.0
    with torch.no_grad():
        for images, targets in test_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            outputs_denorm = outputs * 10.0
            targets_denorm = targets * 10.0
            mae = torch.mean(torch.abs(outputs_denorm - targets_denorm))
            running_loss += loss.item()
            running_mae += mae.item()
    return running_loss / len(test_loader), running_mae / len(test_loader)

# ------------------------- PLOT / CHECKPOINT -------------------------
def plot_training_history(history, save_path):
    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(15,5))
    ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
    ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss'); ax1.set_title('Training and Validation Loss')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(history['val_mae'], label='Val MAE', linewidth=2, color='orange')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('MAE (nombre d\'antennes)'); ax2.set_title('Validation MAE')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Graphique sauvegardé: {save_path}")

def save_checkpoint(model, optimizer, epoch, history, filepath):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history
    }
    torch.save(checkpoint, filepath)

# ------------------------- MAIN -------------------------
def main():
    print("\n"+"="*80+"\n"+" "*25+"ViT TRAINING - ANTENNES"+"\n"+"="*80+"\n")
    config = {
        'batch_size': 8,
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'dropout': 0.1,
        'num_rings': 5,
        'pretrained': True,
        'freeze_encoder': False,
        'num_workers': 0,
        'resume_from_epoch': None
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    use_npy = os.path.exists(os.path.join(DATA_DIR, 'training_images_matrix.npy')) and \
              os.path.exists(os.path.join(DATA_DIR, 'test_images_matrix.npy'))
    train_loader, test_loader = create_dataloaders(DATA_DIR, config['batch_size'], config['num_workers'], use_npy)
    model = AntennaViT(num_rings=config['num_rings'], pretrained=config['pretrained'], dropout=config['dropout'])
    if config['freeze_encoder']:
        model.freeze_encoder()
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    start_epoch, history = 1, {'train_loss':[], 'val_loss':[], 'val_mae':[]}
    best_val_loss, best_epoch = float('inf'), 0

    if config.get('resume_from_epoch'):
        checkpoint_path = os.path.join(MODELS_DIR, f'checkpoint_epoch_{config["resume_from_epoch"]}.pth')
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            history = checkpoint['history']
            start_epoch = config['resume_from_epoch']+1
            if history['val_loss']:
                best_val_loss = min(history['val_loss'])
                best_epoch = history['val_loss'].index(best_val_loss)+1

    for epoch in range(start_epoch, config['num_epochs']+1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_mae = validate(model, test_loader, criterion, device)
        scheduler.step()
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_mae)
        print(f"Epoch {epoch}/{config['num_epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'best_vit_antenna_model.pth'))

        if epoch%10==0:
            save_checkpoint(model, optimizer, epoch, history, os.path.join(MODELS_DIR, f'checkpoint_epoch_{epoch}.pth'))

    torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'final_vit_antenna_model.pth'))
    with open(os.path.join(RESULTS_DIR, 'training_history.json'), 'w') as f:
        json.dump(history,f,indent=2)
    plot_training_history(history, os.path.join(RESULTS_DIR,'training_history.png'))
    print(f"\n✅ Entraînement terminé! Meilleur epoch: {best_epoch}, Val Loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()