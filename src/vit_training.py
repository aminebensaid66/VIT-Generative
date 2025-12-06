"""
Script d'entraînement du modèle Vision Transformer (ViT)
pour la prédiction de configurations d'antennes circulaires
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime

# Ajouter le dossier src au path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from vit_model import AntennaViT
from vit_dataset import create_dataloaders


def clear_console():
    """Affiche l'en-tête du programme"""
    print("\n" + "="*80)
    print(" "*25 + "ViT TRAINING - ANTENNES")
    print("="*80 + "\n")


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Entraîne le modèle pour une époque
    
    Returns:
        avg_loss: Perte moyenne sur l'époque
    """
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
    
    for images, targets in pbar:
        images = images.to(device)
        targets = targets.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = running_loss / len(train_loader)
    return avg_loss


def validate(model, test_loader, criterion, device):
    """
    Valide le modèle sur l'ensemble de test
    
    Returns:
        avg_loss: Perte moyenne
        avg_mae: Erreur absolue moyenne (nombre d'antennes)
    """
    model.eval()
    running_loss = 0.0
    running_mae = 0.0
    
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            targets = targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            # Calculer MAE sur les valeurs dénormalisées
            outputs_denorm = outputs * 10.0
            targets_denorm = targets * 10.0
            mae = torch.mean(torch.abs(outputs_denorm - targets_denorm))
            
            running_loss += loss.item()
            running_mae += mae.item()
    
    avg_loss = running_loss / len(test_loader)
    avg_mae = running_mae / len(test_loader)
    
    return avg_loss, avg_mae


def plot_training_history(history, save_path):
    """
    Visualise l'historique d'entraînement
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Perte
    ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
    ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # MAE
    ax2.plot(history['val_mae'], label='Val MAE', linewidth=2, color='orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE (nombre d\'antennes)')
    ax2.set_title('Validation Mean Absolute Error')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Graphique sauvegardé: {save_path}")


def save_checkpoint(model, optimizer, epoch, history, filepath):
    """
    Sauvegarde un checkpoint du modèle
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history
    }
    torch.save(checkpoint, filepath)


def main():
    """
    Fonction principale d'entraînement
    """
    clear_console()
    
    # ========== CONFIGURATION ==========
    
    # Chemins
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, 'data')
    models_dir = os.path.join(project_dir, 'models')
    results_dir = os.path.join(project_dir, 'results')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # Hyperparamètres
    config = {
        'batch_size': 16,
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'dropout': 0.1,
        'num_rings': 5,
        'pretrained': True,
        'freeze_encoder': False,  # True pour entraîner seulement la tête
        'num_workers': 2
    }
    
    print("📋 Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    print()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # ========== DONNÉES ==========
    
    print("📂 Chargement des données...")
    try:
        train_loader, test_loader = create_dataloaders(
            data_dir=data_dir,
            batch_size=config['batch_size'],
            num_workers=config['num_workers']
        )
        print(f"   ✅ Training batches: {len(train_loader)}")
        print(f"   ✅ Test batches: {len(test_loader)}")
    except Exception as e:
        print(f"   ❌ Erreur: {e}")
        print("   Assurez-vous d'avoir exécuté image_generator.py d'abord!")
        return
    print()
    
    # ========== MODÈLE ==========
    
    print("🤖 Création du modèle...")
    model = AntennaViT(
        num_rings=config['num_rings'],
        pretrained=config['pretrained'],
        dropout=config['dropout']
    )
    
    if config['freeze_encoder']:
        model.freeze_encoder()
    
    model = model.to(device)
    
    trainable, total = model.count_parameters()
    print(f"   Paramètres: {trainable:,} / {total:,} entraînables")
    print()
    
    # ========== OPTIMISATION ==========
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Scheduler avec warm restart
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=10,  # Redémarrage tous les 10 epochs
        T_mult=2
    )
    
    # ========== ENTRAÎNEMENT ==========
    
    print("🚀 Début de l'entraînement...\n")
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_mae': []
    }
    
    best_val_loss = float('inf')
    best_epoch = 0
    
    for epoch in range(1, config['num_epochs'] + 1):
        # Entraînement
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validation
        val_loss, val_mae = validate(model, test_loader, criterion, device)
        
        # Scheduler
        scheduler.step()
        
        # Sauvegarder l'historique
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_mae)
        
        # Affichage
        print(f"Epoch {epoch:3d}/{config['num_epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val MAE: {val_mae:.2f} antennes | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Sauvegarder le meilleur modèle
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_model_path = os.path.join(models_dir, 'best_vit_antenna_model.pth')
            torch.save(model.state_dict(), best_model_path)
            print(f"   ⭐ Nouveau meilleur modèle sauvegardé (Val Loss: {val_loss:.4f})")
        
        # Sauvegarder un checkpoint tous les 10 epochs
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(models_dir, f'checkpoint_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, history, checkpoint_path)
    
    # ========== SAUVEGARDE FINALE ==========
    
    print("\n" + "="*80)
    print("✅ Entraînement terminé!")
    print("="*80 + "\n")
    
    # Sauvegarder le modèle final
    final_model_path = os.path.join(models_dir, 'final_vit_antenna_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"💾 Modèle final sauvegardé: {final_model_path}")
    
    # Sauvegarder l'historique
    history_path = os.path.join(results_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"📊 Historique sauvegardé: {history_path}")
    
    # Visualiser l'historique
    plot_path = os.path.join(results_dir, 'training_history.png')
    plot_training_history(history, plot_path)
    
    # Résumé
    print(f"\n📈 Résumé:")
    print(f"   Meilleur epoch: {best_epoch}")
    print(f"   Meilleure Val Loss: {best_val_loss:.4f}")
    print(f"   Meilleure Val MAE: {min(history['val_mae']):.2f} antennes")
    print(f"   Val Loss finale: {history['val_loss'][-1]:.4f}")
    print(f"   Val MAE finale: {history['val_mae'][-1]:.2f} antennes")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
