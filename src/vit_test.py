"""
Script de test et évaluation du modèle Vision Transformer (ViT)
pour la prédiction de configurations d'antennes circulaires
"""

import torch
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm

# Ajouter le dossier src au path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from vit_model import AntennaViT
from vit_dataset import create_dataloaders


def clear_console():
    """Affiche l'en-tête du programme"""
    print("\n" + "="*80)
    print(" "*25 + "ViT TEST - ANTENNES")
    print("="*80 + "\n")


def evaluate_model(model, test_loader, device):
    """
    Évalue le modèle sur l'ensemble de test
    
    Returns:
        predictions: Array numpy (nb_samples, 5)
        targets: Array numpy (nb_samples, 5)
        errors: Array numpy (nb_samples, 5)
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    print("🧪 Évaluation sur l'ensemble de test...")
    
    with torch.no_grad():
        for images, targets in tqdm(test_loader, desc="Test"):
            images = images.to(device)
            
            outputs = model(images)
            
            # Dénormaliser (0-1 → 0-10)
            outputs_denorm = outputs * 10.0
            targets_denorm = targets * 10.0
            
            all_predictions.append(outputs_denorm.cpu().numpy())
            all_targets.append(targets_denorm.cpu().numpy())
    
    predictions = np.vstack(all_predictions)
    targets = np.vstack(all_targets)
    errors = np.abs(predictions - targets)
    
    return predictions, targets, errors


def compute_metrics(predictions, targets, errors):
    """
    Calcule les métriques de performance
    """
    # Arrondir les prédictions à l'entier le plus proche
    predictions_rounded = np.round(predictions)
    
    # MAE (Mean Absolute Error)
    mae_per_ring = np.mean(errors, axis=0)
    mae_global = np.mean(errors)
    
    # MAE avec arrondi
    errors_rounded = np.abs(predictions_rounded - targets)
    mae_rounded_per_ring = np.mean(errors_rounded, axis=0)
    mae_rounded_global = np.mean(errors_rounded)
    
    # RMSE (Root Mean Squared Error)
    rmse_per_ring = np.sqrt(np.mean(errors**2, axis=0))
    rmse_global = np.sqrt(np.mean(errors**2))
    
    # Pourcentage d'erreur exacte (après arrondi)
    exact_match_per_ring = np.mean(errors_rounded == 0, axis=0) * 100
    exact_match_global = np.mean(np.all(errors_rounded == 0, axis=1)) * 100
    
    # Pourcentage d'erreur ≤ 1 antenne
    error_within_1_per_ring = np.mean(errors_rounded <= 1, axis=0) * 100
    error_within_1_global = np.mean(np.all(errors_rounded <= 1, axis=1)) * 100
    
    metrics = {
        'mae_per_ring': mae_per_ring,
        'mae_global': mae_global,
        'mae_rounded_per_ring': mae_rounded_per_ring,
        'mae_rounded_global': mae_rounded_global,
        'rmse_per_ring': rmse_per_ring,
        'rmse_global': rmse_global,
        'exact_match_per_ring': exact_match_per_ring,
        'exact_match_global': exact_match_global,
        'error_within_1_per_ring': error_within_1_per_ring,
        'error_within_1_global': error_within_1_global
    }
    
    return metrics


def print_metrics(metrics):
    """
    Affiche les métriques de manière formatée
    """
    print("\n📊 MÉTRIQUES DE PERFORMANCE\n")
    print("="*80)
    
    print("\n🎯 Erreur Absolue Moyenne (MAE):")
    print("-" * 50)
    for i, mae in enumerate(metrics['mae_per_ring']):
        print(f"   Anneau {i+1}: {mae:.2f} antennes")
    print(f"   Global:     {metrics['mae_global']:.2f} antennes")
    
    print("\n🎯 MAE avec Arrondi:")
    print("-" * 50)
    for i, mae in enumerate(metrics['mae_rounded_per_ring']):
        print(f"   Anneau {i+1}: {mae:.2f} antennes")
    print(f"   Global:     {metrics['mae_rounded_global']:.2f} antennes")
    
    print("\n📏 Root Mean Squared Error (RMSE):")
    print("-" * 50)
    for i, rmse in enumerate(metrics['rmse_per_ring']):
        print(f"   Anneau {i+1}: {rmse:.2f} antennes")
    print(f"   Global:     {metrics['rmse_global']:.2f} antennes")
    
    print("\n✅ Prédictions Exactes (après arrondi):")
    print("-" * 50)
    for i, exact in enumerate(metrics['exact_match_per_ring']):
        print(f"   Anneau {i+1}: {exact:.1f}%")
    print(f"   Global:     {metrics['exact_match_global']:.1f}% (toutes exactes)")
    
    print("\n✅ Erreur ≤ 1 antenne (après arrondi):")
    print("-" * 50)
    for i, within in enumerate(metrics['error_within_1_per_ring']):
        print(f"   Anneau {i+1}: {within:.1f}%")
    print(f"   Global:     {metrics['error_within_1_global']:.1f}% (toutes ≤ 1)")
    
    print("\n" + "="*80)


def plot_results(predictions, targets, errors, save_dir):
    """
    Visualise les résultats de test
    """
    predictions_rounded = np.round(predictions)
    
    # 1. Distribution des erreurs par anneau
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(5):
        ax = axes[i]
        errors_ring = errors[:, i]
        
        ax.hist(errors_ring, bins=20, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Erreur absolue (antennes)')
        ax.set_ylabel('Fréquence')
        ax.set_title(f'Anneau {i+1} - MAE: {np.mean(errors_ring):.2f}')
        ax.grid(True, alpha=0.3)
    
    # Supprimer le dernier subplot (vide)
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_distribution.png'), dpi=150)
    plt.close()
    
    # 2. Scatter plot: Prédictions vs Vraies valeurs (par anneau)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(5):
        ax = axes[i]
        
        ax.scatter(targets[:, i], predictions[:, i], alpha=0.5, s=10)
        ax.plot([0, 10], [0, 10], 'r--', linewidth=2, label='Parfait')
        ax.set_xlabel('Vraie valeur')
        ax.set_ylabel('Prédiction')
        ax.set_title(f'Anneau {i+1}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim([-0.5, 10.5])
        ax.set_ylim([-0.5, 10.5])
    
    fig.delaxes(axes[5])
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'predictions_vs_targets.png'), dpi=150)
    plt.close()
    
    # 3. Exemples de prédictions
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.flatten()
    
    # Sélectionner 9 exemples aléatoires
    indices = np.random.choice(len(predictions), size=9, replace=False)
    
    for idx, sample_idx in enumerate(indices):
        ax = axes[idx]
        
        x = np.arange(1, 6)
        width = 0.35
        
        ax.bar(x - width/2, targets[sample_idx], width, label='Vraie', alpha=0.8)
        ax.bar(x + width/2, predictions_rounded[sample_idx], width, 
               label='Prédiction', alpha=0.8)
        
        ax.set_xlabel('Anneau')
        ax.set_ylabel('Nombre d\'antennes')
        ax.set_title(f'Échantillon {sample_idx}')
        ax.set_xticks(x)
        ax.legend()
        ax.set_ylim([0, 10])
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'prediction_examples.png'), dpi=150)
    plt.close()
    
    print(f"\n📊 Graphiques sauvegardés dans {save_dir}")


def save_predictions(predictions, targets, errors, save_path):
    """
    Sauvegarde les prédictions dans un fichier
    """
    np.savez(
        save_path,
        predictions=predictions,
        targets=targets,
        errors=errors,
        predictions_rounded=np.round(predictions)
    )
    print(f"💾 Prédictions sauvegardées: {save_path}")


def main():
    """
    Fonction principale de test
    """
    clear_console()
    
    # Chemins
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, 'data')
    models_dir = os.path.join(project_dir, 'models')
    results_dir = os.path.join(project_dir, 'results')
    
    os.makedirs(results_dir, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}\n")
    
    # Charger le modèle
    print("📂 Chargement du modèle...")
    model_path = os.path.join(models_dir, 'best_vit_antenna_model.pth')
    
    if not os.path.exists(model_path):
        print(f"❌ Modèle introuvable: {model_path}")
        print("   Veuillez d'abord entraîner le modèle avec vit_training.py")
        return
    
    model = AntennaViT(num_rings=5, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    print(f"✅ Modèle chargé depuis {model_path}\n")
    
    # Charger les données de test
    print("📂 Chargement des données de test...")
    
    # Vérifier si les fichiers .npy existent
    use_npy = os.path.exists(os.path.join(data_dir, 'test_images_matrix.npy'))
    
    try:
        _, test_loader = create_dataloaders(
            data_dir=data_dir,
            batch_size=32,
            num_workers=2,
            use_npy=use_npy
        )
        print(f"✅ Test batches: {len(test_loader)}\n")
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return
    
    # Évaluation
    predictions, targets, errors = evaluate_model(model, test_loader, device)
    print(f"✅ Évaluation terminée: {len(predictions)} échantillons\n")
    
    # Calculer les métriques
    metrics = compute_metrics(predictions, targets, errors)
    print_metrics(metrics)
    
    # Visualisation
    print("\n📊 Génération des graphiques...")
    plot_results(predictions, targets, errors, results_dir)
    
    # Sauvegarder les prédictions
    predictions_path = os.path.join(results_dir, 'test_predictions.npz')
    save_predictions(predictions, targets, errors, predictions_path)
    
    print("\n" + "="*80)
    print("✅ Test terminé!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
