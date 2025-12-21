"""
Test manuel du modèle ViT sur des images générées par circular antenna array.py
Génère une image de comparaison entre l'architecture initiale et la prédiction
"""

import torch
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from PIL import Image
import io
from scipy.signal import find_peaks

# Ajouter le dossier src au path
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from vit_model import AntennaViT
from image_generator import calculate_antenna_pattern, create_polar_image


def clear_console():
    """Affiche l'en-tête du programme"""
    print("\n" + "="*80)
    print(" "*30 + "NOUVELLE EXÉCUTION")
    print("="*80 + "\n")


def load_model(model_path, device='cpu'):
    """
    Charge le modèle ViT entraîné
    
    Args:
        model_path: Chemin vers le fichier .pth du modèle
        device: 'cuda' ou 'cpu'
    
    Returns:
        model: Modèle chargé et prêt pour l'inférence
    """
    print(f"📦 Chargement du modèle depuis {model_path}...")
    
    # Créer le modèle
    model = AntennaViT(num_rings=5, pretrained=False)
    
    # Charger les poids
    checkpoint = torch.load(model_path, map_location=device)
    
    # Gérer différents formats de sauvegarde
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    print(f"✅ Modèle chargé avec succès!")
    return model


def image_to_tensor(image_path_or_array, image_size=224):
    """
    Convertit une image en tensor pour le modèle ViT
    
    Args:
        image_path_or_array: Chemin vers l'image ou array numpy
        image_size: Taille de l'image (224x224 pour ViT-B/16)
    
    Returns:
        tensor: Tensor (1, 3, 224, 224) normalisé pour ImageNet
    """
    # Charger l'image
    if isinstance(image_path_or_array, str):
        image = Image.open(image_path_or_array).convert('RGB')
    elif isinstance(image_path_or_array, np.ndarray):
        image = Image.fromarray(image_path_or_array).convert('RGB')
    else:
        image = image_path_or_array
    
    # Redimensionner à 224x224
    image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    
    # Convertir en array numpy (H, W, C)
    image_array = np.array(image, dtype=np.float32) / 255.0
    
    # Normalisation ImageNet (utilisée pendant l'entraînement)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_array = (image_array - mean) / std
    
    # Convertir en tensor (C, H, W)
    tensor = torch.from_numpy(image_array.transpose(2, 0, 1)).float()
    
    # Ajouter la dimension batch (1, C, H, W)
    tensor = tensor.unsqueeze(0)
    
    return tensor


def calcul_AF_performance_metrics(elements_per_ring, theta0_deg, carrierFreq=2.45e9):
    """
    Calcule le diagramme de rayonnement et les métriques de performance
    (Similaire à test_model_FFNN.py)
    
    Args:
        elements_per_ring: Liste de 5 entiers [ring1, ring2, ring3, ring4, ring5]
        theta0_deg: Angle de pointage en degrés
        carrierFreq: Fréquence porteuse (Hz)
    
    Returns:
        AF_dB_az: Diagramme en dB
        HPBW: Half-Power Beamwidth (degrés)
        gain_main: Gain du lobe principal non normalisé (dB)
        true_SSL_gain: Gain du vrai lobe secondaire (dB)
    """
    # Constantes
    c = 3e8
    lambda_ = c / carrierFreq
    k = 2 * np.pi / lambda_
    
    # Configuration des anneaux
    max_rings = 5
    r0 = 0.2 * lambda_
    delta_r = 0.5 * lambda_
    radii = r0 + delta_r * np.arange(max_rings)
    
    # Angles
    theta0 = np.deg2rad(theta0_deg)
    phi0 = 0
    phi = 0
    theta = np.linspace(0, 2 * np.pi, 1000)
    theta_deg = np.rad2deg(theta)
    
    # Calcul du facteur de réseau
    rings = len(elements_per_ring)
    AF_az = np.zeros_like(theta, dtype=complex)
    
    for ring in range(rings):
        a = radii[ring]
        N = elements_per_ring[ring]
        if N == 0:
            continue
        phi_n = 2 * np.pi * np.arange(N) / N
        for n in range(N):
            phase = k * a * (np.sin(theta) * np.cos(phi - phi_n[n]) -
                           np.sin(theta0) * np.cos(phi0 - phi_n[n]))
            AF_az += np.exp(1j * phase)
    
    # Normalisation
    AF_norm_az = np.abs(AF_az) / (np.max(np.abs(AF_az)) + np.finfo(float).eps)
    AF_dB_az = 20 * np.log10(AF_norm_az + np.finfo(float).eps)
    AF_dB_az[AF_dB_az < -40] = -40
    
    # Calcul du gain max non normalisé du lobe principal
    AF_abs_az = np.abs(AF_az)
    maxVal = np.max(AF_abs_az)
    maxVal_non_norm = 20 * np.log10(maxVal + np.finfo(float).eps)
    
    # --- HPBW ---
    maxVal_dB = np.max(AF_dB_az)
    maxIdx = np.argmax(AF_dB_az)
    halfPower = maxVal_dB - 3
    AF_dB_ext = np.concatenate((AF_dB_az, AF_dB_az, AF_dB_az))
    theta_deg_ext = np.concatenate((theta_deg - 360, theta_deg, theta_deg + 360))
    maxIdx_ext = maxIdx + len(theta_deg)
    
    leftIdx_ext = np.where(AF_dB_ext[:maxIdx_ext] <= halfPower)[0][-1] if np.any(
        AF_dB_ext[:maxIdx_ext] <= halfPower) else None
    
    rightIdx_ext = np.where(AF_dB_ext[maxIdx_ext:] <= halfPower)[0]
    rightIdx_ext = rightIdx_ext[0] + maxIdx_ext if len(rightIdx_ext) > 0 else None
    
    if leftIdx_ext is None or rightIdx_ext is None:
        HPBW = 180
    else:
        HPBW = theta_deg_ext[rightIdx_ext] - theta_deg_ext[leftIdx_ext]
    
    # --- Gain lobe principal & SSL ---
    responseLin = AF_norm_az
    peaks, _ = find_peaks(responseLin, distance=5)
    
    pk = responseLin[peaks]
    if len(pk) == 0:
        main_lobe_gain = maxVal_non_norm
        true_SSL_gain = 0
    else:
        sorted_idx = np.argsort(pk)[::-1]
        sorted_pk = pk[sorted_idx]
        sorted_angles = theta_deg[peaks][sorted_idx]
        
        threshold_dB = 1
        main_lobes_idx = np.where(
            20 * np.log10(sorted_pk + np.finfo(float).eps) >=
            20 * np.log10(sorted_pk[0] + np.finfo(float).eps) - threshold_dB)[0]
        side_lobe_idx = np.setdiff1d(np.arange(len(sorted_pk)), main_lobes_idx)
        
        main_lobe_gain = maxVal_non_norm
        
        true_SSL_gain = 20 * np.log10(sorted_pk[side_lobe_idx[0]] + np.finfo(float).eps) if len(
            side_lobe_idx) > 0 else 0
    
    return AF_dB_az, HPBW, main_lobe_gain, true_SSL_gain


def generate_image_from_pattern(elements_per_ring, theta0_deg=45, image_size=224):
    """
    Génère une image polaire à partir d'une configuration d'antennes
    Utilise le même algorithme que circular antenna array.py
    
    Args:
        elements_per_ring: Liste de 5 entiers [ring1, ring2, ring3, ring4, ring5]
        theta0_deg: Angle de pointage en degrés
        image_size: Taille de l'image de sortie
    
    Returns:
        image_pil: Image PIL
        theta: Angles en radians
        AF_dB_az: Gain en dB
    """
    # Calculer le diagramme de rayonnement
    theta, AF_dB_az = calculate_antenna_pattern(elements_per_ring, theta0_deg)
    
    # Créer l'image polaire
    dpi = 100
    fig_size = image_size / dpi
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi, facecolor='white')
    ax = plt.subplot(111, polar=True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Tracer le diagramme
    ax.plot(theta, AF_dB_az, color='black', linewidth=2)
    ax.set_rlim([-40, 0])
    
    # Supprimer tous les éléments visuels
    ax.set_rticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines['polar'].set_visible(False)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    
    # Enlever les marges
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Sauvegarder dans un buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    plt.close(fig)
    
    # Charger et redimensionner
    image_pil = Image.open(buf).convert('RGB')
    image_pil = image_pil.resize((image_size, image_size), Image.Resampling.LANCZOS)
    
    return image_pil, theta, AF_dB_az


def predict_from_elements_per_ring(model, elements_per_ring, theta0_deg=45, device='cpu'):
    """
    Prédit la configuration d'antennes à partir d'une configuration initiale
    
    Args:
        model: Modèle ViT chargé
        elements_per_ring: Liste de 5 entiers [ring1, ring2, ring3, ring4, ring5]
        theta0_deg: Angle de pointage en degrés
        device: 'cuda' ou 'cpu'
    
    Returns:
        prediction: Array numpy (5,) avec les valeurs prédites
        input_tensor: Tensor d'entrée utilisé
        input_image: Image PIL d'entrée
    """
    # Générer l'image à partir de la configuration
    input_image, _, _ = generate_image_from_pattern(elements_per_ring, theta0_deg)
    
    # Convertir en tensor
    input_tensor = image_to_tensor(input_image).to(device)
    
    # Prédiction
    with torch.no_grad():
        output = model(input_tensor)
        
        # Dénormaliser (0-1 → 0-10)
        prediction = output.cpu().numpy()[0] * 10.0
        
        # Arrondir à l'entier le plus proche
        prediction = np.round(prediction).astype(int)
    
    return prediction, input_tensor, input_image


def predict_from_image(model, image_path, device='cpu'):
    """
    Prédit la configuration d'antennes à partir d'une image
    
    Args:
        model: Modèle ViT chargé
        image_path: Chemin vers l'image ou objet Image PIL
        device: 'cuda' ou 'cpu'
    
    Returns:
        prediction: Array numpy (5,) avec les valeurs prédites
        input_tensor: Tensor d'entrée utilisé
    """
    # Convertir l'image en tensor
    input_tensor = image_to_tensor(image_path).to(device)
    
    # Prédiction
    with torch.no_grad():
        output = model(input_tensor)
        
        # Dénormaliser (0-1 → 0-10)
        prediction = output.cpu().numpy()[0] * 10.0
        
        # Arrondir à l'entier le plus proche
        prediction = np.round(prediction).astype(int)
    
    return prediction, input_tensor


def generate_comparison_image(input_elements_per_ring, predicted_elements_per_ring, 
                              theta0_deg=45, save_path=None):
    """
    Génère une image de comparaison côte à côte entre l'architecture initiale et la prédiction
    
    Args:
        input_elements_per_ring: Liste de 5 entiers [ring1, ring2, ring3, ring4, ring5] (entrée)
        predicted_elements_per_ring: Liste de 5 entiers [ring1, ring2, ring3, ring4, ring5] (prédiction)
        theta0_deg: Angle de pointage en degrés
        save_path: Chemin de sauvegarde (optionnel)
    
    Returns:
        fig: Figure matplotlib
    """
    # Calculer les diagrammes
    theta_input, AF_dB_input = calculate_antenna_pattern(input_elements_per_ring, theta0_deg)
    theta_pred, AF_dB_pred = calculate_antenna_pattern(predicted_elements_per_ring, theta0_deg)
    
    # Créer la figure de comparaison
    fig = plt.figure(figsize=(16, 6))
    
    # === Diagramme d'entrée (polaire) ===
    ax1 = plt.subplot(1, 3, 1, polar=True)
    ax1.plot(theta_input, AF_dB_input, color='blue', linewidth=2)
    ax1.set_rlim([-40, 0])
    ax1.set_title(f'Input Pattern\n{input_elements_per_ring}', fontsize=12, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3)
    
    # === Diagramme de prédiction (polaire) ===
    ax2 = plt.subplot(1, 3, 2, polar=True)
    ax2.plot(theta_pred, AF_dB_pred, color='red', linewidth=2)
    ax2.set_rlim([-40, 0])
    ax2.set_title(f'Predicted Pattern\n{predicted_elements_per_ring}', fontsize=12, fontweight='bold', pad=20)
    ax2.grid(True, alpha=0.3)
    
    # === Comparaison des vecteurs ===
    ax3 = plt.subplot(1, 3, 3)
    rings = np.arange(1, 6)
    width = 0.35
    
    ax3.bar(rings - width/2, input_elements_per_ring, width, 
            label='Input', color='blue', alpha=0.7)
    ax3.bar(rings + width/2, predicted_elements_per_ring, width, 
            label='Predicted', color='red', alpha=0.7)
    
    ax3.set_xlabel('Ring Number', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Number of Elements', fontsize=11, fontweight='bold')
    ax3.set_title('Configuration Comparison', fontsize=12, fontweight='bold')
    ax3.set_xticks(rings)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Calculer l'erreur
    error = np.abs(np.array(predicted_elements_per_ring) - np.array(input_elements_per_ring))
    mae = np.mean(error)
    
    # Ajouter les statistiques
    stats_text = f'MAE: {mae:.2f} | Errors: {error.tolist()}'
    plt.figtext(0.5, 0.02, stats_text, ha='center', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    
    # Sauvegarder si demandé
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"💾 Image de comparaison sauvegardée: {save_path}")
    
    return fig


def main():
    """
    Fonction principale pour tester le modèle manuellement
    """
    clear_console()
    
    # Configuration
    project_dir = os.path.dirname(script_dir)
    models_dir = os.path.join(project_dir, 'models')
    data_dir = os.path.join(project_dir, 'data')
    model_path = os.path.join(models_dir, 'best_vit_antenna_model.pth')
    
    # Vérifier si le modèle existe
    if not os.path.exists(model_path):
        print(f"❌ Modèle introuvable: {model_path}")
        print("   Veuillez d'abord entraîner le modèle avec vit_training.py")
        return
    
    # Détecter le device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")
    
    # Charger le modèle
    model = load_model(model_path, device)
    
    # === Charger Minput_complete pour calculer les valeurs max ===
    Minput_complete_path = os.path.join(os.path.dirname(os.path.dirname(script_dir)), 'Minput.npy')
    if os.path.exists(Minput_complete_path):
        Minput_complete = np.load(Minput_complete_path)
        max_main_lobe_gain = np.max(Minput_complete[0, :])
        max_true_SSL_gain = np.max(np.abs(Minput_complete[1, :]))
        max_HPBW = np.max(Minput_complete[2, :])
    else:
        # Valeurs par défaut si Minput.npy n'existe pas
        max_main_lobe_gain = 30.0
        max_true_SSL_gain = 20.0
        max_HPBW = 180.0
    
    # === Configuration d'entrée ===
    # Configuration d'entrée (même que dans circular antenna array.py)
    architecture_reference = [2, 3, 3, 3, 3]
    theta0deg = 45
    
    print("Architecture référence  :", architecture_reference)
    
    # === Prédiction ===
    architecture_predicted, _, input_image = predict_from_elements_per_ring(
        model, architecture_reference, theta0deg, device
    )
    
    print("Architecture prédite    :", architecture_predicted.tolist())
    
    # === Calcul des performances ===
    print("\n🔄 Calcul des performances...")
    AF_ref_dB, HPBW_ref, gain_main_ref, SSL_ref = calcul_AF_performance_metrics(
        architecture_reference, theta0deg
    )
    AF_pred_dB, HPBW_pred, gain_main_pred, SSL_pred = calcul_AF_performance_metrics(
        architecture_predicted, theta0deg
    )
    
    # === Tracé polaire ===
    plt.figure(figsize=(8, 6))
    ax = plt.subplot(111, polar=True)
    theta = np.linspace(0, 2 * np.pi, len(AF_ref_dB))
    ax.plot(theta, AF_ref_dB, label='Référence', linewidth=2)
    ax.plot(theta, AF_pred_dB, label='Prédiction', linewidth=2, linestyle='--')
    ax.set_title("Diagramme de rayonnement (polaire)", fontsize=13)
    ax.set_rlim([-40, 0])
    ax.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
    
    # === Tracé cartésien ===
    theta_deg = np.rad2deg(theta)
    plt.figure(figsize=(10, 5))
    plt.plot(theta_deg, AF_ref_dB, label='Référence', linewidth=2)
    plt.plot(theta_deg, AF_pred_dB, label='Prédiction', linewidth=2, linestyle='--')
    plt.xlabel("Azimut (°)")
    plt.ylabel("Gain (dB)")
    plt.title("Diagramme de rayonnement - Azimut")
    plt.xlim([0, 360])
    plt.ylim([-40, 0])
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    
    # === Affichage de theta0deg ===
    print(f"\ntheta0deg                 : {theta0deg:.2f}°")
    
    # === Affichage des performances ===
    print(f"\n--- Performances Référence ---")
    print(f"Gain du lobe principal : {gain_main_ref:.2f} dB")
    print(f"True Side Lobe Gain   : {SSL_ref:.2f} dB")
    print(f"HPBW                  : {HPBW_ref:.2f}°")
    
    print(f"\n--- Performances Prédiction ---")
    print(f"Gain du lobe principal : {gain_main_pred:.2f} dB")
    print(f"True Side Lobe Gain   : {SSL_pred:.2f} dB")
    print(f"HPBW                  : {HPBW_pred:.2f}°")
    
    # === Calcul de l'erreur MAE ===
    mae_HPBW = abs(HPBW_pred - HPBW_ref)
    mae_main_lobe_gain = abs(gain_main_pred - gain_main_ref)
    mae_true_SSL_gain = abs(SSL_pred - SSL_ref)
    
    print("\n=== Erreurs absolues (MAE) entre prédiction et référence ===")
    print(f"Erreur Gain Lobe Principal : {mae_main_lobe_gain:.2f} dB")
    print(f"Erreur True SSL Gain      : {mae_true_SSL_gain:.2f} dB")
    print(f"Erreur HPBW               : {mae_HPBW:.2f} degrés")
    
    # === Coefficients de pondération ===
    w1 = 0.33
    w2 = 0.33
    w3 = 0.34
    
    # === Calcul des erreurs relatives (en %) ===
    err_rel_main_lobe_gain = 100 * (abs(gain_main_pred - gain_main_ref) / (abs(max_main_lobe_gain) + 1e-8))
    err_rel_true_SSL_gain = 100 * (abs(SSL_pred - SSL_ref) / (abs(max_true_SSL_gain) + 1e-8))
    err_rel_HPBW = 100 * (abs(HPBW_pred - HPBW_ref) / (180 + 1e-8))
    
    # === Calcul de l'erreur de prédiction globale pondérée ===
    error_pred_global = (
        w1 * err_rel_main_lobe_gain +
        w2 * err_rel_true_SSL_gain +
        w3 * err_rel_HPBW
    )
    
    print("\n=== Erreurs relatives de prédiction (%) ===")
    print(f"Erreur relative de prédiction Gain Lobe Principal : {err_rel_main_lobe_gain:.2f} %")
    print(f"Erreur relative de prédiction True SSL Gain      : {err_rel_true_SSL_gain:.2f} %")
    print(f"Erreur relative de prédiction HPBW               : {err_rel_HPBW:.2f} %")
    
    print(f"\nErreur globale de prédiction pondérée : {error_pred_global:.2f} %")
    
    # Afficher les graphiques
    plt.show()
    
    return {
        'architecture_reference': architecture_reference,
        'architecture_predicted': architecture_predicted.tolist(),
        'gain_main_ref': gain_main_ref,
        'gain_main_pred': gain_main_pred,
        'SSL_ref': SSL_ref,
        'SSL_pred': SSL_pred,
        'HPBW_ref': HPBW_ref,
        'HPBW_pred': HPBW_pred,
        'error_pred_global': error_pred_global
    }


if __name__ == "__main__":
    results = main()
