#!/usr/bin/env python3
"""
Test manuel du modèle ViT pour la prédiction de configurations d'antennes
VERSION AUTONOME — aucun vit_model.py requis

- Modèle AntennaViT intégré directement
- Compatible avec les poids .pth existants
- Inference + visualisation
"""

# ==========================
# Imports standards
# ==========================
import os
import sys
import io
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import find_peaks
from torchvision.models import vit_b_16, ViT_B_16_Weights

# ==========================
# Imports projet (nécessaires)
# ==========================
# Ces fonctions sont déjà utilisées dans ton pipeline existant
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from image_generator import calculate_antenna_pattern


# ==========================
# MODELE ViT — INTEGRE ICI
# ==========================
class AntennaViT(nn.Module):
    """
    Vision Transformer (ViT-B/16) pour prédire le nombre d'antennes par anneau

    Entrée : (B, 3, 224, 224)
    Sortie : (B, 5) normalisée dans [0,1]
    """
    def __init__(self, num_rings=5, pretrained=True, dropout=0.1):
        super().__init__()

        if pretrained:
            print("🔄 Chargement ViT-B/16 pré-entraîné ImageNet")
            self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            print("🔄 Initialisation ViT-B/16 sans pré-entraînement")
            self.vit = vit_b_16(weights=None)

        in_features = self.vit.heads.head.in_features  # 768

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

        print(f"✅ AntennaViT prêt : {in_features} → 256 → 128 → {num_rings}")

    def forward(self, x):
        return self.vit(x)


# ==========================
# OUTILS
# ==========================
def clear_console():
    print("\n" + "=" * 80)
    print(" " * 28 + "NOUVELLE EXÉCUTION")
    print("=" * 80 + "\n")


def load_model(model_path, device):
    print(f"📦 Chargement du modèle : {model_path}")
    model = AntennaViT(num_rings=5, pretrained=False)

    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    print("✅ Modèle chargé et prêt pour l'inférence")
    return model


def image_to_tensor(image, image_size=224):
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')

    image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    img = np.array(image, dtype=np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std

    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor


# ==========================
# METRIQUES ANTENNES
# ==========================
def calcul_AF_performance_metrics(elements_per_ring, theta0_deg, carrierFreq=2.45e9):
    c = 3e8
    lambda_ = c / carrierFreq
    k = 2 * np.pi / lambda_

    max_rings = 5
    r0 = 0.2 * lambda_
    delta_r = 0.5 * lambda_
    radii = r0 + delta_r * np.arange(max_rings)

    theta0 = np.deg2rad(theta0_deg)
    theta = np.linspace(0, 2 * np.pi, 1000)
    theta_deg = np.rad2deg(theta)

    AF = np.zeros_like(theta, dtype=complex)

    for ring in range(len(elements_per_ring)):
        N = elements_per_ring[ring]
        if N == 0:
            continue
        a = radii[ring]
        phi_n = 2 * np.pi * np.arange(N) / N
        for n in range(N):
            phase = k * a * (np.sin(theta) * np.cos(phi_n[n]) - np.sin(theta0))
            AF += np.exp(1j * phase)

    AF_norm = np.abs(AF) / np.max(np.abs(AF))
    AF_dB = 20 * np.log10(AF_norm + 1e-12)
    AF_dB[AF_dB < -40] = -40

    max_gain = 20 * np.log10(np.max(np.abs(AF)) + 1e-12)

    peaks, _ = find_peaks(AF_norm, distance=5)
    ssl = 0
    if len(peaks) > 1:
        sorted_peaks = np.sort(AF_norm[peaks])[::-1]
        ssl = 20 * np.log10(sorted_peaks[1] + 1e-12)

    return AF_dB, max_gain, ssl


# ==========================
# INFERENCE
# ==========================
def predict_from_elements(model, elements, theta0_deg, device):
    theta, AF_dB = calculate_antenna_pattern(elements, theta0_deg)

    fig = plt.figure(figsize=(3, 3), dpi=100)
    ax = plt.subplot(111, polar=True)
    ax.plot(theta, AF_dB, color='black')
    ax.set_rlim([-40, 0])
    ax.axis('off')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    plt.close(fig)

    image = Image.open(buf).convert('RGB')
    tensor = image_to_tensor(image).to(device)

    with torch.no_grad():
        pred = model(tensor)[0].cpu().numpy() * 10.0

    return np.round(pred).astype(int), image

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



# ==========================
# MAIN
# ==========================

def main():
    """
    Fonction principale pour tester le modèle manuellement
    (OUTPUT IDENTIQUE à la version originale)
    """
    clear_console()

    # =========================
    # Configuration des chemins
    # =========================
    script_dir = os.path.dirname(os.path.abspath(__file__))

    models_dir = os.path.join(script_dir, 'models')
    model_path = os.path.join(models_dir, 'best_vit_antenna_model.pth')

    # =========================
    # Vérification du modèle
    # =========================
    if not os.path.exists(model_path):
        print(f"❌ Modèle introuvable: {model_path}")
        print("   Veuillez d'abord entraîner le modèle avec vit_training.py")
        return

    # =========================
    # Device
    # =========================
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")

    # =========================
    # Chargement du modèle
    # =========================
    model = load_model(model_path, device)

    # =========================
    # Chargement Minput.npy (si dispo)
    # =========================
    Minput_complete_path = os.path.join(script_dir, 'Minput.npy')

    if os.path.exists(Minput_complete_path):
        Minput_complete = np.load(Minput_complete_path)
        max_main_lobe_gain = np.max(Minput_complete[0, :])
        max_true_SSL_gain = np.max(np.abs(Minput_complete[1, :]))
        max_HPBW = np.max(Minput_complete[2, :])
    else:
        max_main_lobe_gain = 30.0
        max_true_SSL_gain = 20.0
        max_HPBW = 180.0

    # =========================
    # Configuration d'entrée
    # =========================
    architecture_reference = [2, 3, 3, 3, 3]
    theta0deg = 45

    print("Architecture référence  :", architecture_reference)

    # =========================
    # Prédiction
    # =========================
    architecture_predicted, _, input_image = predict_from_elements_per_ring(
        model, architecture_reference, theta0deg, device
    )

    print("Architecture prédite    :", architecture_predicted.tolist())

    # =========================
    # Calcul des performances
    # =========================
    print("\n🔄 Calcul des performances...")

    AF_ref_dB, HPBW_ref, gain_main_ref, SSL_ref = calcul_AF_performance_metrics(
        architecture_reference, theta0deg
    )

    AF_pred_dB, HPBW_pred, gain_main_pred, SSL_pred = calcul_AF_performance_metrics(
        architecture_predicted, theta0deg
    )

    # =========================
    # Tracé polaire (SANS repères ni chiffres)
    # =========================
    plt.figure(figsize=(8, 6))
    ax = plt.subplot(111, polar=True)
    theta = np.linspace(0, 2 * np.pi, len(AF_ref_dB))

    ax.plot(theta, AF_ref_dB, label='Référence', linewidth=2)
    ax.plot(theta, AF_pred_dB, label='Prédiction', linewidth=2, linestyle='--')

    # Limites radiales
    ax.set_rlim([-40, 0])

    # ❌ Supprimer repères et chiffres
    ax.set_rticks([])
    ax.set_xticks([])
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.grid(False)

    # ❌ Supprimer le cercle polaire
    ax.spines['polar'].set_visible(False)

    # ✅ Garder uniquement la légende
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1.15))

    # ❌ Pas de titre (optionnel, plus clean)
    # ax.set_title("Diagramme de rayonnement (polaire)")

    # =========================
    # Tracé cartésien
    # =========================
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

    # =========================
    # Affichage theta0
    # =========================
    print(f"\ntheta0deg                 : {theta0deg:.2f}°")

    # =========================
    # Performances
    # =========================
    print(f"\n--- Performances Référence ---")
    print(f"Gain du lobe principal : {gain_main_ref:.2f} dB")
    print(f"True Side Lobe Gain   : {SSL_ref:.2f} dB")
    print(f"HPBW                  : {HPBW_ref:.2f}°")

    print(f"\n--- Performances Prédiction ---")
    print(f"Gain du lobe principal : {gain_main_pred:.2f} dB")
    print(f"True Side Lobe Gain   : {SSL_pred:.2f} dB")
    print(f"HPBW                  : {HPBW_pred:.2f}°")

    # =========================
    # Erreurs MAE
    # =========================
    mae_HPBW = abs(HPBW_pred - HPBW_ref)
    mae_main_lobe_gain = abs(gain_main_pred - gain_main_ref)
    mae_true_SSL_gain = abs(SSL_pred - SSL_ref)

    print("\n=== Erreurs absolues (MAE) entre prédiction et référence ===")
    print(f"Erreur Gain Lobe Principal : {mae_main_lobe_gain:.2f} dB")
    print(f"Erreur True SSL Gain      : {mae_true_SSL_gain:.2f} dB")
    print(f"Erreur HPBW               : {mae_HPBW:.2f} degrés")

    # =========================
    # Erreurs relatives pondérées
    # =========================
    w1, w2, w3 = 0.33, 0.33, 0.34

    err_rel_main_lobe_gain = 100 * mae_main_lobe_gain / (abs(max_main_lobe_gain) + 1e-8)
    err_rel_true_SSL_gain = 100 * mae_true_SSL_gain / (abs(max_true_SSL_gain) + 1e-8)
    err_rel_HPBW = 100 * mae_HPBW / (180 + 1e-8)

    error_pred_global = (
        w1 * err_rel_main_lobe_gain +
        w2 * err_rel_true_SSL_gain +
        w3 * err_rel_HPBW
    )

    print("\n=== Erreurs relatives de prédiction (%) ===")
    print(f"Erreur relative Gain Lobe Principal : {err_rel_main_lobe_gain:.2f} %")
    print(f"Erreur relative True SSL Gain      : {err_rel_true_SSL_gain:.2f} %")
    print(f"Erreur relative HPBW               : {err_rel_HPBW:.2f} %")

    print(f"\nErreur globale de prédiction pondérée : {error_pred_global:.2f} %")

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
if __name__ == '__main__':
    main()
