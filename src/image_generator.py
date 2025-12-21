"""
Génération d'images à partir des spécifications d'antennes
Utilise le même calcul physique que circular antenna array.py
Génère des diagrammes polaires réalistes en noir sur fond blanc
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import os
from tqdm import tqdm
import shutil


def calculate_antenna_pattern(elements_per_ring, theta0_deg):
    """
    Calcule le diagramme de rayonnement réel basé sur la configuration d'antennes
    Utilise le même algorithme que circular antenna array.py
    
    Args:
        elements_per_ring: Liste de 5 entiers (nombre d'antennes par anneau)
        theta0_deg: Angle de pointage en degrés
    
    Returns:
        theta: Angles en radians (0 à 2π)
        AF_dB_az: Gain en dB (valeurs entre -40 et 0)
    """
    # Constantes physiques
    carrierFreq = 2.45e9
    c = 3e8
    lambda_ = c / carrierFreq
    k = 2 * np.pi / lambda_
    
    # Configuration des anneaux
    rings = 5
    radii = np.linspace(0.2 * lambda_, 2.2 * lambda_, rings)
    
    # Angle de pointage
    theta0 = np.deg2rad(theta0_deg)
    phi0 = 0
    
    # Calcul du facteur de réseau 2D azimutal
    theta = np.linspace(0, 2 * np.pi, 1000)
    phi = 0
    AF_az = np.zeros_like(theta, dtype=complex)
    
    for ring in range(rings):
        a = radii[ring]
        N = int(elements_per_ring[ring])
        if N == 0:
            continue
        phi_n = 2 * np.pi * np.arange(N) / N
        for n in range(N):
            phase = k * a * (np.sin(theta) * np.cos(phi - phi_n[n]) - 
                           np.sin(theta0) * np.cos(phi0 - phi_n[n]))
            AF_az += np.exp(1j * phase)
    
    # Normalisation et conversion en dB
    AF_norm_az = np.abs(AF_az) / np.max(np.abs(AF_az))
    AF_dB_az = 20 * np.log10(AF_norm_az + np.finfo(float).eps)
    AF_dB_az[AF_dB_az < -40] = -40
    
    return theta, AF_dB_az


def generate_all_images(Minput, Moutput, output_dir, prefix='spec_image', image_size=224):
    """
    Génère toutes les images pour un ensemble de spécifications
    Utilise les vraies configurations d'antennes depuis Moutput
    
    Args:
        Minput: Matrice (4, nb_samples) contenant les spécifications
        Moutput: Matrice (5, nb_samples) contenant les configurations d'antennes
        output_dir: Dossier de sortie pour les images
        prefix: Préfixe pour les noms de fichiers
        image_size: Taille des images
    
    Returns:
        nb_images: Nombre d'images générées
    """
    os.makedirs(output_dir, exist_ok=True)
    
    nb_samples = Minput.shape[1]
    
    print(f"\n🎨 Génération de {nb_samples} images dans {output_dir}")
    
    for i in tqdm(range(nb_samples), desc="Génération des images"):
        save_path = os.path.join(output_dir, f'{prefix}_{i}.png')
        
        # Utiliser la vraie configuration d'antennes depuis Moutput
        elements_per_ring = Moutput[:, i]
        theta0 = Minput[3, i]
        
        # Calculer le VRAI diagramme
        theta, AF_dB_az = calculate_antenna_pattern(elements_per_ring, theta0)
        
        # Créer l'image à partir du vrai pattern
        create_polar_image(theta, AF_dB_az, image_size, save_path)
    
    print(f"✅ {nb_samples} images générées avec succès!")
    return nb_samples


def create_polar_image(theta, AF_dB_az, image_size=224, save_path=None):
    """
    Crée une image polaire à partir d'un diagramme calculé
    Format: EXACTEMENT comme le tracé polaire de circular antenna array.py
    Forme noire sur fond blanc, sans annotations
    
    Args:
        theta: Angles en radians
        AF_dB_az: Gain en dB (valeurs entre -40 et 0)
        image_size: Taille de l'image
        save_path: Chemin de sauvegarde
    """
    # Créer la figure polaire EXACTEMENT comme dans circular antenna array.py
    dpi = 100
    fig_size = image_size / dpi
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi, facecolor='white')
    ax = plt.subplot(111, polar=True)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Tracer avec AF_dB_az (valeurs en dB entre -40 et 0)
    # IMPORTANT: Seulement la ligne noire, PAS de remplissage
    ax.plot(theta, AF_dB_az, color='black', linewidth=2)
    
    # Définir les limites radiales comme dans le code original
    ax.set_rlim([-40, 0])
    
    # Supprimer tous les éléments visuels (grilles, labels, ticks)
    ax.set_rticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines['polar'].set_visible(False)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    
    # Enlever les marges
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Sauvegarder directement dans un buffer
    from PIL import Image
    import io
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    
    # IMPORTANT : Fermer la figure pour libérer la mémoire
    plt.close(fig)
    
    # Charger l'image et redimensionner
    image_pil = Image.open(buf).convert('RGB')
    image_pil = image_pil.resize((image_size, image_size), Image.Resampling.LANCZOS)
    
    # Sauvegarder
    if save_path:
        image_pil.save(save_path)


if __name__ == "__main__":
    """
    Script principal pour générer les images d'entraînement et de test
    """
    # Déterminer le chemin du projet
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, 'data')
    
    # Charger les données d'entraînement et de test
    print("\n" + "="*80)
    print(" "*25 + "GÉNÉRATION DES IMAGES")
    print("="*80 + "\n")
    
    # Vérifier si les fichiers existent
    training_input = os.path.join(data_dir, 'Minput_training.npy')
    training_output = os.path.join(data_dir, 'Moutput_training.npy')
    test_input = os.path.join(data_dir, 'Minput_test.npy')
    test_output = os.path.join(data_dir, 'Moutput_test.npy')
    
    if not os.path.exists(training_input) or not os.path.exists(training_output):
        print(f"❌ Fichiers introuvables!")
        print("   Veuillez d'abord exécuter dataset.py et repartition_training_test.py")
        exit(1)
    
    # Charger les données
    Minput_training = np.load(training_input)
    Moutput_training = np.load(training_output)
    Minput_test = np.load(test_input)
    Moutput_test = np.load(test_output)
    
    print(f"📊 Données chargées:")
    print(f"   - Training: {Minput_training.shape[1]} échantillons")
    print(f"   - Test: {Minput_test.shape[1]} échantillons")
    
    # Générer les images d'entraînement
    training_images_dir = os.path.join(data_dir, 'training_images')
    generate_all_images(Minput_training, Moutput_training, training_images_dir, 
                       prefix='spec_image', image_size=256)
    
    # Générer les images de test
    test_images_dir = os.path.join(data_dir, 'test_images')
    generate_all_images(Minput_test, Moutput_test, test_images_dir, 
                       prefix='spec_image', image_size=256)
    
    # Sauvegarder les matrices dans data_dir aux formats .mat et .npy
    print("\n💾 Sauvegarde des matrices dans le dossier data/...")
    
    # Sauvegarder les matrices d'entraînement
    np.save(os.path.join(data_dir, 'Minput_training.npy'), Minput_training)
    np.save(os.path.join(data_dir, 'Moutput_training.npy'), Moutput_training)
    scipy.io.savemat(os.path.join(data_dir, 'Minput_training.mat'), 
                     {'Minput_training': Minput_training})
    scipy.io.savemat(os.path.join(data_dir, 'Moutput_training.mat'), 
                     {'Moutput_training': Moutput_training})
    
    # Sauvegarder les matrices de test
    np.save(os.path.join(data_dir, 'Minput_test.npy'), Minput_test)
    np.save(os.path.join(data_dir, 'Moutput_test.npy'), Moutput_test)
    scipy.io.savemat(os.path.join(data_dir, 'Minput_test.mat'), 
                     {'Minput_test': Minput_test})
    scipy.io.savemat(os.path.join(data_dir, 'Moutput_test.mat'), 
                     {'Moutput_test': Moutput_test})
    
    print("✅ Matrices sauvegardées aux formats .mat et .npy")
    
    print("\n" + "="*80)
    print("✅ Toutes les images et matrices ont été générées avec succès!")
    print("="*80 + "\n")
