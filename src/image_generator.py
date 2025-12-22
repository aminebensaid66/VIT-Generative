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
from PIL import Image
import io

# ==========================================================
# CONFIGURATION (modifiable)
# ==========================================================
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')  # <- CHANGE THIS PATH IF NEEDED
IMAGE_SIZE = 256
DB_FLOOR = -40
NB_THETA = 1000
LINE_WIDTH = 2

# Antenna constants (match dataset.py)
CARRIER_FREQ = 2.45e9
C = 3e8
LAMBDA = C / CARRIER_FREQ
K = 2 * np.pi / LAMBDA
NB_RINGS = 5
R0 = 0.2 * LAMBDA
DELTA_R = 0.5 * LAMBDA
# ==========================================================

def calculate_antenna_pattern(elements_per_ring, theta0_deg):
    theta0 = np.deg2rad(theta0_deg)
    phi0 = 0
    radii = R0 + DELTA_R * np.arange(NB_RINGS)
    theta = np.linspace(0, 2 * np.pi, NB_THETA)
    AF_az = np.zeros_like(theta, dtype=complex)

    for ring in range(NB_RINGS):
        a = radii[ring]
        N = int(elements_per_ring[ring])
        if N == 0:
            continue
        phi_n = 2 * np.pi * np.arange(N) / N
        for n in range(N):
            phase = K * a * (np.sin(theta) * np.cos(phi0 - phi_n[n]) - np.sin(theta0) * np.cos(phi0 - phi_n[n]))
            AF_az += np.exp(1j * phase)

    AF_norm = np.abs(AF_az) / np.max(np.abs(AF_az))
    AF_dB_az = 20 * np.log10(AF_norm + np.finfo(float).eps)
    AF_dB_az[AF_dB_az < DB_FLOOR] = DB_FLOOR
    return theta, AF_dB_az

def create_polar_image(theta, AF_dB_az, image_size=IMAGE_SIZE, save_path=None):
    fig_size = image_size / 100
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=100, facecolor='white')
    ax = plt.subplot(111, polar=True)
    ax.set_facecolor('white')
    ax.plot(theta, AF_dB_az, color='black', linewidth=LINE_WIDTH)
    ax.set_rlim([DB_FLOOR, 0])
    ax.set_rticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines['polar'].set_visible(False)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
    if save_path:
        img.save(save_path)

def generate_all_images(Minput, Moutput, output_dir, prefix='spec_image', image_size=IMAGE_SIZE):
    os.makedirs(output_dir, exist_ok=True)
    nb_samples = Minput.shape[1]
    print(f"\n🎨 Génération de {nb_samples} images dans {output_dir}")
    for i in tqdm(range(nb_samples), desc="Génération des images"):
        elements_per_ring = Moutput[:, i]
        theta0 = Minput[3, i]
        theta, AF_dB_az = calculate_antenna_pattern(elements_per_ring, theta0)
        save_path = os.path.join(output_dir, f'{prefix}_{i}.png')
        create_polar_image(theta, AF_dB_az, image_size, save_path)
    print(f"✅ {nb_samples} images générées avec succès!")
    return nb_samples

if __name__ == "__main__":
    print("\n" + "="*80)
    print(" " * 25 + "GÉNÉRATION DES IMAGES")
    print("="*80 + "\n")

    # --- Chemins des fichiers dans le dossier DATA_DIR ---
    training_input = os.path.join(DATA_DIR, 'Minput_training.npy')
    training_output = os.path.join(DATA_DIR, 'Moutput_training.npy')
    test_input = os.path.join(DATA_DIR, 'Minput_test.npy')
    test_output = os.path.join(DATA_DIR, 'Moutput_test.npy')

    # Vérifier si les fichiers existent
    if not all(os.path.exists(f) for f in [training_input, training_output, test_input, test_output]):
        print("❌ Fichiers introuvables! Veuillez exécuter dataset.py et repartition_training_test.py")
        exit(1)

    # Charger les données
    Minput_training = np.load(training_input)
    Moutput_training = np.load(training_output)
    Minput_test = np.load(test_input)
    Moutput_test = np.load(test_output)

    print(f"📊 Données chargées:")
    print(f"   - Training: {Minput_training.shape[1]} échantillons")
    print(f"   - Test: {Minput_test.shape[1]} échantillons")

    # Générer les images
    training_images_dir = os.path.join(DATA_DIR, 'training_images')
    test_images_dir = os.path.join(DATA_DIR, 'test_images')

    generate_all_images(Minput_training, Moutput_training, training_images_dir)
    generate_all_images(Minput_test, Moutput_test, test_images_dir)

    # Sauvegarder les matrices dans DATA_DIR
    for arr_name, arr in zip(
        ['Minput_training', 'Moutput_training', 'Minput_test', 'Moutput_test'],
        [Minput_training, Moutput_training, Minput_test, Moutput_test]
    ):
        np.save(os.path.join(DATA_DIR, f'{arr_name}.npy'), arr)
        scipy.io.savemat(os.path.join(DATA_DIR, f'{arr_name}.mat'), {arr_name: arr})

    print("✅ Toutes les images et matrices ont été générées avec succès!")