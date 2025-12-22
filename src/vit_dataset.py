import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import scipy.io
import os
import sys

# ==========================================================
# Console separator
# ==========================================================
def clear_console(): 
    print("\n" + "="*80 + "\n" + " "*30 + "NOUVELLE EXÉCUTION\n" + "="*80 + "\n")

clear_console()

# ==========================================================
# PARAMETERS
# ==========================================================
nb_samples = 50000
max_rings = 5
max_elements = 10
theta0_max_deg = 180

carrierFreq = 2.45e9
c = 3e8
lambda_ = c / carrierFreq
k = 2 * np.pi / lambda_
r0 = 0.2 * lambda_
delta_r = 0.5 * lambda_

np.random.seed(46)

# ==========================================================
# DATA DIRECTORY
# ==========================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")
os.makedirs(data_dir, exist_ok=True)

# ==========================================================
# INITIALIZATION
# ==========================================================
Moutput = np.zeros((max_rings, nb_samples))  # Architecture
Minput  = np.zeros((4, nb_samples))          # [MainLobe, SSL, HPBW, theta0]

# ==========================================================
# DATA GENERATION
# ==========================================================
for sample_idx in range(nb_samples):

    # --- Random architecture ---
    while True:
        elements_per_ring = np.random.randint(0, max_elements + 1, size=max_rings)
        if np.any(elements_per_ring > 0):
            break
    Moutput[:, sample_idx] = elements_per_ring

    # --- Random steering angle ---
    theta0deg = np.random.uniform(0, theta0_max_deg)
    theta0 = np.deg2rad(theta0deg)
    phi0 = 0

    # --- Ring radii ---
    radii = r0 + delta_r * np.arange(max_rings)

    # --- Array factor ---
    theta = np.linspace(0, 2 * np.pi, 1000)
    AF_az = np.zeros_like(theta, dtype=complex)

    for ring in range(max_rings):
        a = radii[ring]
        N = elements_per_ring[ring]
        if N == 0:
            continue

        phi_n = 2 * np.pi * np.arange(N) / N
        for n in range(N):
            phase = k * a * (
                np.sin(theta) * np.cos(-phi_n[n])
                - np.sin(theta0) * np.cos(-phi_n[n])
            )
            AF_az += np.exp(1j * phase)

    # --- Normalization ---
    AF_abs = np.abs(AF_az)
    AF_norm = AF_abs / (np.max(AF_abs) + np.finfo(float).eps)
    AF_dB = 20 * np.log10(AF_norm + np.finfo(float).eps)
    AF_dB[AF_dB < -40] = -40
    theta_deg = np.rad2deg(theta)

    # --- Main lobe gain (non-normalized) ---
    maxVal_non_norm = 20 * np.log10(np.max(AF_abs) + np.finfo(float).eps)

    # --- HPBW ---
    maxIdx = np.argmax(AF_dB)
    halfPower = AF_dB[maxIdx] - 3

    AF_dB_ext = np.concatenate((AF_dB, AF_dB, AF_dB))
    theta_ext = np.concatenate((theta_deg - 360, theta_deg, theta_deg + 360))
    maxIdx_ext = maxIdx + len(theta_deg)

    left = np.where(AF_dB_ext[:maxIdx_ext] <= halfPower)[0]
    right = np.where(AF_dB_ext[maxIdx_ext:] <= halfPower)[0]

    if len(left) == 0 or len(right) == 0:
        HPBW = 180
    else:
        HPBW = theta_ext[maxIdx_ext + right[0]] - theta_ext[left[-1]]

    # --- SSL ---
    peaks, _ = find_peaks(AF_norm, distance=5)
    pk = AF_norm[peaks]

    if len(pk) <= 1:
        SSL = 0
    else:
        pk_sorted = np.sort(pk)[::-1]
        SSL = 20 * np.log10(pk_sorted[1] + np.finfo(float).eps)

    # --- Store ---
    Minput[:, sample_idx] = [maxVal_non_norm, SSL, HPBW, theta0deg]

# ==========================================================
# TRAIN / TEST SPLIT
# ==========================================================
total_cols = Minput.shape[1]
indices = np.random.permutation(total_cols)

nb_test = round(0.15 * total_cols)
test_idx = indices[:nb_test]
train_idx = indices[nb_test:]

Minput_training  = Minput[:, train_idx]
Moutput_training = Moutput[:, train_idx]

Minput_test  = Minput[:, test_idx]
Moutput_test = Moutput[:, test_idx]

# ==========================================================
# SAVE DATA (data/)
# ==========================================================

# --- Full dataset ---
np.save(os.path.join(data_dir, 'Minput.npy'), Minput)
np.save(os.path.join(data_dir, 'Moutput.npy'), Moutput)

scipy.io.savemat(os.path.join(data_dir, 'Minput.mat'), {'Minput': Minput})
scipy.io.savemat(os.path.join(data_dir, 'Moutput.mat'), {'Moutput': Moutput})

# --- Training ---
np.save(os.path.join(data_dir, 'Minput_training.npy'), Minput_training)
np.save(os.path.join(data_dir, 'Moutput_training.npy'), Moutput_training)

scipy.io.savemat(
    os.path.join(data_dir, 'Minput_training.mat'),
    {'Minput_training': Minput_training}
)
scipy.io.savemat(
    os.path.join(data_dir, 'Moutput_training.mat'),
    {'Moutput_training': Moutput_training}
)

# --- Test ---
np.save(os.path.join(data_dir, 'Minput_test.npy'), Minput_test)
np.save(os.path.join(data_dir, 'Moutput_test.npy'), Moutput_test)

scipy.io.savemat(
    os.path.join(data_dir, 'Minput_test.mat'),
    {'Minput_test': Minput_test}
)
scipy.io.savemat(
    os.path.join(data_dir, 'Moutput_test.mat'),
    {'Moutput_test': Moutput_test}
)

print("✅ Dataset generated, split, and saved in ./data/")