# Guide de Démarrage Rapide - Projet ViT Antennes

## 🚀 Démarrage en 3 Étapes

### 1️⃣ Préparer les Données

```bash
# Depuis le dossier parent (ViT gen/)
python3 dataset.py
python3 repartition_training_test.py

# Copier les fichiers générés
cp *.npy antenna_vit_project/data/
```

### 2️⃣ Installer les Dépendances

```bash
cd antenna_vit_project
pip3 install -r requirements.txt
```

### 3️⃣ Exécuter le Pipeline Complet

```bash
./run_pipeline.sh
```

**OU exécuter manuellement :**

```bash
cd src

# Étape 1 : Générer les images
python3 image_generator.py

# Étape 2 : Entraîner le modèle
python3 vit_training.py

# Étape 3 : Tester le modèle
python3 vit_test.py
```

---

## 📊 Résultats Attendus

Après l'entraînement, vous obtiendrez :
- **MAE** : ~0.8-1.2 antennes par anneau
- **Prédictions exactes** : ~25-35% (toutes les valeurs correctes)
- **Erreur ≤ 1** : ~80-90% (configuration acceptable)

---

## 📖 Documentation Complète

Consultez `README.md` pour la documentation détaillée.

---

## 🐛 Problèmes Fréquents

### "Module torch not found"
```bash
pip3 install torch torchvision
```

### "Fichiers .npy manquants"
Exécutez d'abord `dataset.py` et `repartition_training_test.py` dans le dossier parent.

### Mémoire insuffisante
Réduisez `batch_size` dans `vit_training.py` :
```python
config['batch_size'] = 8  # Au lieu de 16
```

---

## 📁 Structure Résumée

```
antenna_vit_project/
├── src/              # Scripts Python
├── data/             # Données et images
├── models/           # Modèles entraînés
├── results/          # Résultats et graphiques
├── README.md         # Documentation complète
└── QUICKSTART.md     # Ce fichier
```

---

**✨ Bon développement !**
