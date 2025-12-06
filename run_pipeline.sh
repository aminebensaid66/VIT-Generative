#!/bin/bash

# Script de lancement complet du projet Vision Transformer Antennes
# Ce script exécute toutes les étapes du pipeline

echo "=================================="
echo "  ViT Antenna Project - Pipeline  "
echo "=================================="
echo ""

# Couleurs pour l'affichage
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Vérifier si on est dans le bon dossier
if [ ! -d "src" ]; then
    echo -e "${RED}❌ Erreur: Exécutez ce script depuis le dossier antenna_vit_project${NC}"
    exit 1
fi

# Étape 1 : Vérifier les données
echo -e "${YELLOW}📂 Étape 1: Vérification des données...${NC}"
if [ ! -f "data/Minput_training.npy" ] || [ ! -f "data/Moutput_training.npy" ]; then
    echo -e "${RED}❌ Données manquantes dans data/${NC}"
    echo "   Veuillez copier les fichiers .npy depuis le dossier parent:"
    echo "   - Minput_training.npy"
    echo "   - Moutput_training.npy"
    echo "   - Minput_test.npy"
    echo "   - Moutput_test.npy"
    exit 1
fi
echo -e "${GREEN}✅ Données trouvées${NC}"
echo ""

# Étape 2 : Générer les images
echo -e "${YELLOW}🎨 Étape 2: Génération des images...${NC}"
cd src
python3 image_generator.py
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Erreur lors de la génération des images${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Images générées${NC}"
echo ""

# Étape 3 : Entraînement
echo -e "${YELLOW}🚀 Étape 3: Entraînement du modèle ViT...${NC}"
echo "   (Cela peut prendre plusieurs heures sur CPU)"
python3 vit_training.py
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Erreur lors de l'entraînement${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Entraînement terminé${NC}"
echo ""

# Étape 4 : Test et évaluation
echo -e "${YELLOW}🧪 Étape 4: Test et évaluation...${NC}"
python3 vit_test.py
if [ $? -ne 0 ]; then
    echo -e "${RED}❌ Erreur lors du test${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Test terminé${NC}"
echo ""

# Résumé
echo "=================================="
echo -e "${GREEN}✅ Pipeline complet terminé!${NC}"
echo "=================================="
echo ""
echo "📁 Résultats disponibles dans:"
echo "   - models/best_vit_antenna_model.pth"
echo "   - results/training_history.png"
echo "   - results/error_distribution.png"
echo "   - results/test_predictions.npz"
echo ""
