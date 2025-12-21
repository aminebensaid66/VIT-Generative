"""
Dataset PyTorch pour charger les images de spécifications d'antennes
et les configurations d'antennes associées
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
from torchvision import transforms


class AntennaSpecsImageDataset(Dataset):
    """
    Dataset PyTorch pour charger les images de spécifications
    et les configurations d'antennes associées
    """
    def __init__(self, image_dir, Moutput, transform=None, prefix='spec_image'):
        """
        Args:
            image_dir: Dossier contenant les images générées
            Moutput: Matrice des configurations (5, nb_samples)
            transform: Transformations à appliquer aux images
            prefix: Préfixe des noms de fichiers images
        """
        self.image_dir = image_dir
        self.Moutput = Moutput.T  # Transposer pour avoir (nb_samples, 5)
        self.transform = transform
        self.prefix = prefix
        
        # Vérifier que les images existent
        self.image_paths = []
        for idx in range(len(self.Moutput)):
            img_path = os.path.join(self.image_dir, f'{self.prefix}_{idx}.png')
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image introuvable: {img_path}")
            self.image_paths.append(img_path)
        
    def __len__(self):
        return len(self.Moutput)
    
    def __getitem__(self, idx):
        # Charger l'image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Configuration cible (nombre d'antennes par anneau)
        config = torch.tensor(self.Moutput[idx], dtype=torch.float32)
        
        return image, config


class AntennaSpecsNumpyDataset(Dataset):
    """
    Dataset PyTorch pour charger les images depuis un fichier .npy
    et les configurations d'antennes associées
    """
    def __init__(self, images_npy_path, Moutput, transform=None):
        """
        Args:
            images_npy_path: Chemin vers le fichier .npy contenant toutes les images
            Moutput: Matrice des configurations (5, nb_samples)
            transform: Transformations à appliquer aux images
        """
        self.images = np.load(images_npy_path)  # Shape: (nb_samples, H, W, 3)
        self.Moutput = Moutput.T  # Transposer pour avoir (nb_samples, 5)
        self.transform = transform
        
        # Vérifier la cohérence
        if len(self.images) != len(self.Moutput):
            raise ValueError(f"Nombre d'images ({len(self.images)}) != nombre de configs ({len(self.Moutput)})")
        
    def __len__(self):
        return len(self.Moutput)
    
    def __getitem__(self, idx):
        # Récupérer l'image depuis le array numpy
        image_array = self.images[idx]  # Shape: (H, W, 3), dtype: uint8
        
        # Convertir en PIL Image
        image = Image.fromarray(image_array)
        
        if self.transform:
            image = self.transform(image)
        
        # Configuration cible (nombre d'antennes par anneau)
        config = torch.tensor(self.Moutput[idx], dtype=torch.float32)
        
        return image, config


def get_vit_transforms(training=True):
    """
    Retourne les transformations appropriées pour ViT
    
    Args:
        training: Si True, ajoute de l'augmentation de données
    
    Returns:
        transforms.Compose: Pipeline de transformations
    """
    if training:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


def create_dataloaders(data_dir, batch_size=16, num_workers=2, use_npy=False):
    """
    Crée les dataloaders pour l'entraînement et le test
    
    Args:
        data_dir: Dossier contenant les données (avec training_images/, test_images/, etc.)
        batch_size: Taille des batches
        num_workers: Nombre de workers pour le chargement des données
        use_npy: Si True, charge les images depuis les fichiers .npy au lieu des PNG
    
    Returns:
        train_loader, test_loader: DataLoaders PyTorch
    """
    # Charger les configurations
    Moutput_training = np.load(os.path.join(data_dir, 'Moutput_training.npy'))
    Moutput_test = np.load(os.path.join(data_dir, 'Moutput_test.npy'))
    
    # Normaliser les sorties (0-10 antennes → 0-1)
    Moutput_training_norm = Moutput_training / 10.0
    Moutput_test_norm = Moutput_test / 10.0
    
    # Créer les datasets selon le mode choisi
    if use_npy:
        print("📦 Chargement des images depuis les fichiers .npy")
        train_dataset = AntennaSpecsNumpyDataset(
            images_npy_path=os.path.join(data_dir, 'training_images_matrix.npy'),
            Moutput=Moutput_training_norm,
            transform=get_vit_transforms(training=True)
        )
        
        test_dataset = AntennaSpecsNumpyDataset(
            images_npy_path=os.path.join(data_dir, 'test_images_matrix.npy'),
            Moutput=Moutput_test_norm,
            transform=get_vit_transforms(training=False)
        )
    else:
        print("🖼️  Chargement des images depuis les fichiers PNG")
        train_dataset = AntennaSpecsImageDataset(
            image_dir=os.path.join(data_dir, 'training_images'),
            Moutput=Moutput_training_norm,
            transform=get_vit_transforms(training=True),
            prefix='spec_image'
        )
        
        test_dataset = AntennaSpecsImageDataset(
            image_dir=os.path.join(data_dir, 'test_images'),
            Moutput=Moutput_test_norm,
            transform=get_vit_transforms(training=False),
            prefix='spec_image'
        )
    
    # Créer les dataloaders
    # Désactiver pin_memory sur MPS (pas supporté)
    use_pin_memory = torch.cuda.is_available()
    # persistent_workers désactivé pour économiser mémoire
    use_persistent = False
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent if num_workers > 0 else False
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent if num_workers > 0 else False
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    """
    Test du dataset
    """
    import sys
    
    # Chemins
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, 'data')
    
    print("\n" + "="*80)
    print(" "*25 + "TEST DU DATASET")
    print("="*80 + "\n")
    
    try:
        train_loader, test_loader = create_dataloaders(data_dir, batch_size=4, num_workers=0)
        
        print(f"✅ Dataloaders créés avec succès!")
        print(f"   - Training batches: {len(train_loader)}")
        print(f"   - Test batches: {len(test_loader)}")
        
        # Charger un batch
        images, configs = next(iter(train_loader))
        print(f"\n📊 Exemple de batch:")
        print(f"   - Images shape: {images.shape}")
        print(f"   - Configs shape: {configs.shape}")
        print(f"   - Exemple de config: {configs[0].numpy() * 10}")  # Dénormaliser
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        sys.exit(1)
    
    print("\n" + "="*80 + "\n")
