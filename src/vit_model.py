"""
Architecture Vision Transformer (ViT) adaptée pour la prédiction 
de configurations d'antennes circulaires
"""

import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights


class AntennaViT(nn.Module):
    """
    Vision Transformer adapté pour prédire la configuration d'antennes
    
    Entrée: Image RGB 256x256 (diagramme de rayonnement polaire)
    Sortie: 5 valeurs (nombre d'antennes pour chaque anneau)
    """
    def __init__(self, num_rings=5, pretrained=True, dropout=0.1):
        """
        Args:
            num_rings: Nombre d'anneaux (5 par défaut)
            pretrained: Utiliser les poids pré-entraînés sur ImageNet
            dropout: Taux de dropout pour la régularisation
        """
        super(AntennaViT, self).__init__()
        
        self.num_rings = num_rings
        
        # Charger ViT pré-entraîné (ViT-B/16) - images 224x224
        if pretrained:
            print("🔄 Chargement du modèle ViT-B/16 pré-entraîné (224x224)...")
            self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            print("🔄 Initialisation du modèle ViT-B/16 sans pré-entraînement...")
            self.vit = vit_b_16(weights=None)
        
        # Récupérer la dimension de sortie de l'encodeur ViT
        # Pour ViT-B/16: 768 dimensions
        in_features = self.vit.heads.head.in_features
        
        # Remplacer la tête de classification par une tête de régression
        # Architecture: 768 → 256 → 128 → 5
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
            nn.Sigmoid()  # Sortie entre 0 et 1 (sera dénormalisée après)
        )
        
        print(f"✅ Modèle AntennaViT créé: {in_features} → 256 → 128 → {num_rings}")
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Tensor (batch_size, 3, 224, 224)
        
        Returns:
            output: Tensor (batch_size, num_rings) avec valeurs entre 0 et 1
        """
        return self.vit(x)
    
    def freeze_encoder(self):
        """
        Gèle les paramètres de l'encodeur ViT (transfer learning)
        Seule la tête de régression sera entraînée
        """
        for param in self.vit.conv_proj.parameters():
            param.requires_grad = False
        for param in self.vit.encoder.parameters():
            param.requires_grad = False
        print("🔒 Encodeur ViT gelé (seule la tête sera entraînée)")
    
    def unfreeze_encoder(self):
        """
        Dégèle tous les paramètres du modèle (fine-tuning complet)
        """
        for param in self.parameters():
            param.requires_grad = True
        print("🔓 Tous les paramètres sont dégelés (fine-tuning complet)")
    
    def count_parameters(self):
        """
        Compte le nombre de paramètres entraînables
        
        Returns:
            trainable, total: Nombre de paramètres entraînables et total
        """
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total


class AntennaViTLightweight(nn.Module):
    """
    Version légère du ViT pour des ressources limitées
    Utilise moins de couches dans la tête de régression
    """
    def __init__(self, num_rings=5, pretrained=True):
        super(AntennaViTLightweight, self).__init__()
        
        self.num_rings = num_rings
        
        if pretrained:
            self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            self.vit = vit_b_16(weights=None)
        
        in_features = self.vit.heads.head.in_features
        
        # Tête plus simple: 768 → 128 → 5
        self.vit.heads = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_rings),
            nn.Sigmoid()
        )
        
        print(f"✅ Modèle AntennaViTLightweight créé: {in_features} → 128 → {num_rings}")
    
    def forward(self, x):
        return self.vit(x)


if __name__ == "__main__":
    """
    Test du modèle
    """
    print("\n" + "="*80)
    print(" "*25 + "TEST DU MODÈLE ViT")
    print("="*80 + "\n")
    
    # Créer le modèle
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    model = AntennaViT(num_rings=5, pretrained=True, dropout=0.1)
    model = model.to(device)
    
    # Compter les paramètres
    trainable, total = model.count_parameters()
    print(f"\n📊 Paramètres du modèle:")
    print(f"   - Entraînables: {trainable:,}")
    print(f"   - Total: {total:,}")
    print(f"   - Ratio: {trainable/total*100:.1f}%")
    
    # Test avec un batch fictif
    print(f"\n🧪 Test avec un batch fictif...")
    dummy_input = torch.randn(4, 3, 224, 224).to(device)  # Batch de 4 images
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"   - Input shape: {dummy_input.shape}")
    print(f"   - Output shape: {output.shape}")
    print(f"   - Output (normalisé): {output[0].cpu().numpy()}")
    print(f"   - Output (dénormalisé): {(output[0] * 10).cpu().numpy()}")
    
    # Test du mode freeze
    print(f"\n🔒 Test du mode freeze...")
    model.freeze_encoder()
    trainable_frozen, _ = model.count_parameters()
    print(f"   - Paramètres entraînables après freeze: {trainable_frozen:,}")
    
    model.unfreeze_encoder()
    trainable_unfrozen, _ = model.count_parameters()
    print(f"   - Paramètres entraînables après unfreeze: {trainable_unfrozen:,}")
    
    print("\n" + "="*80)
    print("✅ Test du modèle réussi!")
    print("="*80 + "\n")
