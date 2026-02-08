"""
TRAINING - Entrainer le modele LLM

L'entrainement consiste a:
1. Donner des exemples au modele (input, target)
2. Le modele fait une prediction
3. Calculer l'erreur (loss)
4. Ajuster les poids pour reduire l'erreur
5. Repeter des milliers de fois

C'est comme apprendre a un enfant:
- Montrer des exemples
- Corriger les erreurs
- Repeter jusqu'a ce qu'il comprenne
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
from tqdm import tqdm

# Importer nos modules
from tokenizer import SimpleTokenizer
from model import GPTModel
from dataset import TextDataset


class Trainer:
    """
    Classe pour entrainer le modele
    """

    def __init__(
        self,
        model,
        train_dataset,
        learning_rate=3e-4,
        batch_size=32,
        num_epochs=10,
        device='cpu'
    ):
        """
        Args:
            model: Le modele a entrainer
            train_dataset: Dataset d'entrainement
            learning_rate: Taux d'apprentissage (vitesse d'apprentissage)
            batch_size: Nombre d'exemples par batch
            num_epochs: Nombre de passages complets sur les donnees
            device: 'cpu' ou 'cuda' (GPU)
        """
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.device = device

        # DataLoader: charge les donnees par batches
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,  # Melanger pour mieux apprendre
            num_workers=0
        )

        # Optimizer: algorithme pour ajuster les poids (Adam est populaire)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate
        )

        # Historique de l'entrainement
        self.train_losses = []

        print(f"\n[OK] Trainer initialise")
        print(f"  Device: {device}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batches par epoch: {len(self.train_loader)}")

    def train_epoch(self):
        """
        Entraine le modele pour une epoch (un passage complet sur les donnees)
        """
        self.model.train()  # Mode entrainement
        total_loss = 0
        num_batches = 0

        # Barre de progression
        pbar = tqdm(self.train_loader, desc="Training")

        for batch_idx, (x, y) in enumerate(pbar):
            # Deplacer les donnees sur le device (CPU ou GPU)
            x = x.to(self.device)
            y = y.to(self.device)

            # 1. Forward pass: prediction du modele
            logits, loss = self.model(x, targets=y)

            # 2. Backward pass: calculer les gradients
            self.optimizer.zero_grad()  # Reset gradients
            loss.backward()  # Calculer gradients

            # 3. Gradient clipping (evite les gradients trop grands)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            # 4. Update weights: ajuster les poids
            self.optimizer.step()

            # Statistiques
            total_loss += loss.item()
            num_batches += 1

            # Mettre a jour la barre de progression
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Loss moyenne pour cette epoch
        avg_loss = total_loss / num_batches
        return avg_loss

    def train(self):
        """
        Boucle d'entrainement complete
        """
        print(f"\n{'='*50}")
        print(f"DEBUT DE L'ENTRAINEMENT")
        print(f"{'='*50}\n")

        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 50)

            # Entrainer une epoch
            avg_loss = self.train_epoch()

            # Sauvegarder l'historique
            self.train_losses.append(avg_loss)

            # Afficher les resultats
            print(f"\nEpoch {epoch + 1} terminee - Loss moyenne: {avg_loss:.4f}")

        print(f"\n{'='*50}")
        print(f"ENTRAINEMENT TERMINE!")
        print(f"{'='*50}")
        print(f"Loss finale: {self.train_losses[-1]:.4f}")
        print(f"Amelioration: {self.train_losses[0]:.4f} -> {self.train_losses[-1]:.4f}")

    def save_model(self, filepath):
        """
        Sauvegarder le modele entraine
        """
        # Creer le dossier si necessaire
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Sauvegarder
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
        }, filepath)

        print(f"\n[OK] Modele sauvegarde: {filepath}")


def main():
    """
    Script principal d'entrainement
    """
    print("="*50)
    print("ENTRAINEMENT D'UN LLM DE A A Z")
    print("="*50)

    # Parametres
    EMBED_DIM = 128
    NUM_HEADS = 8
    NUM_LAYERS = 4
    FF_DIM = 512
    MAX_SEQ_LENGTH = 64
    BATCH_SIZE = 16
    NUM_EPOCHS = 20
    LEARNING_RATE = 1e-3

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    # 1. Charger les donnees
    print("\n[ETAPE 1] Chargement des donnees...")
    data_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'sample_text.txt')

    if not os.path.exists(data_path):
        print("Fichier de donnees non trouve. Creation...")
        from dataset import create_sample_data
        data_path, sample_text = create_sample_data()
    else:
        with open(data_path, 'r', encoding='utf-8') as f:
            sample_text = f.read()

    print(f"  Texte charge: {len(sample_text)} caracteres")

    # 2. Creer le tokenizer
    print("\n[ETAPE 2] Creation du tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(sample_text)
    vocab_size = tokenizer.vocab_size

    # 3. Creer le dataset
    print("\n[ETAPE 3] Creation du dataset...")
    dataset = TextDataset(sample_text, tokenizer, MAX_SEQ_LENGTH)

    # 4. Creer le modele
    print("\n[ETAPE 4] Creation du modele...")
    model = GPTModel(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        max_seq_length=MAX_SEQ_LENGTH
    )

    # 5. Creer le trainer
    print("\n[ETAPE 5] Initialisation du trainer...")
    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        device=device
    )

    # 6. Entrainer
    print("\n[ETAPE 6] Entrainement du modele...")
    trainer.train()

    # 7. Sauvegarder
    print("\n[ETAPE 7] Sauvegarde du modele...")
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'trained_model.pt')
    trainer.save_model(model_path)

    # Sauvegarder aussi le tokenizer
    tokenizer_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'tokenizer.json')
    tokenizer.save(tokenizer_path)

    print(f"\n{'='*50}")
    print("TOUT EST TERMINE!")
    print(f"{'='*50}")
    print(f"Modele: {model_path}")
    print(f"Tokenizer: {tokenizer_path}")
    print("\nVous pouvez maintenant utiliser generate.py pour generer du texte!")


if __name__ == "__main__":
    main()
