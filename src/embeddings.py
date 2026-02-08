"""
EMBEDDINGS - Transformer les tokens en vecteurs riches en sens

Un embedding transforme un nombre (token) en un vecteur de nombres flottants.

Exemple:
Token 42 -> [0.23, -0.11, 0.87, 0.45, -0.32, ...]
                    (embedding de dimension 512)

Ces vecteurs sont APPRIS pendant l'entraînement pour capturer le sens.
"""

import torch
import torch.nn as nn
import math


class TokenEmbedding(nn.Module):
    """
    Convertit les tokens (nombres entiers) en vecteurs denses

    Paramètres:
        vocab_size: Nombre total de tokens différents
        embed_dim: Dimension de chaque vecteur d'embedding

    Exemple:
        vocab_size = 1000 (1000 tokens différents)
        embed_dim = 128 (chaque token devient un vecteur de 128 nombres)
    """

    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # La table d'embedding : une matrice de taille (vocab_size, embed_dim)
        # Chaque ligne = le vecteur d'embedding pour un token
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        print(f"[OK] Token Embedding cree: {vocab_size} tokens -> vecteurs de dim {embed_dim}")

    def forward(self, tokens):
        """
        Convertit les tokens en embeddings

        Args:
            tokens: Tensor de forme (batch_size, seq_length)
                   Ex: [[1, 5, 12], [3, 8, 4]] = 2 séquences de 3 tokens

        Returns:
            embeddings: Tensor de forme (batch_size, seq_length, embed_dim)
        """
        # Récupérer les vecteurs correspondant aux tokens
        return self.embedding(tokens)


class PositionalEncoding(nn.Module):
    """
    Ajoute l'information de POSITION dans la séquence

    POURQUOI C'EST CRUCIAL:
    Sans cela, "Je mange une pomme" = "Une pomme mange je"
    Le modèle ne sait pas l'ORDRE des mots !

    Le positional encoding utilise des fonctions sin/cos pour créer
    des vecteurs uniques pour chaque position.

    Position 0: [sin(0/10000^(0/d)), cos(0/10000^(0/d)), ...]
    Position 1: [sin(1/10000^(0/d)), cos(1/10000^(0/d)), ...]
    ...
    """

    def __init__(self, embed_dim, max_seq_length=512, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.dropout = nn.Dropout(p=dropout)

        # Créer une matrice de positions (max_seq_length, embed_dim)
        pe = torch.zeros(max_seq_length, embed_dim)

        # Position de chaque token (0, 1, 2, ..., max_seq_length-1)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)

        # Diviseur pour les fréquences (utilisé dans sin/cos)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )

        # Appliquer sin aux indices pairs, cos aux indices impairs
        pe[:, 0::2] = torch.sin(position * div_term)  # Indices pairs
        pe[:, 1::2] = torch.cos(position * div_term)  # Indices impairs

        # Ajouter dimension batch: (1, max_seq_length, embed_dim)
        pe = pe.unsqueeze(0)

        # Enregistrer comme buffer (non entraînable)
        self.register_buffer('pe', pe)

        print(f"[OK] Positional Encoding cree: max_seq_length={max_seq_length}")

    def forward(self, x):
        """
        Ajoute le positional encoding aux embeddings

        Args:
            x: Tensor de forme (batch_size, seq_length, embed_dim)

        Returns:
            x + positional encoding
        """
        seq_length = x.size(1)

        # Ajouter le positional encoding (seulement pour la longueur de la séquence)
        x = x + self.pe[:, :seq_length, :]
        return self.dropout(x)


class Embeddings(nn.Module):
    """
    Combinaison complète: Token Embeddings + Positional Encoding

    C'est la première couche d'un LLM:
    Tokens -> Embeddings -> Embeddings + Position
    """

    def __init__(self, vocab_size, embed_dim, max_seq_length=512, dropout=0.1):
        super().__init__()

        # Token embeddings
        self.token_embedding = TokenEmbedding(vocab_size, embed_dim)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(embed_dim, max_seq_length, dropout)

    def forward(self, tokens):
        """
        Convertit tokens en embeddings avec information de position

        Args:
            tokens: (batch_size, seq_length)

        Returns:
            embeddings: (batch_size, seq_length, embed_dim)
        """
        # Étape 1: Convertir tokens en embeddings
        x = self.token_embedding(tokens)

        # Étape 2: Ajouter l'information de position
        x = self.positional_encoding(x)

        return x


def test_embeddings():
    """
    Test pour comprendre les embeddings
    """
    print("="*50)
    print("TEST DES EMBEDDINGS")
    print("="*50)

    # Paramètres
    vocab_size = 100  # 100 tokens différents
    embed_dim = 64    # Chaque token devient un vecteur de 64 dimensions
    seq_length = 10   # Séquence de 10 tokens
    batch_size = 2    # 2 séquences en parallèle

    # Créer le module d'embeddings
    embeddings = Embeddings(vocab_size, embed_dim, max_seq_length=512)

    # Créer des tokens d'exemple
    # 2 séquences de 10 tokens chacune
    tokens = torch.randint(0, vocab_size, (batch_size, seq_length))
    print(f"\n[INPUT] Tokens shape: {tokens.shape}")
    print(f"  Exemple tokens: {tokens[0].tolist()}")

    # Obtenir les embeddings
    embedded = embeddings(tokens)
    print(f"\n[OUTPUT] Embeddings shape: {embedded.shape}")
    print(f"  = {batch_size} sequences x {seq_length} tokens x {embed_dim} dimensions")

    # Montrer un exemple de vecteur
    print(f"\n[EXEMPLE] Premier token de la première séquence:")
    print(f"  Token ID: {tokens[0, 0].item()}")
    print(f"  Vecteur embedding (premiers 10 valeurs):")
    print(f"  {embedded[0, 0, :10].tolist()}")

    print(f"\n[SUCCESS] Les embeddings fonctionnent!")

    return embeddings


if __name__ == "__main__":
    test_embeddings()
