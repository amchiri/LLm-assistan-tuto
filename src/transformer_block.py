"""
TRANSFORMER BLOCK - Un bloc complet de l'architecture Transformer

Un bloc Transformer combine:
1. Multi-Head Attention (pour comprendre le contexte)
2. Feed-Forward Network (pour traiter l'information)
3. Layer Normalization (pour stabiliser l'entraînement)
4. Residual Connections (pour faciliter l'apprentissage)

Architecture:
Input -> [LayerNorm -> Attention -> Add] -> [LayerNorm -> FFN -> Add] -> Output
         |_______________|                  |_______________|
         Residual Connection                Residual Connection
"""

import torch
import torch.nn as nn
from attention import MultiHeadAttention


class FeedForward(nn.Module):
    """
    Feed-Forward Network (FFN)

    Architecture simple:
    Input -> Linear -> ReLU -> Linear -> Output

    POURQUOI?
    L'attention mélange l'information entre tokens.
    Le FFN traite chaque token indépendamment pour
    transformer cette information.

    Typiquement, la dimension intermédiaire est 4x plus grande:
    embed_dim=512 -> ff_dim=2048 -> embed_dim=512
    """

    def __init__(self, embed_dim, ff_dim, dropout=0.1):
        """
        Args:
            embed_dim: Dimension d'entrée/sortie
            ff_dim: Dimension cachée (généralement 4 * embed_dim)
            dropout: Taux de dropout
        """
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Un bloc Transformer complet

    C'est l'unité de base d'un LLM. On empile plusieurs blocs
    pour créer un modèle profond.

    GPT-3 par exemple: 96 blocs Transformer!
    """

    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        """
        Args:
            embed_dim: Dimension des embeddings
            num_heads: Nombre de têtes d'attention
            ff_dim: Dimension du feed-forward
            dropout: Taux de dropout
        """
        super().__init__()

        # Composants principaux
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embed_dim, ff_dim, dropout)

        # Layer Normalization (stabilise l'entraînement)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        print(f"[OK] Transformer Block: embed_dim={embed_dim}, heads={num_heads}, ff_dim={ff_dim}")

    def forward(self, x, mask=None):
        """
        Args:
            x: (batch_size, seq_length, embed_dim)
            mask: Masque causal optionnel

        Returns:
            output: (batch_size, seq_length, embed_dim)
        """
        # Bloc 1: Attention avec connexion résiduelle
        # Pre-LN (Layer Norm avant): plus stable pour l'entraînement
        attn_output = self.attention(self.ln1(x), mask)
        x = x + self.dropout(attn_output)  # Residual connection

        # Bloc 2: Feed-Forward avec connexion résiduelle
        ff_output = self.feed_forward(self.ln2(x))
        x = x + self.dropout(ff_output)  # Residual connection

        return x


def test_transformer_block():
    """
    Test d'un bloc Transformer
    """
    print("="*50)
    print("TEST DU BLOC TRANSFORMER")
    print("="*50)

    # Paramètres
    batch_size = 2
    seq_length = 10
    embed_dim = 128
    num_heads = 8
    ff_dim = 512  # 4 * embed_dim

    # Créer un bloc Transformer
    block = TransformerBlock(embed_dim, num_heads, ff_dim)

    # Données d'exemple
    x = torch.randn(batch_size, seq_length, embed_dim)
    print(f"\n[INPUT] Shape: {x.shape}")

    # Passer à travers le bloc
    output = block(x)
    print(f"\n[OUTPUT] Shape: {output.shape}")

    # Vérifier que la forme ne change pas
    assert output.shape == x.shape, "Erreur: dimension incorrecte"

    print(f"\n[SUCCESS] Le bloc Transformer fonctionne!")

    # EXPLICATION
    print(f"\n" + "="*50)
    print("FLUX D'INFORMATION:")
    print("="*50)
    print("""
1. INPUT: Embeddings des tokens
   -> LayerNorm
      -> Multi-Head Attention (regarde le contexte)
         -> Dropout
            -> ADD (connexion residuelle)

2. Resultat intermediaire
   -> LayerNorm
      -> Feed-Forward (traite l'info)
         -> Dropout
            -> ADD (connexion residuelle)

3. OUTPUT: Representations enrichies

En empilant plusieurs blocs, le modele apprend
des representations de plus en plus abstraites!
    """)

    return block


if __name__ == "__main__":
    test_transformer_block()
