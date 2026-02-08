"""
GPT MODEL - Le modèle de langage complet

Architecture complète d'un modèle type GPT:
1. Token + Positional Embeddings
2. N blocs Transformer empilés
3. Layer Normalization finale
4. Projection vers le vocabulaire

C'est l'architecture qui a permis ChatGPT, GPT-4, etc.
"""

import torch
import torch.nn as nn
from embeddings import Embeddings
from transformer_block import TransformerBlock
from attention import create_causal_mask


class GPTModel(nn.Module):
    """
    Modèle GPT (Generative Pre-trained Transformer)

    Architecture:
    Tokens -> Embeddings -> [Transformer Blocks x N] -> LM Head -> Logits
    """

    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        num_heads=8,
        num_layers=6,
        ff_dim=512,
        max_seq_length=256,
        dropout=0.1
    ):
        """
        Args:
            vocab_size: Taille du vocabulaire
            embed_dim: Dimension des embeddings
            num_heads: Nombre de têtes d'attention
            num_layers: Nombre de blocs Transformer
            ff_dim: Dimension du feed-forward (typiquement 4 * embed_dim)
            max_seq_length: Longueur maximale des séquences
            dropout: Taux de dropout
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_length = max_seq_length

        # 1. Embeddings (tokens + positions)
        self.embeddings = Embeddings(vocab_size, embed_dim, max_seq_length, dropout)

        # 2. Blocs Transformer empilés
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        # 3. Layer Normalization finale
        self.ln_f = nn.LayerNorm(embed_dim)

        # 4. Language Model Head (projection vers vocabulaire)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Initialisation des poids
        self.apply(self._init_weights)

        # Calculer le nombre de paramètres
        n_params = sum(p.numel() for p in self.parameters())
        print(f"\n{'='*50}")
        print(f"[OK] GPT MODEL CREE")
        print(f"{'='*50}")
        print(f"  Vocabulaire: {vocab_size}")
        print(f"  Embedding dim: {embed_dim}")
        print(f"  Nombre de couches: {num_layers}")
        print(f"  Nombre de tetes: {num_heads}")
        print(f"  Parametres totaux: {n_params:,}")
        print(f"{'='*50}\n")

    def _init_weights(self, module):
        """
        Initialisation des poids (important pour l'entraînement)
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Forward pass du modèle

        Args:
            idx: Tokens d'entrée (batch_size, seq_length)
            targets: Tokens cibles pour calculer la loss (optionnel)

        Returns:
            logits: Prédictions (batch_size, seq_length, vocab_size)
            loss: Loss si targets fournis, sinon None
        """
        batch_size, seq_length = idx.shape

        # Vérifier que la séquence n'est pas trop longue
        assert seq_length <= self.max_seq_length, \
            f"Sequence trop longue: {seq_length} > {self.max_seq_length}"

        # 1. Créer le masque causal
        mask = create_causal_mask(seq_length).to(idx.device)

        # 2. Obtenir les embeddings
        x = self.embeddings(idx)  # (batch_size, seq_length, embed_dim)

        # 3. Passer à travers tous les blocs Transformer
        for block in self.transformer_blocks:
            x = block(x, mask)

        # 4. Layer normalization finale
        x = self.ln_f(x)

        # 5. Projection vers le vocabulaire
        logits = self.lm_head(x)  # (batch_size, seq_length, vocab_size)

        # 6. Calculer la loss si targets fournis
        loss = None
        if targets is not None:
            # Reshape pour CrossEntropyLoss
            # (batch_size * seq_length, vocab_size)
            logits_flat = logits.view(-1, self.vocab_size)
            targets_flat = targets.view(-1)

            # Cross-entropy loss
            loss = nn.functional.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Génère du texte token par token

        Args:
            idx: Contexte initial (batch_size, seq_length)
            max_new_tokens: Nombre de tokens à générer
            temperature: Contrôle l'aléatoire (1.0 = normal, <1 = conservateur, >1 = créatif)
            top_k: Si fourni, échantillonne seulement parmi les top-k tokens

        Returns:
            idx: Séquence générée (batch_size, seq_length + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Tronquer si trop long
            idx_cond = idx if idx.size(1) <= self.max_seq_length else idx[:, -self.max_seq_length:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Prendre les logits du dernier token
            logits = logits[:, -1, :]  # (batch_size, vocab_size)

            # Appliquer la température
            logits = logits / temperature

            # Optionnel: Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            # Softmax pour obtenir des probabilités
            probs = nn.functional.softmax(logits, dim=-1)

            # Échantillonner le prochain token
            idx_next = torch.multinomial(probs, num_samples=1)

            # Ajouter à la séquence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def test_model():
    """
    Test du modèle complet
    """
    print("="*50)
    print("TEST DU MODELE GPT COMPLET")
    print("="*50)

    # Paramètres (petit modèle pour test)
    vocab_size = 100
    embed_dim = 128
    num_heads = 8
    num_layers = 4
    ff_dim = 512
    max_seq_length = 64

    # Créer le modèle
    model = GPTModel(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ff_dim=ff_dim,
        max_seq_length=max_seq_length
    )

    # Données d'exemple
    batch_size = 2
    seq_length = 10
    idx = torch.randint(0, vocab_size, (batch_size, seq_length))

    print(f"[INPUT] Tokens shape: {idx.shape}")
    print(f"  Exemple: {idx[0].tolist()}")

    # Forward pass
    logits, _ = model(idx)
    print(f"\n[OUTPUT] Logits shape: {logits.shape}")
    print(f"  = {batch_size} sequences x {seq_length} tokens x {vocab_size} vocab")

    # Test de génération
    print(f"\n[TEST GENERATION]")
    print(f"  Contexte: {idx[0, :3].tolist()}")

    generated = model.generate(idx[:1, :3], max_new_tokens=7)
    print(f"  Genere: {generated[0].tolist()}")
    print(f"  ({len(generated[0])} tokens au total)")

    print(f"\n[SUCCESS] Le modele GPT fonctionne completement!")

    return model


if __name__ == "__main__":
    test_model()
