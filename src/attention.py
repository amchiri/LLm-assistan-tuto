"""
ATTENTION - Le coeur d'un LLM

L'attention permet au modèle de "regarder" différentes parties de la séquence
pour comprendre le contexte.

INTUITION:
"Le chat mange la souris. Il est content."

Pour comprendre "Il", le modèle doit:
1. Regarder tous les mots précédents
2. Calculer lesquels sont importants (chat > souris > mange)
3. Se concentrer sur "chat"

FORMULE MATHÉMATIQUE:
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Où:
- Q = Query (ce qu'on cherche)
- K = Key (où chercher)
- V = Value (ce qu'on récupère)
"""

import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention: Plusieurs mécanismes d'attention en parallèle

    POURQUOI PLUSIEURS TÊTES?
    Chaque tête peut se spécialiser:
    - Tête 1: Relations syntaxiques (sujet-verbe)
    - Tête 2: Relations sémantiques (synonymes)
    - Tête 3: Relations de distance (mots proches)
    ...
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        """
        Args:
            embed_dim: Dimension des embeddings (ex: 512)
            num_heads: Nombre de têtes d'attention (ex: 8)
            dropout: Taux de dropout pour régularisation
        """
        super().__init__()

        assert embed_dim % num_heads == 0, "embed_dim doit être divisible par num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads  # Dimension par tête

        # Projections linéaires pour Q, K, V
        # Au lieu de 3 matrices séparées, on en utilise 1 grande pour efficacité
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)

        # Projection de sortie
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

        # Facteur d'échelle (évite les gradients trop grands)
        self.scale = math.sqrt(self.head_dim)

        print(f"[OK] Multi-Head Attention: {num_heads} tetes, dim={embed_dim}")

    def forward(self, x, mask=None):
        """
        Args:
            x: (batch_size, seq_length, embed_dim)
            mask: Masque causal pour empêcher de voir le futur
                  (None ou Tensor de forme (seq_length, seq_length))

        Returns:
            output: (batch_size, seq_length, embed_dim)
        """
        batch_size, seq_length, embed_dim = x.shape

        # Étape 1: Projeter x en Q, K, V
        # (batch_size, seq_length, 3 * embed_dim)
        qkv = self.qkv_proj(x)

        # Séparer Q, K, V
        # Chacun: (batch_size, seq_length, embed_dim)
        q, k, v = qkv.chunk(3, dim=-1)

        # Étape 2: Diviser en plusieurs têtes
        # Reshape: (batch_size, seq_length, num_heads, head_dim)
        # Transpose: (batch_size, num_heads, seq_length, head_dim)
        q = q.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        # Étape 3: Calculer les scores d'attention
        # Q @ K^T: (batch_size, num_heads, seq_length, seq_length)
        # Chaque élément [i,j] = "combien le token i doit regarder le token j"
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Étape 4: Appliquer le masque causal (si fourni)
        # Empêche de regarder les tokens futurs (pour génération auto-régressive)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Étape 5: Softmax pour obtenir des poids de probabilité
        # Maintenant chaque ligne somme à 1
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Étape 6: Appliquer les poids aux valeurs V
        # (batch_size, num_heads, seq_length, head_dim)
        output = torch.matmul(attn_weights, v)

        # Étape 7: Recombiner les têtes
        # Transpose: (batch_size, seq_length, num_heads, head_dim)
        # Reshape: (batch_size, seq_length, embed_dim)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_length, embed_dim)

        # Étape 8: Projection finale
        output = self.out_proj(output)

        return output


def create_causal_mask(seq_length):
    """
    Crée un masque causal (triangulaire inférieur)

    Empêche chaque position de voir les positions futures

    Exemple pour seq_length=4:
    [[1, 0, 0, 0],   <- Position 0 voit seulement position 0
     [1, 1, 0, 0],   <- Position 1 voit positions 0 et 1
     [1, 1, 1, 0],   <- Position 2 voit positions 0, 1 et 2
     [1, 1, 1, 1]]   <- Position 3 voit tout

    C'est CRUCIAL pour l'entraînement auto-régressif:
    "Le chat _____" -> le modèle ne doit pas voir "mange"
    """
    mask = torch.tril(torch.ones(seq_length, seq_length))
    return mask


def test_attention():
    """
    Test du mécanisme d'attention
    """
    print("="*50)
    print("TEST DE L'ATTENTION")
    print("="*50)

    # Paramètres
    batch_size = 2
    seq_length = 8
    embed_dim = 64
    num_heads = 8

    # Créer le module d'attention
    attention = MultiHeadAttention(embed_dim, num_heads)

    # Créer des données d'exemple
    x = torch.randn(batch_size, seq_length, embed_dim)
    print(f"\n[INPUT] Shape: {x.shape}")
    print(f"  = {batch_size} sequences x {seq_length} tokens x {embed_dim} dim")

    # Créer le masque causal
    mask = create_causal_mask(seq_length)
    print(f"\n[MASQUE CAUSAL]")
    print(mask.int())
    print("  1 = peut voir, 0 = ne peut pas voir (futur)")

    # Appliquer l'attention
    output = attention(x, mask=mask)
    print(f"\n[OUTPUT] Shape: {output.shape}")
    print(f"  Même dimension que l'entrée!")

    # Vérifier que la sortie a la même forme
    assert output.shape == x.shape, "Erreur: dimension de sortie incorrecte"

    print(f"\n[SUCCESS] L'attention fonctionne!")

    # EXPLICATION VISUELLE
    print(f"\n" + "="*50)
    print("COMMENT CA MARCHE:")
    print("="*50)
    print("""
Pour chaque token:
1. QUERY (Q): 'Qu'est-ce que je cherche?'
2. KEY (K): 'Qu'est-ce que j'ai à offrir?'
3. VALUE (V): 'Quelle est mon information?'

Calcul:
- Scores = Q @ K^T (similarité entre tous les tokens)
- Attention = softmax(Scores) (probabilités)
- Output = Attention @ V (combinaison pondérée)

Résultat: Chaque token a maintenant de l'information
          de TOUS les tokens précédents!
    """)

    return attention


if __name__ == "__main__":
    test_attention()
