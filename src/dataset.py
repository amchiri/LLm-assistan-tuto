"""
DATASET - Préparer les données pour l'entraînement

Un LLM apprend en prédisant le prochain token.

Exemple:
Texte: "Bonjour le monde"
Input:  [B, o, n, j, o, u, r,  , l, e]
Target: [o, n, j, o, u, r,  , l, e,  , m]
         ^ Chaque token prédit le suivant

C'est appelé "Next Token Prediction" ou "Causal Language Modeling"
"""

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    Dataset pour l'entraînement d'un LLM

    Prend un texte, le tokenize, et crée des paires (input, target)
    pour l'entraînement auto-régressif.
    """

    def __init__(self, text, tokenizer, max_seq_length):
        """
        Args:
            text: Texte d'entraînement (string)
            tokenizer: Tokenizer pour encoder le texte
            max_seq_length: Longueur maximale des séquences
        """
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        # Encoder tout le texte
        self.tokens = tokenizer.encode(text)
        print(f"[OK] Dataset cree: {len(self.tokens)} tokens au total")

    def __len__(self):
        """
        Nombre d'exemples d'entraînement

        On peut créer (len(tokens) - max_seq_length) séquences
        """
        return max(0, len(self.tokens) - self.max_seq_length)

    def __getitem__(self, idx):
        """
        Récupère un exemple d'entraînement

        Args:
            idx: Index de l'exemple

        Returns:
            x: Séquence d'input (max_seq_length tokens)
            y: Séquence de target (max_seq_length tokens, décalée de 1)
        """
        # Extraire une séquence de max_seq_length + 1 tokens
        chunk = self.tokens[idx : idx + self.max_seq_length + 1]

        # Input: tous sauf le dernier
        x = torch.tensor(chunk[:-1], dtype=torch.long)

        # Target: tous sauf le premier (décalé de 1)
        y = torch.tensor(chunk[1:], dtype=torch.long)

        return x, y


def create_sample_data():
    """
    Crée un fichier de données d'exemple pour l'entraînement
    """
    # Texte d'exemple (vous pouvez utiliser n'importe quel texte)
    sample_text = """Bonjour! Je suis un modele de langage.
J'apprends a predire le prochain mot dans une phrase.
Plus j'ai de donnees, mieux je performe.
L'apprentissage automatique est fascinant.
Les reseaux de neurones peuvent apprendre des patterns complexes.
La tokenisation transforme le texte en nombres.
Les embeddings capturent le sens des mots.
L'attention permet de comprendre le contexte.
Les transformers sont l'architecture dominante pour les LLM.
GPT signifie Generative Pre-trained Transformer.
"""

    # Sauvegarder dans un fichier
    import os
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)

    filepath = os.path.join(data_dir, 'sample_text.txt')
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(sample_text)

    print(f"[OK] Fichier de donnees cree: {filepath}")
    print(f"  Taille: {len(sample_text)} caracteres")

    return filepath, sample_text


def test_dataset():
    """
    Test du dataset
    """
    print("="*50)
    print("TEST DU DATASET")
    print("="*50)

    # Créer des données d'exemple
    filepath, sample_text = create_sample_data()

    # Créer et entraîner le tokenizer
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from tokenizer import SimpleTokenizer

    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(sample_text)

    # Créer le dataset
    max_seq_length = 32
    dataset = TextDataset(sample_text, tokenizer, max_seq_length)

    print(f"\n[DATASET INFO]")
    print(f"  Nombre d'exemples: {len(dataset)}")
    print(f"  Longueur sequence: {max_seq_length}")

    # Récupérer un exemple
    x, y = dataset[0]
    print(f"\n[EXEMPLE D'ENTRAINEMENT]")
    print(f"  Input shape: {x.shape}")
    print(f"  Target shape: {y.shape}")

    # Décoder pour montrer
    input_text = tokenizer.decode(x.tolist())
    target_text = tokenizer.decode(y.tolist())

    print(f"\n  Input text:  '{input_text}'")
    print(f"  Target text: '{target_text}'")
    print(f"\n  Note: Target est Input decale de 1 position!")

    # Montrer quelques paires token par token
    print(f"\n[PREDICTIONS ATTENDUES]")
    for i in range(min(10, len(x))):
        input_char = tokenizer.decode([x[i].item()])
        target_char = tokenizer.decode([y[i].item()])
        print(f"  Voir '{input_char}' -> Predire '{target_char}'")

    print(f"\n[SUCCESS] Le dataset fonctionne!")

    return dataset, tokenizer


if __name__ == "__main__":
    test_dataset()
