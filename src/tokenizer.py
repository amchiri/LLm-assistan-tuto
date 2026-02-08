"""
TOKENIZER - Le pont entre le texte humain et les nombres machine

Un tokenizer fait 2 choses:
1. ENCODER: Texte -> Nombres (tokens)
2. DECODER: Nombres (tokens) -> Texte

Exemple:
"Bonjour" -> [42, 127, 88] -> "Bonjour"
"""

class SimpleTokenizer:
    """
    Tokenizer au niveau caractère (character-level)
    Chaque caractère devient un nombre unique

    C'est simple mais limité. Les LLM modernes utilisent
    des tokenizers plus sophistiqués (BPE, WordPiece)
    """

    def __init__(self):
        # vocab = dictionnaire de tous les caractères possibles
        self.vocab = {}  # {'a': 0, 'b': 1, ...}
        self.inverse_vocab = {}  # {0: 'a', 1: 'b', ...}
        self.vocab_size = 0

    def build_vocab(self, text):
        """
        Construit le vocabulaire à partir d'un texte

        Args:
            text (str): Le texte d'entraînement

        Exemple:
            Si text = "hello", alors:
            vocab = {'h': 0, 'e': 1, 'l': 2, 'o': 3}
        """
        # Trouver tous les caractères uniques
        unique_chars = sorted(set(text))

        # Tokens spéciaux
        self.vocab['<PAD>'] = 0  # PAD = remplissage pour séquences courtes
        self.vocab['<UNK>'] = 1  # UNK = caractère inconnu
        self.vocab['<BOS>'] = 2  # BOS = début de séquence
        self.vocab['<EOS>'] = 3  # EOS = fin de séquence

        # Assigner un numéro à chaque caractère
        for idx, char in enumerate(unique_chars, start=4):
            self.vocab[char] = idx

        # Créer le dictionnaire inverse (nombre -> caractère)
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)

        print(f"[OK] Vocabulaire cree: {self.vocab_size} tokens")
        print(f"  Exemple: '{unique_chars[0]}' -> {self.vocab[unique_chars[0]]}")

    def encode(self, text):
        """
        Convertit du texte en liste de nombres (tokens)

        Args:
            text (str): Le texte à encoder

        Returns:
            list: Liste de tokens (nombres)

        Exemple:
            "hi" -> [h_id, i_id] -> [104, 105]
        """
        tokens = []
        for char in text:
            # Si le caractère existe dans notre vocab, on prend son ID
            # Sinon, on utilise <UNK> (unknown)
            token = self.vocab.get(char, self.vocab['<UNK>'])
            tokens.append(token)
        return tokens

    def decode(self, tokens):
        """
        Convertit une liste de tokens en texte

        Args:
            tokens (list): Liste de nombres

        Returns:
            str: Le texte décodé

        Exemple:
            [104, 105] -> ['h', 'i'] -> "hi"
        """
        chars = []
        for token in tokens:
            # Récupérer le caractère correspondant au token
            char = self.inverse_vocab.get(token, '<UNK>')
            # Ignorer les tokens spéciaux lors du décodage
            if char not in ['<PAD>', '<UNK>', '<BOS>', '<EOS>']:
                chars.append(char)
        return ''.join(chars)

    def save(self, filepath):
        """Sauvegarder le vocabulaire"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab': self.vocab,
                'inverse_vocab': {str(k): v for k, v in self.inverse_vocab.items()},
                'vocab_size': self.vocab_size
            }, f, ensure_ascii=False, indent=2)
        print(f"[OK] Tokenizer sauvegarde: {filepath}")

    def load(self, filepath):
        """Charger un vocabulaire sauvegardé"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.vocab = data['vocab']
        self.inverse_vocab = {int(k): v for k, v in data['inverse_vocab'].items()}
        self.vocab_size = data['vocab_size']
        print(f"[OK] Tokenizer charge: {filepath}")


def test_tokenizer():
    """
    Fonction de test pour comprendre comment ça marche
    """
    print("="*50)
    print("TEST DU TOKENIZER")
    print("="*50)

    # Texte d'exemple
    text = "Bonjour le monde! Comment allez-vous?"

    # Créer et entraîner le tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(text)

    print(f"\n[TEXTE ORIGINAL] '{text}'")

    # Encoder
    tokens = tokenizer.encode(text)
    print(f"\n[TOKENS] Nombres: {tokens[:10]}... (premiers 10)")

    # Décoder
    decoded = tokenizer.decode(tokens)
    print(f"\n[TEXTE DECODE] '{decoded}'")

    # Vérification
    assert text == decoded, "Erreur: le texte decode ne correspond pas!"
    print(f"\n[SUCCESS] Encodage et decodage fonctionnent!")

    return tokenizer


if __name__ == "__main__":
    # Lancer le test si on exécute ce fichier directement
    test_tokenizer()
