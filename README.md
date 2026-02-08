# LLM de A a Z - Votre Premier Modele de Langage

Ce projet vous apprend a construire un LLM (Large Language Model) complet de zero en Python avec PyTorch.

## Structure du Projet

```
LLm assistan/
├── src/
│   ├── tokenizer.py          # Convertit texte en nombres
│   ├── embeddings.py         # Transforme tokens en vecteurs
│   ├── attention.py          # Mecanisme d'attention
│   ├── transformer_block.py  # Bloc Transformer complet
│   ├── model.py              # Modele GPT complet
│   ├── dataset.py            # Preparation des donnees
│   ├── train.py              # Script d'entrainement
│   └── generate.py           # Generation de texte
├── data/
│   └── sample_text.txt       # Donnees d'entrainement
├── models/
│   ├── trained_model.pt      # Modele entraine (apres train.py)
│   └── tokenizer.json        # Tokenizer sauvegarde
└── requirements.txt          # Dependencies Python
```

## Installation

1. **Installer les dependances:**
```bash
pip install -r requirements.txt
```

## Utilisation

### Etape 1: Tester les Composants

Testez chaque composant individuellement pour comprendre:

```bash
# Tester le tokenizer
python src/tokenizer.py

# Tester les embeddings
python src/embeddings.py

# Tester l'attention
python src/attention.py

# Tester le bloc Transformer
python src/transformer_block.py

# Tester le modele complet
python src/model.py

# Tester le dataset
python src/dataset.py
```

### Etape 2: Entrainer le Modele

```bash
python src/train.py
```

Cela va:
- Charger les donnees
- Creer le tokenizer
- Creer le modele
- Entrainer pendant 20 epochs
- Sauvegarder le modele et le tokenizer

### Etape 3: Generer du Texte

```bash
python src/generate.py
```

Cela va:
- Charger le modele entraine
- Faire des tests de generation
- Proposer un mode interactif

## Comment ca Marche?

### 1. Tokenizer
Convertit le texte en nombres que l'ordinateur peut comprendre.
```
"Bonjour" -> [8, 17, 16, 13, 17, 21, 18]
```

### 2. Embeddings
Transforme chaque nombre en un vecteur dense qui capture le sens.
```
Token 8 -> [0.23, -0.11, 0.87, ...]  (vecteur de 128 dimensions)
```

### 3. Positional Encoding
Ajoute l'information de position pour que le modele sache l'ordre des mots.

### 4. Multi-Head Attention
Permet au modele de "regarder" differentes parties de la sequence pour comprendre le contexte.

### 5. Transformer Blocks
Combine attention + feed-forward + normalisation pour traiter l'information.

### 6. LM Head
Projette les representations finales vers le vocabulaire pour predire le prochain token.

## Architecture du Modele

```
Input Tokens
    |
    v
Token Embeddings + Positional Encoding
    |
    v
Transformer Block 1
    |
    v
Transformer Block 2
    |
    v
Transformer Block 3
    |
    v
Transformer Block 4
    |
    v
Layer Normalization
    |
    v
LM Head (projection vers vocabulaire)
    |
    v
Output Logits (predictions)
```

## Parametres du Modele

- **Vocabulaire:** ~41 tokens (characters)
- **Embedding Dimension:** 128
- **Nombre de Couches:** 4
- **Nombre de Tetes:** 8
- **Feed-Forward Dimension:** 512
- **Longueur Max:** 64 tokens
- **Parametres Totaux:** ~820,000

## Concepts Cles

### Next Token Prediction
Le modele apprend a predire le prochain token:
```
Input:  "Bonjour le mon"
Output: "d"  (pour completer "monde")
```

### Causal Masking
Le modele ne peut voir que les tokens precedents, pas les futurs:
```
Position 0: peut voir position 0
Position 1: peut voir positions 0, 1
Position 2: peut voir positions 0, 1, 2
...
```

### Auto-Regressive Generation
Pour generer du texte:
1. Commencer avec un prompt
2. Predire le prochain token
3. Ajouter ce token au prompt
4. Repeter jusqu'a avoir le nombre de tokens desire

## Ameliorations Possibles

1. **Plus de donnees:** Entrainer sur un corpus plus large
2. **Modele plus grand:** Augmenter embed_dim, num_layers, num_heads
3. **Meilleur tokenizer:** Utiliser BPE (Byte-Pair Encoding) au lieu de character-level
4. **Learning rate scheduling:** Ajuster le taux d'apprentissage pendant l'entrainement
5. **Regularisation:** Ajouter weight decay, dropout plus eleve
6. **GPU:** Utiliser un GPU pour accelerer l'entrainement

## Comparaison avec GPT-3

| Parametre | Notre Modele | GPT-3 |
|-----------|-------------|-------|
| Parametres | 820K | 175 Milliards |
| Couches | 4 | 96 |
| Embed Dim | 128 | 12,288 |
| Tetes | 8 | 96 |
| Contexte | 64 tokens | 2048 tokens |

Notre modele est un "mini-GPT" educatif. Le concept est identique, mais GPT-3 est 200,000x plus grand!

## Ressources pour Aller Plus Loin

1. **Paper "Attention is All You Need"** - L'article original sur les Transformers
2. **Andrej Karpathy's minGPT** - Implementation minimaliste de GPT
3. **Hugging Face Transformers** - Bibliotheque avec des modeles pre-entraines
4. **Fast.ai** - Cours gratuits sur le Deep Learning

## Troubleshooting

### Le modele ne genere que du charabia
- Normal si pas assez entraine ou pas assez de donnees
- Augmenter num_epochs dans train.py
- Utiliser plus de donnees d'entrainement

### Out of Memory
- Reduire batch_size dans train.py
- Reduire embed_dim ou num_layers
- Utiliser un GPU avec plus de memoire

### Loss ne diminue pas
- Verifier que les donnees sont correctes
- Essayer un learning_rate different (plus petit ou plus grand)
- Verifier qu'il n'y a pas de bugs dans le code

## Licence

Ce projet est educatif et open source. Utilisez-le pour apprendre!

## Auteur

Cree comme projet educatif pour comprendre les LLM de A a Z.
