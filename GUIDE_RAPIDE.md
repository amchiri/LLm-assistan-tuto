# Guide Rapide - Utiliser Votre LLM

## Structure du Projet

```
LLm assistan/
│
├── src/                      # Code source
│   ├── tokenizer.py         # Convertit texte <-> nombres
│   ├── embeddings.py        # Token + position embeddings
│   ├── attention.py         # Mecanisme d'attention
│   ├── transformer_block.py # Bloc Transformer complet
│   ├── model.py             # Modele GPT complet
│   ├── dataset.py           # Preparation des donnees
│   ├── train.py             # Script d'entrainement
│   └── generate.py          # Generation de texte
│
├── data/
│   └── sample_text.txt      # Donnees d'entrainement
│
├── models/
│   ├── trained_model.pt     # Modele entraine (803K parametres)
│   └── tokenizer.json       # Vocabulaire
│
├── requirements.txt         # Dependencies Python
├── README.md               # Documentation complete
├── APPRENTISSAGE.md        # Ce que vous avez appris
└── GUIDE_RAPIDE.md         # Ce fichier
```

## Demarrage Rapide

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Tester les Composants

```bash
# Tester chaque composant individuellement
python src/tokenizer.py
python src/embeddings.py
python src/attention.py
python src/transformer_block.py
python src/model.py
python src/dataset.py
```

### 3. Entrainer le Modele

```bash
python src/train.py
```

**Duree:** ~2-3 minutes sur CPU
**Resultat:** Loss passe de 3.08 a 0.24

### 4. Generer du Texte

```bash
python src/generate.py
```

## Utilisation Avancee

### Modifier les Hyperparametres

Editez [train.py](src/train.py):

```python
# Taille du modele
EMBED_DIM = 128        # Dimension des embeddings
NUM_HEADS = 8          # Nombre de tetes d'attention
NUM_LAYERS = 4         # Nombre de blocs Transformer
FF_DIM = 512          # Dimension feed-forward

# Entrainement
BATCH_SIZE = 16        # Taille des batches
NUM_EPOCHS = 20        # Nombre d'epochs
LEARNING_RATE = 1e-3   # Taux d'apprentissage
MAX_SEQ_LENGTH = 64    # Longueur max des sequences
```

### Utiliser vos Propres Donnees

1. Remplacez [data/sample_text.txt](data/sample_text.txt) avec votre texte
2. Lancez `python src/train.py`
3. Le modele apprendra votre style!

### Ajuster la Generation

Editez [generate.py](src/generate.py):

```python
generated = generate_text(
    model,
    tokenizer,
    prompt="Votre prompt",
    max_new_tokens=50,     # Nombre de tokens a generer
    temperature=0.8,       # 0.5=conservateur, 1.5=creatif
    top_k=10,             # Limite aux top-k tokens
    device=device
)
```

## Architecture du Modele

### Vue d'ensemble

```
Input: "Je suis un"
  |
  v
[TOKENIZATION]
  "Je" -> 13
  " " -> 5
  "suis" -> [36, 38, 26, 36]
  " " -> 5
  "un" -> [38, 31]
  |
  v
[EMBEDDINGS]
  Chaque token -> vecteur de 128 dimensions
  + Positional encoding (position dans la phrase)
  |
  v
[TRANSFORMER BLOCK 1]
  ├─ Multi-Head Attention (8 tetes)
  │  └─ Regarde le contexte
  └─ Feed-Forward Network
     └─ Traite l'information
  |
  v
[TRANSFORMER BLOCK 2]
  ├─ Attention
  └─ Feed-Forward
  |
  v
[TRANSFORMER BLOCK 3]
  ├─ Attention
  └─ Feed-Forward
  |
  v
[TRANSFORMER BLOCK 4]
  ├─ Attention
  └─ Feed-Forward
  |
  v
[LAYER NORMALIZATION]
  |
  v
[LM HEAD]
  Projection vers vocabulaire (41 tokens)
  |
  v
[PREDICTIONS]
  Pour chaque position, probabilites de chaque token
  |
  v
Output: Token le plus probable = "modele"
```

### Details des Composants

#### 1. Tokenizer
- **Type:** Character-level
- **Vocabulaire:** 41 tokens
- **Tokens speciaux:** `<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`

#### 2. Embeddings
- **Token Embedding:** 41 x 128 matrice
- **Positional Encoding:** Formules sin/cos
- **Output:** Vecteurs de 128 dimensions avec position

#### 3. Multi-Head Attention (x4 dans le modele)
- **Tetes:** 8
- **Dimension par tete:** 16 (128 / 8)
- **Masque:** Causal (ne voit pas le futur)
- **Fonction:** Comprendre le contexte

#### 4. Feed-Forward Network (x4 dans le modele)
- **Architecture:** Linear(128, 512) -> ReLU -> Linear(512, 128)
- **Expansion:** 4x
- **Fonction:** Traiter l'information

#### 5. Layer Normalization
- **Emplacement:** Avant chaque sous-couche
- **Fonction:** Stabiliser l'entrainement

#### 6. LM Head
- **Architecture:** Linear(128, 41)
- **Fonction:** Predire le prochain token

## Metriques

### Votre Modele

| Metrique | Valeur |
|----------|--------|
| Parametres totaux | 803,840 |
| Vocabulaire | 41 tokens |
| Contexte max | 64 tokens |
| Couches | 4 |
| Tetes d'attention | 8 |
| Embed dimension | 128 |

### Entrainement

| Epoch | Loss |
|-------|------|
| 1 | 3.0770 |
| 5 | 2.4160 |
| 10 | 1.1873 |
| 15 | 0.4238 |
| 20 | 0.2412 |

**Amelioration:** 92.2% reduction!

## Exemples de Generation

### Exemple 1
```
Prompt: "Bonjour"
Genere: "Bonjourme Je per,ns automatique est f"
```
*Note: Avec plus de donnees, la qualite s'ameliore!*

### Exemple 2
```
Prompt: "Je suis"
Genere: "Je suis un modele de langage. J'appre"
```
*Tres coherent!*

### Exemple 3
```
Prompt: "Les reseaux"
Genere: "Les reseaux de neurones peuvent apprendre"
```
*Parfait! Memorise du texte d'entrainement.*

## Troubleshooting

### Le modele genere du charabia
- **Solution:** Entrainer plus longtemps (augmenter NUM_EPOCHS)
- **Solution:** Utiliser plus de donnees
- **Solution:** Reduire la temperature (ex: 0.5)

### Out of Memory
- **Solution:** Reduire BATCH_SIZE (ex: 8)
- **Solution:** Reduire MAX_SEQ_LENGTH (ex: 32)
- **Solution:** Reduire EMBED_DIM (ex: 64)

### Loss ne diminue pas
- **Solution:** Verifier les donnees
- **Solution:** Changer LEARNING_RATE (essayer 3e-4 ou 3e-3)
- **Solution:** Augmenter NUM_LAYERS

### Generation trop repetitive
- **Solution:** Augmenter temperature (ex: 1.2)
- **Solution:** Augmenter top_k (ex: 20)
- **Solution:** Utiliser nucleus sampling (top_p)

## Commandes Utiles

### Voir les logs d'entrainement
```bash
python src/train.py 2>&1 | tee training.log
```

### Generer avec parametres personnalises
```python
# Editer generate.py
temperature=0.5   # Plus conservateur
top_k=5          # Top 5 seulement
max_new_tokens=100  # Texte plus long
```

### Sauvegarder plusieurs versions
```python
# Dans train.py
model_path = f'models/model_epoch_{epoch}.pt'
trainer.save_model(model_path)
```

## Prochaines Etapes

### Niveau 1 - Ameliorer
1. Ajouter plus de textes d'entrainement
2. Entrainer plus longtemps (50+ epochs)
3. Experimenter avec temperature et top_k

### Niveau 2 - Experimenter
1. Implementer BPE tokenization
2. Ajouter beam search
3. Fine-tuner sur une tache specifique

### Niveau 3 - Avance
1. Implementer GPT-2 architecture
2. Pre-training + Fine-tuning
3. RLHF (Reinforcement Learning from Human Feedback)

## Resources

### Documentation
- [README.md](README.md) - Documentation complete
- [APPRENTISSAGE.md](APPRENTISSAGE.md) - Explications detaillees

### Code Source
- [src/tokenizer.py](src/tokenizer.py) - Tokenization
- [src/model.py](src/model.py) - Modele GPT
- [src/train.py](src/train.py) - Entrainement
- [src/generate.py](src/generate.py) - Generation

### Papers
1. "Attention is All You Need" - Transformers
2. "Language Models are Few-Shot Learners" - GPT-3
3. "Training language models to follow instructions" - ChatGPT

## Support

Pour des questions ou ameliorations:
1. Lisez [APPRENTISSAGE.md](APPRENTISSAGE.md) pour les explications
2. Consultez [README.md](README.md) pour la documentation
3. Experimentez avec les hyperparametres

---

**Bon apprentissage!** 🚀
