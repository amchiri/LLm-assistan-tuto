"""
GENERATION - Utiliser le modele entraine pour generer du texte

Apres l'entrainement, on peut:
1. Charger le modele entraine
2. Lui donner un contexte initial
3. Le laisser generer du texte token par token

C'est comme ca que ChatGPT fonctionne!
"""

import torch
import os
from tokenizer import SimpleTokenizer
from model import GPTModel


def load_model(model_path, tokenizer_path, device='cpu'):
    """
    Charge un modele et tokenizer sauvegardes

    Args:
        model_path: Chemin vers le modele .pt
        tokenizer_path: Chemin vers le tokenizer .json
        device: 'cpu' ou 'cuda'

    Returns:
        model, tokenizer
    """
    # Charger le tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.load(tokenizer_path)

    # Creer le modele avec les memes parametres
    model = GPTModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=128,
        num_heads=8,
        num_layers=4,
        ff_dim=512,
        max_seq_length=64
    )

    # Charger les poids entraines
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()  # Mode evaluation (pas d'entrainement)

    print(f"[OK] Modele charge: {model_path}")

    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=100,
    temperature=1.0,
    top_k=None,
    device='cpu'
):
    """
    Genere du texte a partir d'un prompt

    Args:
        model: Modele GPT entraine
        tokenizer: Tokenizer
        prompt: Texte de depart (contexte)
        max_new_tokens: Nombre de tokens a generer
        temperature: Controle l'aleatoire (1.0 = normal, <1 = conservateur, >1 = creatif)
        top_k: Limite aux top-k tokens les plus probables
        device: 'cpu' ou 'cuda'

    Returns:
        generated_text: Texte genere
    """
    # Encoder le prompt
    input_tokens = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_tokens], dtype=torch.long).to(device)

    print(f"\n[PROMPT] '{prompt}'")
    print(f"  Tokens: {input_tokens}")

    # Generer
    with torch.no_grad():  # Pas besoin de gradients pour la generation
        output_tensor = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )

    # Decoder
    output_tokens = output_tensor[0].tolist()
    generated_text = tokenizer.decode(output_tokens)

    return generated_text


def interactive_mode(model, tokenizer, device='cpu'):
    """
    Mode interactif: l'utilisateur entre un prompt et le modele genere
    """
    print(f"\n{'='*50}")
    print("MODE INTERACTIF")
    print(f"{'='*50}")
    print("Entrez un prompt et le modele generera du texte.")
    print("Tapez 'quit' pour quitter.\n")

    while True:
        # Demander le prompt
        prompt = input("\nPrompt: ").strip()

        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Au revoir!")
            break

        if not prompt:
            print("Prompt vide, reessayez.")
            continue

        # Generer
        try:
            generated = generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=50,
                temperature=0.8,
                top_k=10,
                device=device
            )

            print(f"\n[GENERE]")
            print(generated)

        except Exception as e:
            print(f"Erreur: {e}")


def main():
    """
    Script principal de generation
    """
    print("="*50)
    print("GENERATION DE TEXTE AVEC VOTRE LLM")
    print("="*50)

    # Chemins
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, 'models', 'trained_model.pt')
    tokenizer_path = os.path.join(base_dir, 'models', 'tokenizer.json')

    # Verifier que les fichiers existent
    if not os.path.exists(model_path):
        print(f"\nERREUR: Modele non trouve: {model_path}")
        print("Veuillez d'abord entrainer le modele avec train.py")
        return

    if not os.path.exists(tokenizer_path):
        print(f"\nERREUR: Tokenizer non trouve: {tokenizer_path}")
        print("Veuillez d'abord entrainer le modele avec train.py")
        return

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")

    # Charger le modele
    print("\nChargement du modele...")
    model, tokenizer = load_model(model_path, tokenizer_path, device)

    # Tests de generation
    print(f"\n{'='*50}")
    print("TESTS DE GENERATION")
    print(f"{'='*50}")

    test_prompts = [
        "Bonjour",
        "Je suis",
        "Les reseaux",
    ]

    for prompt in test_prompts:
        generated = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=30,
            temperature=0.8,
            top_k=10,
            device=device
        )
        print(f"\n[GENERATION]")
        print(generated)
        print("-" * 50)

    # Mode interactif
    print("\n")
    response = input("Voulez-vous essayer le mode interactif? (o/n): ").strip().lower()
    if response in ['o', 'oui', 'y', 'yes']:
        interactive_mode(model, tokenizer, device)


if __name__ == "__main__":
    main()
