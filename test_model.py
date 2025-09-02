

# test_model.py
import torch
from model import DecoderOnlyTransformer
from tokenizer import CharTokenizer
from data import decimal_to_base
import random

device = "mps" if torch.backends.mps.is_available() else "cpu"

# Load checkpoint
checkpoint = torch.load("transformer_model_v3.pt", map_location=device)
stoi = checkpoint["tokenizer"]

# Rebuild tokenizer from saved stoi
tokenizer = CharTokenizer()       # fixed-character tokenizer
tokenizer.stoi = stoi
tokenizer.itos = {i: ch for ch, i in stoi.items()}
tokenizer.vocab_size = len(stoi)
tokenizer.pad_token_id = stoi["<PAD>"]

# Load model
model = DecoderOnlyTransformer(vocab_size=tokenizer.vocab_size).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()


def generate(model, tokenizer, prompt, max_new_tokens=1):
    """Autoregressive generation for one or more tokens."""
    tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated = tokens.clone()

    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(generated)               # (B, T, V)
            next_token_logits = logits[0, -1, :]    # last token prediction
            next_token_id = torch.argmax(next_token_logits).item()
        generated = torch.cat(
            [generated, torch.tensor([[next_token_id]], device=device)], dim=1
        )

    # decode only the newly generated tokens (exclude prompt)
    generated_tokens = generated[0, len(tokens[0]):].tolist()
    return tokenizer.decode(generated_tokens)


if __name__ == "__main__":
    # Example test
    N = 15
    base = 2
    k = 3

    representation = decimal_to_base(N, base)
    answer = representation[k - 1]

    prompt = f"{N} {base} {k} ->"   # simplified prompt matching training
    output = generate(model, tokenizer, prompt, max_new_tokens=1)

    print("Prompt:      ", prompt)
    print("True Answer: ", answer)
    print("Model Output:", output)
