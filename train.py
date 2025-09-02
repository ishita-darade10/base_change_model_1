
# train.py
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR


from data import build_dataset
from tokenizer import CharTokenizer
from model import DecoderOnlyTransformer
from utils import collate_batch

# Dataset wrapper
class BaseConversionDataset(Dataset):
    def __init__(self, num_samples=50000, max_n=100000):
        self.data = build_dataset(num_samples, max_n)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def train_model():
    # Hyperparameters
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    batch_size = 32
    epochs = 10
    #lr = 5e-5
    lr=1e-4

    # Dataset
    dataset = BaseConversionDataset()
    #all_texts = [x for inp, tgt in dataset.data for x in (inp, tgt)]
    tokenizer = CharTokenizer()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            collate_fn=lambda b: collate_batch(b, tokenizer, device))

    # Model
    model = DecoderOnlyTransformer(vocab_size=tokenizer.vocab_size).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs) 





    for epoch in range(epochs):
        total_loss = 0
        for X, Y in dataloader:
            logits = model(X)  # (B, T, vocab)

            # Take prediction from the last token only
            logits_last = logits[:, -1, :]   # (B, V)

            # Targets are 1-character sequences → take first element
            targets = Y.squeeze(-1)          # shape (B,)

            # Compute loss
            loss = criterion(logits_last, targets)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")
        scheduler.step()



    # Save model
    #torch.save({
    #    "model": model.state_dict(),
    #    "tokenizer": tokenizer.stoi
    #}, "transformer_model.pt")
    #print("✅ Model saved as transformer_model.pt")
    torch.save({
    "model": model.state_dict(),
    "tokenizer": tokenizer.stoi
    }, f"transformer_model_v3.pt")

if __name__ == "__main__":
    train_model()
