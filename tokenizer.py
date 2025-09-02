# tokenizer.py


# tokenizer.py
class CharTokenizer:
    def __init__(self):
        # minimal characters
        chars = "0123456789ABCDEF->Nbasek "
        self.pad_token = "<PAD>"
        self.chars = [self.pad_token] + list(chars)

        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

        self.vocab_size = len(self.chars)
        self.pad_token_id = self.stoi[self.pad_token]

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join([self.itos[i] for i in ids if i in self.itos])
