# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_dim),
            nn.ReLU(),
            nn.Linear(ff_hidden_dim, embed_dim),
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        attn_out, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = self.ln1(x + self.dropout(attn_out))
        ff_out = self.ff(x)
        x = self.ln2(x + self.dropout(ff_out))
        return x

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_heads=4, ff_hidden_dim=512, num_layers=4, max_len=128):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.layers = nn.ModuleList([
            DecoderBlock(embed_dim, num_heads, ff_hidden_dim) for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape  # B IS BATCH SIZE AND T IS SEQUENCE LENGTH OF THE INPUT TOKENIZED SEQ (IDX)
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0).expand(B, T)

        x = self.embed_tokens(idx) + self.pos_embedding(pos)

        attn_mask = torch.triu(torch.ones(T, T, device=idx.device), diagonal=1)
        attn_mask = attn_mask.masked_fill(attn_mask == 1, float('-inf')) # MASKS FUTURE WORDS BY BLOCKING ATTENTION (softmax x+-inf=0)

        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits
