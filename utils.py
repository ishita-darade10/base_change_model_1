# utils.py
import torch

def collate_batch(batch, tokenizer, device):
    if len(batch) == 0:
        raise ValueError("Empty batch received in collate_fn")

    inputs, targets = zip(*batch)

    # Encode, guarantee at least PAD for empty cases
    enc_inputs = [tokenizer.encode(x) if len(x) > 0 else [tokenizer.pad_token_id] for x in inputs]
    enc_targets = [tokenizer.encode(y) if len(y) > 0 else [tokenizer.pad_token_id] for y in targets]

    # Find max lengths
    max_len_inp = max(len(x) for x in enc_inputs)
    max_len_tgt = max(len(y) for y in enc_targets)

    # Pad sequences
    padded_inputs = [x + [tokenizer.pad_token_id] * (max_len_inp - len(x)) for x in enc_inputs]
    padded_targets = [y + [tokenizer.pad_token_id] * (max_len_tgt - len(y)) for y in enc_targets]

    # Convert to tensors
    inputs_tensor = torch.tensor(padded_inputs, dtype=torch.long, device=device)
    targets_tensor = torch.tensor(padded_targets, dtype=torch.long, device=device)

    # Safety check: if still empty, throw error
    if targets_tensor.numel() == 0:
        raise ValueError("Target tensor ended up empty — check your dataset!")

    return inputs_tensor, targets_tensor
