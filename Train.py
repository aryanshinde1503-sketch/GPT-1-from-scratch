import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as f
from datasets import load_dataset
from Tokenizer import get_train, get_vocab, encode
from Model import GPT

from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

block_size = 256
batch_size = 16
vocab_size = 5000
n_emb = 384
n_head = 6
head_size = 64
n_layer = 6
dropout = 0.1

model = GPT(block_size, vocab_size, n_emb, n_head, n_layer, dropout).to(device)

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size-1, (batch_size, ))
    xb = torch.stack([data[i:i+block_size] for i in ix])
    yb = torch.stack([data[i+1:i+block_size+1] for i in ix])
    xb, yb = xb.to(device), yb.to(device)

    return xb, yb

train_text = "\n".join(ds["train"]["text"][:5000])
val_text   = "\n".join(ds["validation"]["text"][:5000])

corpus = [list(train_text)]
merges = get_train(corpus, num_merges=500)
stoi, itos = get_vocab(corpus, merges)

val_text_clean = "".join(ch for ch in val_text if ch in stoi)

train_data = torch.tensor(encode(train_text, merges, stoi), dtype=torch.long)
val_data   = torch.tensor(encode(val_text_clean, merges, stoi), dtype=torch.long)

print(f"Vocab size: {len(stoi)} | Train tokens: {len(train_data)} | Val tokens: {len(val_data)}")

optim = torch.optim.AdamW(model.parameters(), lr = 3e-4, weight_decay = 0.1)

model.train()

for i in range(200):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    # optimizer.zero_grad(set_to_none= True)
    optim.zero_grad(set_to_none= True)
    loss.backward()
    # optimizer.step()
    optim.step()
    # print(loss.item())
    if i % 50 == 0:
        print(f"At {i} loss is {loss.item():.4f}")
    
loss.item()

@torch.no_grad()
def estimate_loss(eval_iters=50):
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

print(estimate_loss())


# ... after training finishes ...
torch.save({
    "model_state": model.state_dict(),
    "config": {
        "block_size": block_size, "vocab_size": len(stoi),
        "n_emb": n_emb, "n_head": n_head, "n_layer": n_layer, "dropout": dropout
    },
    "stoi": stoi,
    "itos": itos,
    "merges": merges,
}, "gpt1_checkpoint.pt")