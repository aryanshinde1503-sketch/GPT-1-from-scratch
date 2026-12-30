# class 
import torch
import torch.nn as nn
import torch.nn.functional as F 
import torch.nn.functional as f


class MHA(nn.Module):
    def __init__(self, n_emb, n_head, block_size, dropout):
        super().__init__()
        assert n_emb % n_head == 0

        self.head_size = n_emb // n_head
        self.n_head = n_head

        self.proj = nn.Linear(n_emb, n_emb, bias = False)

        mask = torch.triu(torch.full((block_size, block_size), float('-inf')), diagonal = 1)
        self.register_buffer("mask", mask)
        
        self.q = nn.Linear(n_emb, n_head * self.head_size, bias = False)
        self.k = nn.Linear(n_emb, n_head * self.head_size, bias = False)
        self.v = nn.Linear(n_emb, n_head * self.head_size, bias = False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        q = self.q(x).view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, self.head_size).transpose(1, 2)
        
        scores = (q @ k.transpose(-1, -2) ) * (self.head_size ** -0.5)
        scores += self.mask[:T, :T]

        weights = F.softmax(scores, dim = -1)
        weights = self.attn_dropout(weights)

        out = weights @ v
        out = out.transpose(1, 2).reshape(B, T, C)
        out = self.proj(out)

        return self.resid_dropout(out)
        
class FeedForward(nn.Module):
    def __init__(self, n_emb, dropout):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_emb, 4 * n_emb),
            nn.GELU(),
            nn.Linear(4*n_emb, n_emb),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_emb, n_head, block_size, dropout):
        super().__init__()
        self.head_size = n_emb//n_head
        
        self.ffwa = FeedForward(n_emb, dropout)
        self.mha = MHA(n_emb, n_head, block_size, dropout)
        self.ln1 = nn.LayerNorm(n_emb)
        self.ln2 = nn.LayerNorm(n_emb)
    
    def forward(self, x):
        x = x + self.mha(self.ln2(x))
        x = x + self.ffwa(self.ln1(x))

        return x



class GPT(nn.Module):
    def __init__(self, block_size, vocab_size, n_emb, n_head, n_layer, dropout):
        super().__init__()
        
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_emb)
        self.positional_emb = nn.Embedding(block_size, n_emb)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[Block(n_emb, n_head, block_size, dropout) for _ in range(n_layer)])

        self.ln_f = nn.LayerNorm(n_emb)
        self.lm_head = nn.Linear(n_emb, vocab_size)

    def forward(self, idx, target = None):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.positional_emb(torch.arange(T, device = idx.device))

        x = tok + pos
        x = self.dropout(x)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if target is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.reshape(B*T, C)
            target = target.reshape(B*T)
            loss = F.cross_entropy(logits, target)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_token):
        for _ in range(max_new_token):
            idx_cond = idx[:, -self.block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim = -1)
            idx_next = torch.multinomial(probs, num_samples = 1)
            idx = torch.cat((idx, idx_next), dim = 1)
        
        return idx