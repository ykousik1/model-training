import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PentestConfig:
    def __init__(self, vocab_size=32000, n_embd=768, n_head=12, n_layer=12, 
                 block_size=512, dropout=0.1):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout = dropout

def precompute_rope_freqs(dim, max_seq_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cos(freqs)
    freqs_sin = torch.sin(freqs)
    return freqs_cos, freqs_sin

def apply_rope(x, freqs_cos, freqs_sin):
    # x shape: (batch, seq_len, n_head, head_dim)
    # freqs shape: (seq_len, head_dim // 2)
    # Reshape freqs for broadcasting: (1, seq_len, 1, head_dim // 2)
    freqs_cos = freqs_cos.unsqueeze(0).unsqueeze(2)
    freqs_sin = freqs_sin.unsqueeze(0).unsqueeze(2)
    
    # Split x into two halves for complex rotation
    x1, x2 = x[..., 0::2], x[..., 1::2]
    # Rotate
    rx1 = x1 * freqs_cos - x2 * freqs_sin
    rx2 = x1 * freqs_sin + x2 * freqs_cos
    # Recombine
    out = torch.stack([rx1, rx2], dim=-1).flatten(-2)
    return out

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, dim)
        self.w3 = nn.Linear(dim, hidden_dim)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, freqs_cos, freqs_sin):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        # Apply RoPE
        q = apply_rope(q, freqs_cos[:T], freqs_sin[:T])
        k = apply_rope(k, freqs_cos[:T], freqs_sin[:T])

        q = q.transpose(1, 2) # (B, nh, T, hs)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        y = att @ v # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        return self.c_proj(y)

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.RMSNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config.n_embd, 4 * config.n_embd)

    def forward(self, x, freqs_cos, freqs_sin):
        x = x + self.attn(self.ln1(x), freqs_cos, freqs_sin)
        x = x + self.mlp(self.ln2(x))
        return x

class PentestLL(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            ln_f = nn.RMSNorm(config.n_embd, eps=1e-5),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # RoPE Precomputation
        cos, sin = precompute_rope_freqs(config.n_embd // config.n_head, config.block_size)
        self.register_buffer("freqs_cos", cos)
        self.register_buffer("freqs_sin", sin)

        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # Xavier/Kaiming initialization for stability
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * self.config.n_layer))
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.inference_mode()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Simple generation method directly in the model for speed
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is {self.config.block_size}"
        
        x = self.transformer.wte(idx)
        for block in self.transformer.h:
            x = block(x, self.freqs_cos, self.freqs_sin)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def get_parameter_count(self):
        return sum(p.numel() for p in self.parameters())

if __name__ == "__main__":
    config = PentestConfig()
    model = PentestLL(config)
    print(f"PentestLL Parameters: {model.get_parameter_count() / 1e6:.2f}M")
    
    # Simple forward pass test
    dummy_input = torch.randint(0, config.vocab_size, (1, 32))
    logits, _ = model(dummy_input)
    print(f"Forward pass successful. Output logits shape: {logits.shape}")
