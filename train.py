import os
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import PentestLL, PentestConfig
import time
import math

# FORCE PTX JIT FOR NEW ARCHITECTURES (RTX 5050 / sm_120)
os.environ["CUDA_MODULE_LOADING"] = "EAGER"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

class PentestDataset(Dataset):
    def __init__(self, corpus_path, tokenizer_path, block_size=512):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()
        print("Tokenizing corpus...")
        encoded = self.tokenizer.encode(text)
        self.data = torch.tensor(encoded.ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y

import argparse

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    
    # FORCE CUDA
    if not torch.cuda.is_available():
        print("ERROR: CUDA not found. This script is locked to GPU training.")
        return
        
    device = torch.device("cuda")
    print(f"--- GPU TRAINING INITIALIZED ---")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Compute Capability: {torch.cuda.get_device_capability(0)}")

    config = PentestConfig(
        vocab_size=32000,
        n_embd=768,
        n_head=12,
        n_layer=12,
        block_size=512, 
        dropout=0.1
    )
    
    # Initialize model on GPU
    model = PentestLL(config).to(device)
    torch.set_float32_matmul_precision('high')

    # AUTONOMOUS RESUME LOGIC
    checkpoint_path = "checkpoints/pentest_llm_stage1.pt"
    if os.path.exists(checkpoint_path):
        print(f"RESUMING FROM CHECKPOINT: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("STARTING FROM SCRATCH (ZERO WEIGHTS)")

    # Warmup to trigger JIT
    print("Triggering CUDA JIT for Blackwell architecture...")
    try:
        dummy_x = torch.zeros((1, 1), dtype=torch.long).to(device)
        model(dummy_x)
    except RuntimeError as e:
        print(f"CRITICAL: {e}")
        return

    dataset = PentestDataset("final_corpus.txt", "pentest_tokenizer.json", block_size=config.block_size)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, pin_memory=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    
    # New AMP API
    scaler = torch.amp.GradScaler('cuda')

    model.train()
    start_time = time.time()
    max_steps = args.steps
    step = 0
    
    print(f"Starting GPU training loop ({max_steps} steps)...")
    for epoch in range(1):
        for x, y in dataloader:
            if step >= max_steps: break
            
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            
            # New AMP API
            with torch.amp.autocast('cuda'):
                logits, loss = model(x, y)
            
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            if step % 20 == 0:
                print(f"Step {step}/{max_steps} | Loss: {loss.item():.4f} | Time: {time.time() - start_time:.2f}s", flush=True)
            
            step += 1
            
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
    }, "checkpoints/pentest_llm_stage1.pt")
    print(f"GPU Training complete. Checkpoint saved.")

if __name__ == "__main__":
    train()
