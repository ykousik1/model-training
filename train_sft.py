import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import PentestLL, PentestConfig
import json
import time

os.environ["CUDA_MODULE_LOADING"] = "EAGER"

class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer_path, max_length=512):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.max_length = max_length
        self.examples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                prompt = f"### Instruction\n{data['instruction']}\n\n### Input\n{data['input']}\n\n### Response\n"
                response = data['response']
                full_text = prompt + response + "<EOS>"
                encoded = self.tokenizer.encode(full_text)
                prompt_encoded = self.tokenizer.encode(prompt)
                prompt_len = len(prompt_encoded.ids)
                ids = encoded.ids[:self.max_length]
                if len(ids) <= prompt_len: continue
                self.examples.append({"ids": torch.tensor(ids, dtype=torch.long), "prompt_len": prompt_len})
        print(f"SFT Dataset: {len(self.examples)} examples.")

    def __len__(self): return len(self.examples)
    def __getitem__(self, idx):
        example = self.examples[idx]
        ids = example["ids"]
        prompt_len = example["prompt_len"]
        x, y = ids[:-1], ids[1:]
        target = y.clone()
        target[:prompt_len-1] = -100 
        pad_len = self.max_length - len(x)
        if pad_len > 0:
            x = torch.cat([x, torch.zeros(pad_len, dtype=torch.long)])
            target = torch.cat([target, torch.full((pad_len,), -100, dtype=torch.long)])
        return x, target

def train_sft():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not found.")
        return
        
    device = torch.device("cuda")
    print(f"--- GPU SFT INITIALIZED ---")
    
    torch.serialization.add_safe_globals([PentestConfig])
    checkpoint = torch.load("checkpoints/pentest_llm_stage1.pt", map_location=device, weights_only=False)
    config = checkpoint['config']
    config.block_size = 512
    
    model = PentestLL(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    dataset = SFTDataset("instruction_dataset.jsonl", "pentest_tokenizer.json", max_length=512)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, pin_memory=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')

    model.train()
    start_time = time.time()
    for epoch in range(10):
        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(dataloader):.4f} | Time: {time.time() - start_time:.2f}s")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/pentest_llm_sft.pt")
    print("SFT complete.")

if __name__ == "__main__":
    train_sft()
