import os
import torch
from model import PentestLL, PentestConfig
from tokenizers import Tokenizer
import torch.nn.functional as F

os.environ["CUDA_MODULE_LOADING"] = "EAGER"

def run_inference():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not found.")
        return
        
    device = torch.device("cuda")
    print(f"--- GPU INFERENCE INITIALIZED ---")
    
    tokenizer = Tokenizer.from_file("pentest_tokenizer.json")
    torch.serialization.add_safe_globals([PentestConfig])
    
    checkpoint = torch.load("checkpoints/pentest_llm_stage1.pt", map_location=device, weights_only=False)
    config = checkpoint['config']
    config.block_size = 512
    
    model = PentestLL(config).to(device)
    sft_weights = torch.load("checkpoints/pentest_llm_sft.pt", map_location=device, weights_only=False)
    model.load_state_dict(sft_weights)
    model.eval()
    
    instruction = "Analyze this HTTP request for security issues."
    input_text = "GET /admin/delete_user?id=1001 HTTP/1.1\nHost: target.com"
    
    print(f"Instruction: {instruction}")
    print(f"Input: {input_text}")
    print("\nResponse:")
    
    prompt = f"### Instruction\n{instruction}\n\n### Input\n{input_text}\n\n### Response\n"
    encoded = tokenizer.encode(prompt)
    x = torch.tensor([encoded.ids], dtype=torch.long).to(device)
    
    with torch.amp.autocast('cuda'):
        generated_ids = model.generate(x, max_new_tokens=256, temperature=0.7, top_k=50)
    
    response = tokenizer.decode(generated_ids[0].tolist())
    clean_response = response.split("### Response\n")[-1]
    print(clean_response)

if __name__ == "__main__":
    run_inference()
