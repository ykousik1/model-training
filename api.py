from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from model import PentestLL, PentestConfig
from tokenizers import Tokenizer
import os

app = FastAPI(title="PentestAI Server")

# Enable CORS for React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Model & Tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = Tokenizer.from_file("pentest_tokenizer.json")
torch.serialization.add_safe_globals([PentestConfig])

model = None

def load_model():
    global model
    try:
        # Get architecture from stage 1 checkpoint
        ckpt = torch.load("checkpoints/pentest_llm_stage1.pt", map_location=device, weights_only=False)
        config = ckpt['config']
        config.block_size = 512
        
        model = PentestLL(config).to(device)
        
        # Load SFT weights if they exist
        if os.path.exists("checkpoints/pentest_llm_sft.pt"):
            sft = torch.load("checkpoints/pentest_llm_sft.pt", map_location=device, weights_only=False)
            model.load_state_dict(sft)
            print("--- SFT Model Loaded Successfully ---")
        else:
            model.load_state_dict(ckpt['model_state_dict'])
            print("--- Base Model Loaded (SFT Not Found) ---")
        
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")

class GenerateRequest(BaseModel):
    instruction: str
    input_text: str = ""
    max_tokens: int = 256
    temp: float = 0.7

@app.on_event("startup")
async def startup_event():
    load_model()

@app.get("/status")
def get_status():
    log_content = ""
    if os.path.exists("training_history.log"):
        with open("training_history.log", "r") as f:
            # Return last 20 lines
            log_content = "".join(f.readlines()[-20:])
    
    return {
        "status": "Online",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "latest_logs": log_content
    }

@app.post("/generate")
def generate_text(req: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    prompt = f"### Instruction\n{req.instruction}\n\n### Input\n{req.input_text}\n\n### Response\n"
    encoded = tokenizer.encode(prompt)
    x = torch.tensor([encoded.ids], dtype=torch.long).to(device)
    
    with torch.amp.autocast(device.type if device.type == "cuda" else "cpu", enabled=(device.type == "cuda")):
        generated_ids = model.generate(x, max_new_tokens=req.max_tokens, temperature=req.temp, top_k=50)
    
    response = tokenizer.decode(generated_ids[0].tolist())
    clean_response = response.split("### Response\n")[-1]
    return {"response": clean_response}

from fastapi.responses import FileResponse

@app.get("/")
def read_root():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
