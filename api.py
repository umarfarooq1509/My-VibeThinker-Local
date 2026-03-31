import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

app = FastAPI(title="VibeThinker API", description="Local API for VibeThinker model inference")

MODEL_PATH = os.environ.get('VIBETHINKER_MODEL_PATH', 'models/WeiboAI/VibeThinker-1___5B')

# Global model and tokenizer
model = None
tokenizer = None

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128

def load_model():
    global model, tokenizer
    if model is None:
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        
        load_kwargs = dict(trust_remote_code=True, local_files_only=True)
        if torch.cuda.is_available():
            load_kwargs['device_map'] = 'auto'
            load_kwargs.update(dict(torch_dtype=torch.float16))
        else:
            load_kwargs['device_map'] = 'cpu'
            load_kwargs.update(dict(torch_dtype=torch.float32))
        
        print("Loading model...")
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **load_kwargs)
        model.eval()
        print("Model loaded.")

@app.on_event("startup")
async def startup_event():
    print("Startup complete.")

@app.post("/generate")
async def generate(request: GenerateRequest):
    if model is None or tokenizer is None:
        load_model()

    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        user_input = request.prompt.strip()

        # If the input looks like a math expression, keep the Solve prompt;
        # otherwise use a friendly assistant prompt.
        if user_input and all(c in '0123456789+-*/(). ,' for c in user_input):
            prompt = f"Solve: {user_input}"
        else:
            prompt = (
                "You are a helpful assistant.\n"
                f"User: {user_input}\n"
                "Assistant:"
            )

        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.12,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        response = tokenizer.decode(out[0], skip_special_tokens=True)

        # Response might echo prompt; remove prefix if present.
        if response.startswith(prompt):
            response = response[len(prompt):].strip()

        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("index.html", "r") as f:
        return f.read()

# Mount static files if needed
# app.mount("/static", StaticFiles(directory="static"), name="static")