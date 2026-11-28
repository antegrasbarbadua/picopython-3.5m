# inference.py
import torch
from config import GPTConfig
from tokenizer import TrigramTokenizer
from model import GPT

def load_model(ckpt_path="model_release.pt", tokenizer_path="tokenizer.json", device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    
    tokenizer = TrigramTokenizer()
    tokenizer.load(tokenizer_path)
    return model, tokenizer

def generate_code(prompt, model, tokenizer, max_tokens=200, temperature=0.7):
    ids = [256] + tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    
    with torch.no_grad():
        out = model.generate(x, max_tokens, temperature, top_k=40)
        
    return tokenizer.decode(out[0].tolist())

if __name__ == "__main__":
    model, tokenizer = load_model()
    print("Model loaded! Type 'quit' to exit.")
    
    while True:
        user_prompt = input("\nPrompt: ")
        if user_prompt.lower() == 'quit':
            break
        print("-" * 40)
        print(generate_code(user_prompt, model, tokenizer))
        print("-" * 40)