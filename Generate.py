import torch
from Model import GPT
from Tokenizer import decode

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Load the saved weights, config, and vocabulary from Train.py
ckpt = torch.load("gpt1_checkpoint.pt", map_location=device)
itos = ckpt["itos"]

model = GPT(**ckpt["config"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = model.generate(context, max_new_token=500)

print(decode(generated[0].tolist(), itos))