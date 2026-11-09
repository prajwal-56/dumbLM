import torch 
import torch.nn as nn
import torch.nn.functional as F

vocab = None
char_int = None
int_char = None

def char_tokenize(file):
    content = open(file, "r").read()
    vocab = sorted(set(content))
    print(f"Vocab length : {len(vocab)}")
    return vocab, content

def translation_int():
    char_int = {ch: i for i, ch in enumerate(vocab)}
    int_char = {i: ch for i, ch in enumerate(vocab)}
    return char_int, int_char

def encode(text):
    return [char_int.get(c, 0) for c in text]

def decode(nums):
    return ''.join([int_char.get(c, '?') for c in nums])

vocab, text = char_tokenize("cleaned.txt")
char_int, int_char = translation_int()

data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

block_size = 64
batch_size = 16

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i: i+block_size] for i in ix])
    y = torch.stack([d[i+1: i+1+block_size] for i in ix])
    return x, y

class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, x, y=None):
        logits = self.embedding(x)
        if y is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, self.vocab_size), y.view(-1))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            # only look at the last character
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

model = BigramModel(len(vocab))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# training loop
print("Training...")
for step in range(5000):
    x, y = get_batch('train')
    logits, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print(f"step {step} | loss {loss.item():.4f}")

print("Done training.\n")

# chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() in ("exit", "quit"):
        break
    context = torch.tensor([encode(user_input)], dtype=torch.long)
    response = model.generate(context, max_new_tokens=100)[0].tolist()
    print(f"dumbLM: {decode(response)}\n")