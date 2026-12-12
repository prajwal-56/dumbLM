import torch 
import torch.nn as nn
import torch.nn.functional as F
import json

vocab = None
char_int = None
int_char = None

# Returns a collection of characters that the file contains - split the whole file into characters, sort it and save it as a set  
def char_tokenize(file):
    content = open(file, "r").read()
    vocab = sorted(set(content))
    print(f"Vocab length : {len(vocab)}")
    print(f"Vocab : {vocab}")
    return vocab, content

# maps every character into a number
def translation_int():
    char_int = {ch: i for i, ch in enumerate(vocab)}    # collection of characters -> int (mapped to integers)
    int_char = {i: ch for i, ch in enumerate(vocab)}    # collection of int -> characters (mapped to characters)
    return char_int, int_char

# returns the encoded element of the character - returns the integer mapped to that character 
def encode(text):
    return [char_int.get(c, 0) for c in text]

# returns the decoded element of the integer 
def decode(nums):
    return ''.join([int_char.get(c, '?') for c in nums])

vocab, text = char_tokenize("supercleaned.txt")
char_int, int_char = translation_int()

data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))    # splits the whole data - 90% for training, 10% for validating
train_data = data[:n]
val_data = data[n:]

block_size = 64
batch_size = 16

# model hyperparams
n_embd = 64      # how big each character's representation is
n_head = 4       # number of attention heads
n_layer = 4      # how many transformer blocks to stack
dropout = 0.1

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))      # 
    x = torch.stack([d[i: i+block_size] for i in ix])   # gets a block size worth of content 
    y = torch.stack([d[i+1: i+1+block_size] for i in ix]) # gets the block size +1 worth of content  
    return x, y

class Head(nn.Module):
    """ one head of self-attention """
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # mask so each position can only look at past positions
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        # attention scores
        wei = q @ k.transpose(-2, -1) * C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    """ multiple heads of attention running in parallel """
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    """ simple MLP after attention """
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ one transformer block: attention + feedforward """
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.attn = MultiHeadAttention(n_head, head_size)
        self.ff   = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # residual connection
        x = x + self.ff(self.ln2(x))    # residual connection
        return x

class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding       = nn.Embedding(vocab_size, n_embd)
        self.pos_embedding   = nn.Embedding(block_size, n_embd)  # learns position info
        self.blocks          = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f            = nn.LayerNorm(n_embd)
        self.lm_head         = nn.Linear(n_embd, vocab_size)

    def forward(self, x, y=None):
        B, T = x.shape
        tok_emb = self.embedding(x)                                     # (B, T, n_embd)
        pos_emb = self.pos_embedding(torch.arange(T))                   # (T, n_embd)
        x = tok_emb + pos_emb                                           # (B, T, n_embd)
        x = self.blocks(x)                                              # (B, T, n_embd)
        x = self.ln_f(x)                                                # (B, T, n_embd)
        logits = self.lm_head(x)                                        # (B, T, vocab_size)

        if y is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, self.vocab_size), y.view(-1))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]  # crop to block_size
            logits, _ = self(idx_cond)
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

# saving the model...
model_file = "dumbLM_v1.pt"
print("Saving model to {model_file}.\n")
torch.save(model.state_dict(), "dumbLM.pt")
print("Model saved. ✅\n")

# saving vocab - so that the model can be used later
with open("vocab.json", "w") as f:
    json.dump(vocab, f)

# chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() in ("exit", "quit"):
        break
    context = torch.tensor([encode(user_input)], dtype=torch.long)
    response = model.generate(context, max_new_tokens=100)[0].tolist()
    print(f"dumbLM: {decode(response)}\n")