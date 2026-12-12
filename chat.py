import torch 
import torch.nn as nn
import torch.nn.functional as F
import json

dumb_model_weights = "dumbLM.pt"     # pytorch file of the model - saved weights

# hyperparameters (same as in train.py)
n_embd = 64      # how big each character's representation is
n_head = 4       # number of attention heads
n_layer = 4      # how many transformer blocks to stack
dropout = 0.1

block_size = 64
batch_size = 16

# loads vocab
with open("vocab.json" , "r") as f:
    vocab = json.load(f)


#  Lookup tables (same as in train.py)
# maps every character into a number
char_int = {ch: i for i, ch in enumerate(vocab)}    # collection of characters -> int (mapped to integers)
int_char = {i: ch for i, ch in enumerate(vocab)}    # collection of int -> characters (mapped to characters)


# returns the encoded element of the character - returns the integer mapped to that character 
def encode(text):
    return [char_int.get(c, 0) for c in text]

# returns the decoded element of the integer 
def decode(nums):
    return ''.join([int_char.get(c, '?') for c in nums])    


# classes (same as in tran.py)  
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


# An empty model
dumb_model = BigramModel(len(vocab))

# loads the saved weights into dumb_model
dumb_model.load_state_dict( torch.load( dumb_model_weights, map_location="cpu" , weights_only=True))

dumb_model.eval()   # switch to prediction/evaluation mode

print("------------------------------------")
print(f"{dumb_model_weights} loaded sucessfully. Talk to it.")
print("------------------------------------\n")


# chat loop 
while True:
    user_text = input("user : ")

    if user_text.lower() == "exit" or user_text.lower() == "quit":      # to exit
        print("Bye.")
        break

    if not user_text:   # skips empty prompts
        continue 

    context = torch.tensor( [encode(text=user_text)], dtype=torch.long) # 

    with torch.no_grad():    # skips gradient tracking
        response = dumb_model.generate(context , max_new_tokens=100)[0].tolist()

    decoded_response = decode(response)
    final_response = decoded_response[len(user_text):]

    print(f"dumbLM : {final_response}\n")
