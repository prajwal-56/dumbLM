import torch 
import torch.nn as nn
import torch.nn.functional as F

vocab = None
char_int = None # Contains char -> int mappings
int_char = None # Contains int -> char  mappings

def char_tokenize(file):
    content = open(file, "r").read()
    
    vocab = sorted( set(content))

    print(f"Vocab length : {len(vocab)}")
    print(f"Vocab : {vocab}")

    print("Vocab initialized and character tokenization success !")
    return vocab

# init/setup for encoding and decoding 
def translation_int():
    char_int = {ch: i for i, ch in enumerate(vocab)}
    int_char = {i: ch for i, ch in enumerate(vocab)}
    return char_int, int_char


def encode(text):
    """
    Encoding : converts a normal text -> numbers
    """
    encoded = [] # an empty dict to store the characters

    for c in text:
        # append the number corresponding to c to encoded
        encoded.append( char_int.get(c) )

    return encoded

def decode(text):
    """
    Decoding : converts a numbers -> characters
    """
    decoded = [] # an empty dict to store the characters

    for c in text:
        # append the char corresponding to c to decode
        decoded.append( int_char.get(c) )

    return decoded

vocab = char_tokenize("cleaned.txt")
char_int, int_char = translation_int()

text = open("cleaned.txt", "r").read()
data = torch.tensor(encode(text), dtype=torch.long)

print(f"Data : {data}\nData.shape {data.shape}\nData[:100] : {data[:100]}")

# Train and val stuffs
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

block_size = 64
batch_size = 16

def get_batch(split):
    
    data = train_data if split == 'train' else val_data

    ix = torch.randint( len(data) - block_size, (batch_size,))

    # grabbing chunks
    x = torch.stack([data[i: i+block_size] for i in ix])

    # y = x shifted by 1
    y = torch.stack([data[i+1 : i+1+block_size] for i in ix])

    return x,y

print("==========================")
print("Running get_batch")
x,y = get_batch(train_data)

print(f"x.shape : {x.shape}\n y.shape : {y.shape}")

class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, vocab_size)
        # one embedding table, vocab_size x vocab_size
        self.embedding = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, x, y=None):
        # x shape: (batch_size, block_size)
        logits = self.embedding(x)
        # logits shape: (batch_size, block_size, vocab_size)

        loss = F.cross_entropy(logits.view(-1, self.vocab_size), y.view(-1))
        return logits, loss
        

model = BigramModel(len(vocab))
logits,loss  = model(x,y)
print(f"this : {logits.shape}\n Loss time : {loss}")