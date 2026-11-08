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

text = "hey, how you doing"
print(f"Encoded : {encode(text)}")    
print(f"Decoded : {decode( encode(text) )}")    

# print(f"===============char to int : ==========\n{type(char_int)}")
# print(f"===============int to char : ==========\n{int_char}")