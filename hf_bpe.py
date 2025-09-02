from transformers import GPT2Tokenizer

# Load pretrained GPT-2 tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Example words
examples = ["low", "lowest", "unbelievably", "Zyqorax"]

for word in examples:
    tokens = tokenizer.tokenize(word)
    ids = tokenizer.encode(word)
    print(f"Word: {word}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {ids}")
    print("----")