from collections import Counter

def get_stats(vocab):
    """Count frequency of symbol pairs in the vocabulary."""
    pairs = Counter()
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_vocab(pair, vocab):
    """Merge the most frequent pair into a new symbol."""
    new_vocab = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word, freq in vocab.items():
        new_word = word.replace(bigram, replacement)
        new_vocab[new_word] = freq
    return new_vocab

# Example training corpus
if __name__ == "__main__":
    corpus = ["low", "lowest", "newer", "wider"]

    # Initialize vocabulary as characters
    vocab = {" ".join(word): 1 for word in corpus}

    print("Initial vocab:", vocab)

    # Run BPE merges
    num_merges = 10
    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        vocab = merge_vocab(best, vocab)
        print(f"Step {i+1}: merge {best} → {vocab}")