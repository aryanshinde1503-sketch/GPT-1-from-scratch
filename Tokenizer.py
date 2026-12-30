# BPE from scratch

def get_count(tokens):
    counts = {}

    for sequence in tokens:
        for i in range(len(sequence)-1):
            pair = (sequence[i], sequence[i+1])
    
            if pair in counts:
                counts[pair] += 1
            else:
                counts[pair] = 1

    return counts

def get_merge(tokens, pair):
    merged = []

    for sequence in tokens:
        new_token = []
        i = 0

        while i < len(sequence):

            if i < len(sequence)-1 and (sequence[i], sequence[i+1]) == pair:
                new_token.append(sequence[i] + sequence[i+1])
                i += 2
            else:
                new_token.append(sequence[i])
                i += 1

        merged.append(new_token)

    return merged

def get_train(tokens, num_merges):
    merges = []

    for _ in range(num_merges):
        pair = get_count(tokens)

        if not pair :
            break
        best_pair = max(pair, key = pair.get)
        tokens = get_merge(tokens, best_pair)
        merges.append(best_pair)

    return merges

def get_vocab(tokens, merges):
    vocab = set()

    for i in tokens:
        vocab.update(i)

    for left, right in merges:
        vocab.add(left)
        vocab.add(right)
        vocab.add(left + right)

    seq = sorted(vocab)

    stoi = {ch:i for i, ch in enumerate(seq)}
    itos = {i:ch for i, ch in enumerate(seq)}

    return stoi, itos

def encode(text, merges, stoi):
    tokens = list(text)

    for pair in merges:
        tokens = get_merge([tokens], pair)[0]

    token_ids = [stoi[i] for i in tokens]

    return token_ids

def decode(token_ids, itos):
    tokens = [itos[i] for i in token_ids]

    text = "".join(tokens)

    return text