from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Question 1 : Tokenisation

print("=== Question 1 : Tokenisation ===")

phrase = "Artificial intelligence is metamorphosing the world!"

tokens = tokenizer.tokenize(phrase)

print("Phrase :", phrase)
print("Tokens :", tokens)


# Question 2 : Token IDs

print("\n=== Question 2 : Token IDs ===")

token_ids = tokenizer.encode(phrase)

print("Token IDs:", token_ids)

print("Détails par token:")

for tid in token_ids:
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))


# Question 3 : Observation des tokens

print("\n=== Question 3 : Observation des tokens ===")

for token in tokens:
    print(repr(token))


# Question 4 : Tokenisation d'un mot rare

print("\n=== Question 4 : Mot rare ===")

phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."

tokens2 = tokenizer.tokenize(phrase2)

print("Tokens :", tokens2)

long_word = " antidisestablishmentarianism"

long_word_tokens = tokenizer.tokenize(long_word)

print("Sous-tokens du mot long :", long_word_tokens)
print("Nombre de sous-tokens :", len(long_word_tokens))
