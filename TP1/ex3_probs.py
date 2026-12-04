import torch
import math
from transformers import GPT2LMHeadModel, GPT2Tokenizer

torch.manual_seed(42)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

# Question 1
print("\n===== Question 1: Token probabilities =====")

phrase = "Artificial intelligence is fascinating."
inputs = tokenizer(phrase, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits

print("Logits shape:", logits.shape)

probs = torch.softmax(logits, dim=-1)

input_ids = inputs["input_ids"][0]

for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    p = probs[0, t-1, tok_id].item()
    tok_txt = tokenizer.decode([tok_id])

    print(t, repr(tok_txt), f"{p:.3e}")


print("\n===== Question 2: Perplexity =====")

log_probs = torch.log_softmax(logits, dim=-1)

total_logp = 0.0
n = 0

for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    lp = log_probs[0, t-1, tok_id].item()

    total_logp += lp
    n += 1

avg_neg_logp = -total_logp / n
ppl = math.exp(avg_neg_logp)

print("Number of evaluated tokens:", n)
print("total_logp:", total_logp)
print("avg_neg_logp:", avg_neg_logp)
print("perplexity:", ppl)    

# Question 3
print("\n===== Question 3: English comparison =====")

def calculate_perplexity(text):
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits

    log_probs = torch.log_softmax(logits, dim=-1)
    input_ids = inputs["input_ids"][0]

    total_logp = 0.0
    n = 0

    for t in range(1, len(input_ids)):
        tok_id = input_ids[t].item()
        total_logp += log_probs[0, t-1, tok_id].item()
        n += 1

    ppl = math.exp(-total_logp / n)

    return total_logp, ppl


sentences = [
    "Artificial intelligence is fascinating.",
    "Artificial fascinating intelligence is."
]

for sentence in sentences:
    logp, perplexity = calculate_perplexity(sentence)

    print("\nSentence:", sentence)
    print("Total log-probability:", logp)
    print("Perplexity:", perplexity)


# Question 4
print("\n===== Question 4: French sentence =====")

french_sentence = "L'intelligence artificielle est fascinante."

logp, perplexity = calculate_perplexity(french_sentence)

print("Sentence:", french_sentence)
print("Tokens:", tokenizer.tokenize(french_sentence))
print("Total log-probability:", logp)
print("Perplexity:", perplexity)    
# Question 5
print("\n===== Question 5: Top 10 predictions =====")

prefix = "Artificial intelligence is"

inp = tokenizer(prefix, return_tensors="pt")

with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits

last_logits = logits2[0, -1, :]

last_probs = torch.softmax(last_logits, dim=-1)

topk = 10

vals, idx = torch.topk(last_probs, k=topk)

print("Prefix:", prefix)

for p, tid in zip(vals.tolist(), idx.tolist()):
    print(repr(tokenizer.decode([tid])), f"{p:.3e}")