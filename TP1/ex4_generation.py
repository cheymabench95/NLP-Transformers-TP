import torch
import time
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Question 1: Model initialization
SEED = 42
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

model.eval()

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")

print("\n===== Question 1: Initialization =====")
print("Seed:", SEED)
print("Prompt:", prompt)

# Question 2: Greedy decoding
print("\n===== Question 2: Greedy decoding =====")

for i in range(3):

    outputs = model.generate(
        **inputs,
        max_length=50,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print(f"\nExecution {i + 1}:")
    print(text)

    # Question 3: Sampling
print("\n===== Question 3: Sampling =====")

def generate_once(
    seed,
    temperature=0.7,
    repetition_penalty=1.0
):
    torch.manual_seed(seed)

    out = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=temperature,
        top_k=50,
        top_p=0.95,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id
    )

    return tokenizer.decode(
        out[0],
        skip_special_tokens=True
    )


for s in [1, 2, 3, 4, 5]:
    print("\nSEED:", s)
    print(generate_once(s))
    print("-" * 40)

# Question 4: Repetition penalty
print("\n===== Question 4: Repetition penalty =====")

print("\nWithout repetition penalty:")

print(
    generate_once(
        seed=42,
        repetition_penalty=1.0
    )
)

print("\nWith repetition penalty:")

print(
    generate_once(
        seed=42,
        repetition_penalty=2.0
    )
)    
# Question 5: Temperature comparison
print("\n===== Question 5: Temperature comparison =====")

print("\nTemperature = 0.1:")
print(generate_once(seed=42, temperature=0.1))

print("\nTemperature = 2.0:")
print(generate_once(seed=42, temperature=2.0))
# Question 6: Beam search
print("\n===== Question 6: Beam search =====")

out_beam = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    do_sample=False,
    early_stopping=True,
    pad_token_id=tokenizer.eos_token_id
)

txt_beam = tokenizer.decode(
    out_beam[0],
    skip_special_tokens=True
)

print(txt_beam)
# Question 7: Beam search timing
print("\n===== Question 7: Beam search timing =====")

for beams in [5, 10, 20]:

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_length=50,
        num_beams=beams,
        do_sample=False,
        early_stopping=True,
        pad_token_id=tokenizer.eos_token_id
    )

    end = time.perf_counter()

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("\nNumber of beams:", beams)
    print(f"Execution time: {end - start:.4f} seconds")
    print("Generated text:", text)