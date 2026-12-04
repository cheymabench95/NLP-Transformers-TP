# TP1 — Language Models

## General Information

- First and last name: Cheyma Benchakir
- Operating system: Ubuntu under WSL2
- Linux kernel: 5.15.167.4
- Python: 3.12.3
- PyTorch: 2.15.0+cpu
- Transformers: 5.25.1
- Plotly: 7.2.0
- Scikit-learn: 1.9.1
- NumPy: 2.5.5
- Pandas: 3.1.2
- Main seed: 42 (planned for generation experiments)

### Environment Installation and Activation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers plotly scikit-learn numpy pandas
pip freeze > TP1/requirements.txt
```

The practical work is carried out in a Python virtual
environment using the CPU version of PyTorch.

## Exercise 1 — Exploring the GPT-2 Tokenizer

### Question 1 — Sentence Tokenization

The sentence studied is:

"Artificial intelligence is metamorphosing the world!"

After applying the GPT-2 tokenizer, we obtain:

```python
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet',
 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

The sentence contains 6 words but is represented
by 10 tokens. We notice that some words remain
complete, while others are split into several parts.

The symbol `Ġ` represents a space before the token.
It allows the tokenizer to preserve information
about spaces in the original text.

![Exercise 1 results](img/Ex1_ques1_tokenizer.png)

### Question 2 — Token IDs

The obtained token IDs are:

```python
[8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token | Token ID | Decoded text |
|---|---:|---|
| `Art` | 8001 | `'Art'` |
| `ificial` | 9542 | `'ificial'` |
| `Ġintelligence` | 4430 | `' intelligence'` |
| `Ġis` | 318 | `' is'` |
| `Ġmet` | 1138 | `' met'` |
| `amorph` | 37670 | `'amorph'` |
| `osing` | 2752 | `'osing'` |
| `Ġthe` | 262 | `' the'` |
| `Ġworld` | 995 | `' world'` |
| `!` | 0 | `'!'` |

A token is a unit of text obtained after
tokenization. A token ID is the numerical identifier
associated with that token in the model's vocabulary.

This numerical representation allows the model
to process the input text.

![Exercise 1 results](img/ex1_quest2.png)

### Question 3 — Observations

We notice that words do not always correspond
to a single token.

- The word "Artificial" is split into two tokens:
  `Art` and `ificial`.
- The word "metamorphosing" is split into three tokens:
  `Ġmet`, `amorph` and `osing`.
- The words "intelligence", "is", "the" and "world"
  are each represented by a single token.
- The exclamation mark is a separate token.
- Spaces are represented by the symbol `Ġ`.

These results illustrate how BPE (Byte Pair Encoding)
works. This method builds its vocabulary by
progressively merging frequent pairs of units.

It allows complex words to be represented using
fragments already present in the vocabulary,
without having to store every possible word.

![Exercise 1 results](img/ex1_quest3.png)

### Question 4 — Tokenization of a Rare Word

The second sentence studied is:

"GPT models use BPE tokenization to process unusual
words like antidisestablishmentarianism."

The obtained tokens are:

```python
['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE',
 'Ġtoken', 'ization', 'Ġto', 'Ġprocess',
 'Ġunusual', 'Ġwords', 'Ġlike', 'Ġant',
 'idis', 'establishment', 'arian', 'ism', '.']
```

The word "antidisestablishmentarianism" is split
into 5 sub-tokens:

```python
['Ġant', 'idis', 'establishment', 'arian', 'ism']
```

The tokenizer can therefore represent this long
and rare word using fragments already present
in its vocabulary.

The advantage of BPE is that it can process rare
or unknown words while keeping the vocabulary
size limited.

However, a complex word may require several tokens,
which increases the length of the sequence
processed by the model.

![Exercise 1 results](img/ex1_quest4.png)

### Exercise Conclusion

This exercise shows that GPT-2 does not directly
process words, but tokens. BPE provides a balance
between vocabulary size and the ability to represent
different words, including rare ones.


## Exercise 2 — Analysis of Positional Embeddings

### Question 1 — Extraction of Positional Embeddings

After loading the pre-trained GPT-2 model,
we extracted the positional embeddings from
the `model.wpe.weight` matrix.

The obtained results are:

- Matrix dimensions: (1024, 768)
- Number of positions: 1024
- Embedding dimension: 768

GPT-2 can therefore represent up to 1024 positions,
each associated with a 768-dimensional vector.

Unlike sinusoidal positional encodings,
GPT-2's positional embeddings are learned
during model training.

They allow the model to take into account
the order of tokens in a sequence. The positional
vector is added to the token vector before
being passed to the Transformer.

![Exercise 2 results](img/ex2_quest1.png)

### Question 2 — Visualization of the First 50 Positions

We applied PCA to the first 50 positional embeddings
to reduce their dimension from 768 to 2 and
visualize them graphically.

Each point represents a position, and its color
indicates its index in the sequence.

![PCA of the first 50 positions](img/ex2_quest2.png)


#### Results

- Variance explained by PC1: 51.27%
- Variance explained by PC2: 34.08%
- Total explained variance: 85.35%

#### Interpretation

The first two principal components retain
85.35% of the original variance.

This result shows that the two-dimensional
representation preserves a large part of the
variation in the positional embeddings, despite
the significant reduction in the number of dimensions.

### Question 3 — Visualization of the First 200 Positions

We then applied the same method to the first
200 positions to study positional embeddings
over a longer sequence.

![PCA of the first 200 positions](img/ex2_quest3.png)


#### Results

- Variance explained by PC1: 53.48%
- Variance explained by PC2: 29.07%
- Total explained variance: 82.55%

#### Interpretation

The first two principal components explain
82.55% of the original variance.

The first component explains more variance than
the second. Even with a larger number of positions,
the two-dimensional projection preserves a large
part of the variance of the embeddings.

### Comparison of the Two Visualizations

| Explained variance | 50 positions | 200 positions |
|---|---:|---:|
| PC1 | 51.27% | 53.48% |
| PC2 | 34.08% | 29.07% |
| Total variance | 85.35% | 82.55% |

### Comparison of the two visualizations

We notice that the explained variance decreases from
85.35% for 50 positions to 82.55% for 200 positions.
The difference remains small. In both cases,
PCA preserves more than 80% of the original variance.

Since the two PCAs are calculated separately,
their axes cannot be directly compared.

### Conclusion

This exercise helped us understand how GPT-2 takes
the position of tokens into account. Using PCA,
we were able to visualize the embeddings in two
dimensions while preserving a large part of their
variance. However, this reduction leads to a slight
loss of information.


## Exercise 3 — Probabilities and Text Generation

## Exercise 4 — Exploring Generation Methods

## Conclusion
