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
![PCA of the first 200 positions](img/ex2_nuage_200.png)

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

### Question 1 — Conditional Token Probabilities

In this question, we used GPT2LMHeadModel to calculate the conditional probability of each observed token in the following sentence:

"Artificial intelligence is fascinating."

**Execution results:**

| Position | Token | Probability |
|---|---|---:|
| 1 | `ificial` | 1.920e-05 |
| 2 | ` intelligence` | 1.505e-01 |
| 3 | ` is` | 1.955e-01 |
| 4 | ` fascinating` | 6.504e-04 |
| 5 | `.` | 1.773e-01 |

The shape of the logits is `(1, 6, 50257)`, corresponding to one input sentence, six tokens and a vocabulary of 50,257 tokens.

**Explanation of causal alignment:**

GPT-2 is a causal language model, which means that it predicts each token based only on the preceding tokens. Therefore, the logits at position `t-1` represent the probability distribution for the token at position `t`. The first token is not evaluated because it has no preceding context in this experiment.

**Observations:**

The results show that some tokens are more predictable than others. For example, ` is` and ` intelligence` have relatively high probabilities, while `ificial` and ` fascinating` have much lower probabilities. This can be explained by the different possible continuations that the model has learned during training.

**Execution screenshot:**

![Conditional token probabilities](img/ex3_quest1.png)

### Question 2 — Log-Probability and Perplexity

We calculated the total log-probability and perplexity of the sentence using `torch.log_softmax()`.

**Execution results:**

| Metric | Value |
|---|---:|
| Number of evaluated tokens | 5 |
| Total log-probability | -23.4549 |
| Average negative log-probability | 4.6910 |
| Perplexity | 108.9598 |

**Interpretation:**

Perplexity measures how well a language model predicts the tokens of a given sequence. A low perplexity means that the model assigns high probabilities to the observed tokens, while a high perplexity indicates greater uncertainty.

In our experiment, we obtained a perplexity of approximately 109. This result can be partly explained by the very low probabilities assigned to the tokens `ificial` and ` fascinating`, as observed in Question 1. Even though the sentence is grammatically correct, the model can consider many other possible continuations.

We used log-probabilities instead of directly multiplying probabilities to avoid numerical underflow and ensure numerical stability.

**Execution screenshot:**

![Perplexity results](img/ex3_quest2.png)

### Question 3 — Comparison of English Sentences

We compared the log-probability and perplexity of two sentences containing the same words but arranged in a different order.

**Execution results:**

| Sentence | Total log-probability | Perplexity |
|---|---:|---:|
| Artificial intelligence is fascinating. | -23.4549 | 108.9598 |
| Artificial fascinating intelligence is. | -42.1646 | 4595.9294 |

**Interpretation:**

We observe that the grammatically correct sentence has a much lower perplexity than the incorrect sentence. The perplexity of the second sentence is approximately 42 times higher.

This difference can be explained by the linguistic patterns learned by GPT-2 during training. The model has been exposed to many sentences following common English grammatical structures. As a result, it assigns higher probabilities to familiar word sequences and lower probabilities to unusual ones.

Although both sentences contain the same words, changing their order significantly affects their predictability. This shows that GPT-2 takes the preceding context and word order into account when predicting the next token.

**Execution screenshot:**

![English sentence comparison](img/ex3_quest3.png)

### Question 4 — Comparison with a French Sentence

We evaluated the French sentence:

"L'intelligence artificielle est fascinante."

**Execution results:**

| Metric | Value |
|---|---:|
| Number of tokens | 11 |
| Number of evaluated tokens | 10 |
| Total log-probability | -59.4815 |
| Perplexity | 383.0429 |

**Interpretation:**

The French sentence has a higher perplexity than the correct English sentence (383.04 compared to 108.96), but a much lower perplexity than the grammatically incorrect English sentence (4595.93).

This difference can be explained by the training data of GPT-2, which mainly consists of English text. The model is therefore more familiar with English vocabulary and grammatical structures.

We also observe that the French sentence is divided into more tokens. For example, the words `artificielle` and `fascinante` are split into several sub-tokens. This may be related to the lower frequency of French words in the tokenizer's training data.

However, perplexity comparisons between languages should be interpreted carefully because tokenization differs.

**Execution screenshot:**

![French sentence evaluation](img/ex3_quest4.png)

### Question 5 — Top 10 Next-Token Predictions

We used GPT-2 to predict the ten most probable tokens following the prefix:

"Artificial intelligence is"

**Execution results:**

| Rank | Token | Probability |
|---|---|---:|
| 1 | `' a'` | 1.204e-01 |
| 2 | `' the'` | 5.254e-02 |
| 3 | `' not'` | 4.324e-02 |
| 4 | `' an'` | 3.092e-02 |
| 5 | `' now'` | 2.062e-02 |
| 6 | `' one'` | 1.890e-02 |
| 7 | `' also'` | 1.880e-02 |
| 8 | `' already'` | 1.716e-02 |
| 9 | `' becoming'` | 1.606e-02 |
| 10 | `' just'` | 1.422e-02 |

**Interpretation:**

The predicted tokens are plausible because they can form grammatically correct and meaningful continuations of the given prefix. The most probable token is ` a`, with a probability of 12.04%.

We also observe that all ten predicted tokens begin with a space, which is consistent with GPT-2's BPE tokenization mechanism studied in Exercise 1. No standalone punctuation or whitespace tokens appear among the ten predictions.

These results show that GPT-2 does not predict a single fixed continuation but assigns a probability distribution to different possible next tokens.

**Execution screenshot:**

![Top 10 next-token predictions](img/ex3_quest5.png)

### Conclusion

In this exercise, we explored how GPT-2 assigns conditional probabilities to tokens and predicts possible continuations of a sentence. We also used log-probabilities and perplexity to evaluate different sentences.

Our results show that word order, grammatical structure, language and tokenization influence the model's predictions. Finally, the next-token predictions helped us understand the probabilistic mechanism behind text generation in causal language models.
## Exercise 4 — Exploring Generation Methods

## Conclusion
