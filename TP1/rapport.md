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

The sentence contains 6 words but 10 tokens because some words are split into smaller parts. The symbol `Ġ` indicates that there is a space before the token. For example, `Ġintelligence` represents the word "intelligence" preceded by a space. This helps the tokenizer preserve spaces and reconstruct the original sentence when decoding.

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
The parameter `n_positions` is equal to 1024, which corresponds to the maximum context length of GPT-2. Since GPT-2 is a causal language model, each token can only attend to itself and the preceding tokens. The model can therefore process a context of up to 1024 tokens, including the input and generated tokens.

![Exercise 2 results](img/ex2_quest1.png)

### Question 2 — Visualization of the First 50 Positions

We applied PCA to the first 50 positional embeddings
to reduce their dimension from 768 to 2 and
visualize them graphically.

Each point represents a position, and its color
indicates its index in the sequence.

![PCA of the first 50 positions](img/ex2_quest2.png)

**Observations:**

Most of the points follow a smooth curve rather than being randomly distributed. The gradual change in color shows that consecutive positions are generally close to each other. We also notice that the points become closer together as the position increases. The first position is clearly separated from the others, which suggests that GPT-2 may represent the beginning of a sequence differently.

The PCA reduces the original 768 dimensions to two dimensions while preserving 85.35% of the variance. This makes it easier to observe the relationships between positional embeddings.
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

**Observations:**

With 200 positions, the points form a large, almost elliptical curve. The colors change gradually along the curve, showing a clear progression between positions. Most consecutive positions remain close to each other. However, a few early positions are located outside the main curve.

The overall structure is more visible than in the first graph, even though the two principal components explain slightly less variance (82.55%).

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


With 50 positions, we only observe a short curved trajectory, while with 200 positions, a larger and more complete structure appears. In both graphs, nearby positions generally have similar representations. The overall structure becomes more visible with 200 positions, despite the slight decrease in explained variance from 85.35% to 82.55%.

Since PCA is applied separately to each set of positions, the coordinates of the two graphs cannot be directly compared.
**Hypothesis:**

These results suggest that GPT-2 learns an organized representation of positions during training. Nearby positions seem to have similar embeddings, which may help the model capture the order of tokens and their relative distances.

The isolated points at the beginning suggest that the first positions may have a particular role in the model. The curved structure also suggests that positional information is represented in a non-linear way.

However, these observations are based on a two-dimensional projection, so they do not fully describe the original 768-dimensional embeddings.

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

Perplexity measures how difficult it is for the model to predict the tokens of a sentence. A low perplexity means that the observed tokens are more predictable, while a high perplexity indicates greater uncertainty.

We obtained a perplexity of approximately 109, which corresponds to the uncertainty of choosing between 109 equally probable tokens on average. The low probabilities of `ificial` and ` fascinating` contribute to this result.

Even though the sentence is grammatically correct, many other continuations are possible. We use log-probabilities to avoid multiplying very small numbers and causing numerical underflow.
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


### Question 1 — Model Initialization

We loaded the pretrained GPT-2 language model and its corresponding tokenizer.

**Execution results:**

- Seed: 42
- Prompt: "The future of artificial intelligence is"

**Explanation:**

We fixed the random seed to 42 to ensure reproducibility during our sampling experiments. This allows us to control randomness and compare the influence of different generation parameters under similar conditions.

### Question 2 — Greedy Decoding

We generated text using greedy decoding with a maximum sequence length of 50 tokens and disabled random sampling (`do_sample=False`).

**Generated text:**

> The future of artificial intelligence is uncertain.
>
> "We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley.
> "But we're not

**Interpretation:**

The three executions produced exactly the same text. This is because greedy decoding always selects the token with the highest probability at each generation step. Since there is no random sampling, the method is deterministic.

The generated text is coherent but lacks diversity between executions. We also observe that the last sentence is incomplete because the generation reached the maximum token length. Moreover, the factual accuracy of the generated information is not guaranteed.

**Execution screenshot:**

![Greedy decoding results](img/ex4_quest2.png)

### Question 3 — Sampling

We generated five different texts using sampling with the following parameters:

- Maximum length: 50 tokens
- Temperature: 0.7
- Top-k: 50
- Top-p: 0.95
- Seeds: 1, 2, 3, 4 and 5

**Generated text — Seed 1:**

> The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.
>
> The

**Generated text — Seed 3:**

> The future of artificial intelligence is bright and bright. The future of the Internet of Things, and the future of the future of the Internet of Things industry.
>
> The future of the Internet of Things, and the future of the Internet of Things industry

**Generated text — Seed 5:**

> The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good.
>
> Advertisement
>
> So what happens when artificial intelligence goes too far, and we get a good deal of

**Interpretation:**

Unlike greedy decoding, sampling produced different texts for each seed. This demonstrates that introducing randomness increases the diversity of the generated content.

The output generated with seed 1 is relatively coherent, while seed 3 produces many repetitions. With seed 5, the unexpected word "Advertisement" interrupts the flow of the text.

Sampling therefore provides more diverse continuations than greedy decoding, but it does not always improve coherence or reduce repetition.

**Role of the parameters:**

- **Temperature:** Controls the probability distribution. A temperature of 0.7 favors more probable tokens while maintaining some randomness.
- **Top-k:** Restricts the selection to the 50 most probable tokens.
- **Top-p:** Further restricts the selection to the most probable tokens whose cumulative probability reaches at least 95%.
- **Seed:** Controls the randomness of the sampling process and makes experiments reproducible.

**Execution screenshot:**

![Sampling results](img/ex4_quest3.png)

### Question 4 — Repetition Penalty

We compared two generations using the same seed (42) and the same sampling parameters, while changing only the repetition penalty.

**Without repetition penalty (1.0):**

> The future of artificial intelligence is uncertain, but a new report in the journal Proceedings of the National Academy of Sciences shows that we can learn from our mistakes.
>
> The study, led by neuroscientist Alan Gershman at the University of

**With repetition penalty (2.0):**

> The future of artificial intelligence is uncertain, but a new report in the journal Proceedings shows that humans are working hard on it.
> (Image: David Gray) The researchers from Harvard University and MIT's Sloan Digital Learning Laboratory have shown how people could use


![Sampling results](img/ex4_quest4.png)
**Interpretation:**

We do not observe a significant difference in terms of repetition between the two generated texts. Both outputs are relatively coherent and do not contain excessive repetitions.

This can be explained by the fact that the text generated without the penalty was already not very repetitive. However, the penalty still influences token selection, resulting in different continuations.

The short generation length may also limit the visibility of its effects. This experiment shows that applying a repetition penalty does not necessarily improve text quality, especially when repetition is not initially a problem.
We did not notice a clear negative effect on grammar in this experiment. However, a high repetition penalty can also discourage necessary repetitions, such as common words or expressions. This may sometimes make the generated text less natural.
### Question 5 — Temperature Comparison

We compared two generations using temperatures of 0.1 and 2.0 while keeping the same seed (42), top-k (50) and top-p (0.95).

**Temperature = 0.1:**

> The future of artificial intelligence is uncertain. But it is possible that we will eventually be able to build machines that can do things like read and write, and that will be a big step forward for the future of artificial intelligence.
>
> The future of

**Temperature = 2.0:**

> The future of artificial intelligence is more uncertain," a prominent computer scientist has said, because, "you need a new type...to understand an AI."

**Interpretation:**

With a low temperature of 0.1, the generated text is more coherent and predictable because the model strongly favors the most probable tokens. However, we observe some repetition.

With a high temperature of 2.0, the model has more freedom to select less probable tokens. The generated text becomes less predictable but also less coherent, with awkward punctuation and unclear expressions.

These results illustrate the trade-off between coherence and diversity. A low temperature favors more predictable text, while a high temperature encourages diversity at the potential cost of coherence. An intermediate temperature can provide a better balance between these two aspects.

**Execution screenshot:**

![Temperature comparison](img/ex4_quest5.png)
### Question 6 — Beam Search

We generated text using beam search with five beams (`num_beams=5`), a maximum length of 50 tokens and `early_stopping=True`.

**Generated text:**

> The future of artificial intelligence is in the hands of the next generation of scientists and engineers.
>
> The future of artificial intelligence is in the hands of the next generation of scientists and engineers.
>
> The future of artificial intelligence is in the hands of

**Interpretation:**

Unlike greedy decoding, beam search explores several candidate sequences and compares their cumulative scores.

In our experiment, the generated sentence is grammatically correct, but it is repeated several times. Greedy decoding produced less repetitive text, while sampling generated more diverse continuations with varying coherence.

This shows that a high sequence score does not necessarily mean better text quality.

**Execution screenshot:**

![Beam search results](img/ex4_quest6.png)

### Question 7 — Influence of the Number of Beams on Execution Time

We measured the generation time using different numbers of beams while keeping the other parameters unchanged.

**Experimental parameters:**

- Maximum length: 50 tokens
- Number of beams: 5, 10 and 20
- Early stopping: True
- Sampling: False
- Execution device: CPU

**Execution results:**

| Number of beams | Execution time (seconds) |
|---:|---:|
| 5 | 2.5315 |
| 10 | 3.0455 |
| 20 | 4.1625 |

**Interpretation:**

We observe that the execution time increases with the number of beams. Increasing the number of beams from 5 to 20 increases the generation time by approximately 64.43%.

This can be explained by the fact that beam search maintains and evaluates multiple candidate sequences at each generation step. Increasing the number of beams therefore requires more computation and memory.

However, the three configurations generated exactly the same text, including the same repetitions. In our experiment, increasing the number of beams did not improve the quality of the generated text.

This shows that a larger beam size does not necessarily lead to better results and that a compromise must be made between computational cost and generation quality.

**Execution screenshot:**

![Beam search execution time](img/ex4_quest7.png)

### Conclusion

In this exercise, we explored different text generation methods using GPT-2.

Greedy decoding produced deterministic and relatively coherent text but lacked diversity. Sampling generated different continuations, although some outputs contained significant repetitions.

We also observed that the repetition penalty influences token selection but does not always improve the generated text. Temperature controls the balance between coherence and diversity.

Finally, beam search explores multiple candidate sequences but requires more computational resources. Our results show that increasing the number of beams does not necessarily improve text quality.

Overall, the choice of a generation strategy depends on the desired balance between coherence, diversity, repetition and computational cost.
