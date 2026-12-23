# Mini-GPT trained on Molière

A small character-level GPT written from scratch in PyTorch and trained on the complete works of Molière. Everything is in one notebook, built step by step from a bigram model to a 6-block transformer.

```
SGANARELLE.

Non, il ne croit que l'autre part pour moi, et s'il veut surprendre
de faute, que je ne sais point de ce qu'il les plaisir de la violence.

MARTINE.

Eh! brave, c'est une orgueille mot.
```

It doesn't make sense, but it is pure Molière in form: character names in capitals, stage directions, verses, 17th-century spelling ("je ne saurois").

## The notebook

[`mini_gpt_moliere.ipynb`](mini_gpt_moliere.ipynb) is split into steps:

1. Data: downloads the four volumes of *Œuvres complètes* from Project Gutenberg, character-level tokenizer, and a bigram model as a baseline.
2. Self-attention: from a simple average of the previous characters to query / key / value, then multi-head attention.
3. The full transformer: feed-forward, residual connections, layer norm, stacked blocks.
4. A bigger training run, the loss curves and text generation with different temperatures.

## Results

Validation loss (cross-entropy per character, lower is better). A random guess over the 122 characters gives 4.80.

| Model | Parameters | Validation loss |
|---|---|---|
| Bigram | 15k | 2.48 |
| Embeddings + one attention layer | 34k | 2.08 |
| Transformer, 4 blocks | 217k | 1.66 |
| MiniGPT, 6 blocks, context of 128 | 2.7M | 1.37 |

The last model trained for 5,000 steps in about 30 minutes on a MacBook Air (Apple GPU through PyTorch MPS).

![Loss curves](assets/loss_curve.png)

More samples in [`assets/samples.txt`](assets/samples.txt).

## Observations

- Each step of the architecture brings a clear gain. The biggest single jump comes from attention, the second from stacking full blocks.
- The final model ends at 1.08 on training data and 1.37 on validation: it starts to memorize a little, but the validation loss is still going down at the end.
- At low temperature (below 0.8) the model often writes nothing but spaces. In the corpus, verses split between two characters are heavily indented, so right after a name the most likely character is a space, and a low temperature keeps picking it.

## Limitations and next steps

- The Gutenberg edition includes prefaces and notes from the editor, so the corpus is not 100% Molière (a "PRÉFACE" sometimes shows up in the generated text).
- Normalizing the verse indentation during cleaning would fix the low-temperature issue.
- A subword tokenizer (BPE) instead of characters would let the model see more text per context window.
- The attention heads run one after the other; computing them in a single batched matrix product would make training faster.

## Run it

```
pip install -r requirements.txt
```

Then open the notebook and run it from the top. The corpus is downloaded on the first run and cached in `data/`. It runs on an Apple GPU, or on CPU (much slower for step 4).

## Credits

- Text: Molière, *Œuvres complètes*, Philarète Chasles edition, from [Project Gutenberg](https://www.gutenberg.org/) (public domain).
- The step-by-step approach follows Andrej Karpathy's lecture *Let's build GPT: from scratch, in code, spelled out*.
