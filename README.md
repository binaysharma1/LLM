# LLM Learning Projects

This repository is a small learning space for exploring how language models work. It has simple examples and notes, not a ready-to-use AI model.

## What's inside

- **`mini-llm/`** - A character-level language model project. `bigram.py` is the simpler starting point, and `v2.py` adds a small Transformer-style model. Both train on `tiny-dataset.txt` and print a generated text sample.
- **`mini-llm/MINI_LLM.ipynb`** - A notebook that walks through the basics, from turning characters into numbers to training a bigram model and trying self-attention.
- **`Tokenization/`** - A notebook and written guide about tokenization, including a small Byte Pair Encoding (BPE) example.

## Trying the language model

You'll need Python and PyTorch. From the repository's main folder, run:

```bash
python mini-llm/bigram.py
```

Once that works, try the larger model:

```bash
python mini-llm/v2.py
```

The larger model takes longer to train, especially without a GPU. The scripts use a GPU when PyTorch can find one; otherwise, they run on the CPU.

To use the notebooks, open them with Jupyter or upload them to Google Colab. The `MINI_LLM.ipynb` notebook uses a Google Colab file path for the dataset, so you may need to change that path when running it locally.
