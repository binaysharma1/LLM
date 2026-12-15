# Tokenization & How LLMs Actually Read Text (From Scratch to BPE)

> [!abstract] What this guide is
> A beginner-friendly but technically rigorous reference for understanding **how Large Language Models (LLMs) read text**. It starts from first principles, builds up to a working Byte-Pair Encoding (BPE) tokenizer in Python, and explains the real-world engineering trade-offs and failure modes you will see in practice.
>
> **Use this as:** personal learning notes, a vault reference, or a publish-ready `GUIDE.md` / `README.md` for a tokenizer project.

---

## Table of Contents

1. [The Big Picture: Where Tokenization Fits in an LLM](#1-the-big-picture-where-tokenization-fits-in-an-llm)
2. [Evolution of Text Representation & Tokenizers](#2-evolution-of-text-representation--tokenizers-with-comparison-table)
3. [Deep Dive: Building a GPT-Style Byte-Pair Encoding (BPE) Tokenizer](#3-deep-dive-building-a-gpt-style-byte-pair-encoding-bpe-tokenizer-karpathy-minbpe-flow)
4. [Practical Engineering: Datasets, Vocabulary Size, & Domain Tuning](#4-practical-engineering-datasets-vocabulary-size-v--domain-tuning)
5. [Famous Quirks & Failure Modes of LLM Tokenization](#5-famous-quirks--failure-modes-of-llm-tokenization-inspired-by-karpathy)
6. [Common Beginner Misconceptions (Myth vs. Reality)](#6-common-beginner-misconceptions-myth-vs-reality-summary-table)
7. [Quick Reference & Next Steps](#7-quick-reference--next-steps)

---

## 1. The Big Picture: Where Tokenization Fits in an LLM

Before writing tokenizer code, it helps to know **where the tokenizer lives** in the full LLM lifecycle. A common beginner mistake is to think the tokenizer "learns" alongside the neural network. It does not.

### The end-to-end lifecycle (strict chronological order)

#### Stage 0 — Tokenizer Training (Before Neural Network Training)

- **What it is:** A **statistical frequency-counting algorithm** (for BPE: count adjacent symbol pairs, merge the most frequent).
- **What it is NOT:** Not a neural network. No weights, no gradients, no backpropagation, no attention.
- **Input:** A large, representative text corpus (the "tokenizer training mixture").
- **Output:** A **frozen artifact** consisting of:
  - a **vocabulary** (token string/bytes <-> integer ID)
  - a **merge table / rules** (how to build larger tokens from smaller ones)
- **Why "frozen":** Once model training starts, the tokenizer must stay fixed. Changing token IDs would change the meaning of every integer the model has already learned.

> [!note] Mental model
> The tokenizer is like the **alphabet + dictionary rules** agreed upon before the model goes to school. The model never renegotiates this dictionary during training.

#### Stage 1 — Pretraining (Base Model)

- **Objective:** **Next-token prediction** (autoregressive language modeling): given tokens $t_1, ..., t_n$, predict $t_{n+1}$.
- **Data:** Massive text corpora (web, books, code, papers, etc.), tokenized with the frozen tokenizer.
- **What the model learns from scratch:**
  - an **embedding matrix** $E \in \mathbb{R}^{V \times d_{\text{model}}}$ (one row per token ID)
  - **Transformer weights** (attention projections, feed-forward layers, layer norms, output head)
- **Key point:** The model discovers meaning by learning how token IDs behave in context. The ID itself is arbitrary; the learned vector is not.

#### Stage 2 — Supervised Fine-Tuning (SFT)

- **Data:** Curated **instruction-response pairs** (and often chat-formatted conversations).
- **What changes:** The same pretrained weights are further trained to follow instructions, use a desired format, adopt assistant behavior, and perform domain tasks.
- **Tokenizer impact:** Special/control tokens like `<|im_start|>`, `<|im_end|>`, or tool-call markers are commonly introduced here (or reserved earlier). If new tokens are added, the embedding matrix must be resized (see Section 3).

#### Stage 3 — Preference Alignment (DPO / RLHF / RL)

- **Data/signals:** Human or AI preference comparisons, reward models, or rule-based verifiers.
- **Goal:** Optimize for helpfulness, harmlessness, tone, reasoning quality, and policy compliance.
- **Methods (high level):**
  - **RLHF:** train a reward model from preferences, then optimize the policy with RL (e.g., PPO).
  - **DPO:** optimize directly from preference pairs without an explicit RL loop.
  - **RL / verifiers:** use task success signals (e.g., correct math/code) as rewards.

### The crucial mental model: IDs are fixed, representations evolve

When you type a prompt, the tokenizer converts text into a sequence of integer IDs:

```text
"Hello world"  ->  [15496, 995]   (example IDs; actual IDs depend on the tokenizer)
```

- The **token IDs stay fixed** for that input sequence. Token 15496 does not "become" another ID inside the network.
- What **does change** is the **vector representation** of each token at every layer:
  1. **Embedding lookup:** ID 15496 selects row 15496 from $E$, producing a vector $x_0 \in \mathbb{R}^{d_{\text{model}}}$.
  2. **Layer 1, 2, ..., L:** each Transformer layer transforms that vector using **self-attention** + **feed-forward** networks.
  3. **Contextualization:** the same token ID (e.g., "bank") ends up with different vectors in different sentences because attention mixes in information from surrounding tokens.

> [!tip] Think of it this way
> Token IDs are like **student roll numbers** (fixed). Their **understanding** (vector representation) changes as they read the rest of the sentence and pass through layers.

### Self-attention: bidirectional vs. causal

| Model type | Attention visibility | Typical use | Example |
|---|---|---|---|
| **Encoder-only** | **Bidirectional**: each token can attend to left and right context | Understanding/classification/embeddings | BERT |
| **Decoder-only** | **Causal/autoregressive**: each token can attend only to itself and previous tokens | Text generation / chat LLMs | GPT, Llama |
| **Encoder-decoder** | Encoder bidirectional, decoder causal with cross-attention to encoder | Seq2seq tasks (translation, summarization) | T5 |

The causal mask is what makes a GPT-style model generate one token at a time without "peeking" at future tokens.

### Positional information: where "order" comes from

Self-attention alone treats tokens like a set unless we inject position information.

| Concept | What it is | Where applied | Key property |
|---|---|---|---|
| **Positional Encoding (umbrella term)** | Any method that gives the model token order information | Depends on method | Without it, "dog bites man" and "man bites dog" look orderless to pure attention |
| **Sinusoidal Positional Encoding** | Fixed $\sin/\cos$ waves of different frequencies added to token embeddings at the input | Input embeddings (original Transformer) | Deterministic, no learned parameters, can extrapolate somewhat; absolute-position flavored |
| **RoPE (Rotary Position Embeddings)** | Rotates query ($Q$) and key ($K$) vector pairs by an angle proportional to token position | Inside attention (on $Q,K$) | Encodes **relative** position naturally in the attention dot product; widely used in modern LLMs |

Intuition:
- **Sinusoidal:** "stamp" each token with a position signal at the door.
- **RoPE:** "rotate" the direction of $Q$ and $K$ so that how far apart two tokens are affects how strongly they align.

## 2. Evolution of Text Representation & Tokenizers (With Comparison Table)

NLP has repeatedly traded off **vocabulary size**, **sequence length**, and **semantic flexibility**. Modern LLM tokenizers (BPE/Unigram) are the pragmatic middle ground.

### 2.1 Static Word Embeddings (Word2Vec — CBOW & Skip-gram)

**Idea:** Learn a dense vector for each word from co-occurrence patterns in large text.

- **CBOW (Continuous Bag of Words):** predict the center word from surrounding context words.
- **Skip-gram:** predict surrounding context words from the center word.
- **Training:** shallow neural network, typically with **negative sampling** (or hierarchical softmax) — much cheaper than a full Transformer.

**Why they were important:** They captured useful semantic geometry (`king - man + woman ≈ queen`).

**Why they fell short for LLMs:**

| Limitation | Why it matters |
|---|---|
| **One static vector per word type** | Cannot handle **polysemy**: "river **bank**" and "**bank** account" get the same vector. |
| **Out-of-vocabulary (OOV) words** | Unseen words, misspellings, new names, and rare forms have no vector. |
| **No contextual composition** | The representation doesn't change based on the sentence; there's no mechanism like self-attention over the whole sequence. |
| **Incompatible vector spaces** | You can't just "drop in" Word2Vec vectors into a Transformer LLM. The LLM's embedding space, scale, and dimensions are learned jointly with its own weights. |

> [!note]
> Static embeddings were a breakthrough for *word similarity*, but LLMs need *contextual* representations that depend on the full sequence.

### 2.2 Character-Level Tokenization

**Idea:** Tokenize text as characters (or bytes-as-characters). Vocabulary is tiny (e.g., ~256 byte symbols, or a few hundred Unicode chars).

**Pros**
- No unknown words.
- Can represent any string (especially at byte level).
- Simple vocabulary.

**Cons**
- **Very long sequences.** A 200-character sentence becomes ~200 tokens.
- Attention cost in standard Transformers scales as **$O(N^2)$** in sequence length $N$, so long sequences are expensive.
- The model must spend early layers learning to "spell" words before it can reason about them.

**Best use case:** niche settings, some research models, or as a conceptual baseline.

### 2.3 Naive Word / Regex-Split Tokenization (`re.split`)

**Idea:** Split on whitespace/punctuation with a regex, build a vocabulary of unique tokens (often sorted alphabetically), map each to an ID.

```python
import re

text = "Hello, world! Hello..."
tokens = re.split(r"([,.:;?_!\"()']|--|\s)", text)
tokens = [t for t in tokens if t and not t.isspace()]
vocab = {tok: i for i, tok in enumerate(sorted(set(tokens)))}
print(tokens)
print(vocab)
```

**Why it's a good educational stepping stone:** makes the "text -> IDs" idea concrete.

**Why it fails in production:**

- **Vocabulary bloat:** every distinct word/form ("run", "runs", "running") becomes its own token.
- **Lost structure:** naive splitting often drops or mishandles whitespace/indentation.
- **The `<|unk|>` bottleneck:** unseen words map to a single unknown ID, collapsing unrelated meanings:

```text
"cat"        -> 42
"dog"        -> 17
"flibbertig" -> <|unk|>
"quxzot"     -> <|unk|>   (same ID as a totally different unseen word!)
```

- **No morphological sharing:** "tokenization", "tokenize", "tokenizer" don't share subparts.

### 2.4 Modern Subword Tokenization (BPE, WordPiece, Unigram / SentencePiece)

**Idea:** Learn a vocabulary of subword units from data. Frequent words remain whole; rare/novel words decompose into known pieces.

```text
"unbelievably" -> ["un", "believ", "ably"]   (illustrative)
"ChatGPT"      -> ["Chat", "G", "PT"]        (illustrative)
```

**Why this is the sweet spot:**
- **No `<|unk|>` needed** with byte-level base vocab (BPE) or robust fallback.
- **Bounded vocabulary** (e.g., 32k–200k) with manageable sequence lengths.
- **Morphological reuse:** common roots/affixes/pieces are shared.
- **Works across domains:** names, code, URLs, and mixed-language text can be represented.

| Method | Core idea | Used by (examples) |
|---|---|---|
| **BPE (Byte-Pair Encoding)** | Iteratively merge most frequent adjacent pair | GPT-2/3/4, many open LLMs |
| **WordPiece** | Greedy subword selection optimizing likelihood-like objective | BERT family |
| **Unigram (SentencePiece)** | Starts large and prunes tokens to optimize a unigram LM objective; can treat space as a symbol | T5, Llama-family tokenizers (SentencePiece-based) |

> [!warning] "BPE tokenizer" is not one single spec
> Real tokenizers differ in pre-tokenization regex, byte handling, special tokens, and normalization. GPT-2, GPT-4 (`cl100k_base`), and GPT-4o (`o200k_base`) are all BPE-family but not identical.

### 2.5 Side-by-side comparison

| Approach | Granularity | Vocab Size | Unknown Word Handling | Sequence Length | Best Use Case |
|---|---|---:|---|---:|---|
| **Static word embeddings (Word2Vec)** | Whole words | Large (100k+ typical) | OOV problem (no vector) | Short | Legacy similarity features; not used as LLM input tokenizer |
| **Character-level** | Characters / bytes | Tiny (~256–1k) | None (all chars covered) | Very long | Research/niche; robust character modeling |
| **Naive word/regex split** | Whole words + punctuation | Unbounded / very large | `<|unk|>` bottleneck | Short | Teaching/demo only |
| **Subword (BPE/WordPiece/Unigram)** | Subwords (bytes up to words) | Medium (32k–200k+) | Rare words decompose; byte-level BPE can eliminate `<|unk|>` | Medium | Modern LLMs (best practical trade-off) |

## 3. Deep Dive: Building a GPT-Style Byte-Pair Encoding (BPE) Tokenizer (Karpathy `minbpe` Flow)

This section follows the core mechanics popularized by Andrej Karpathy's `minbpe`: start from bytes, count pairs, merge repeatedly, then add regex pre-tokenization and special tokens.

### 3.1 Strings, Unicode, and UTF-8 bytes

There are three levels to keep straight:

1. **Unicode code points** — abstract characters identified by numbers (`ord("🙂") == 128578`).
2. **Python strings (`str`)** — sequences of Unicode code points.
3. **UTF-8 bytes (`bytes`)** — the encoded representation used for storage/transport (values `0–255`).

```python
text = "Hi 🙂"
print(list(text))                 # ['H', 'i', ' ', '🙂']  (Unicode chars)
print([ord(ch) for ch in text])   # [72, 105, 32, 128578]  (code points)

b = text.encode("utf-8")
print(list(b))                    # [72, 105, 32, 240, 159, 153, 130] (bytes 0-255)
print(b.decode("utf-8"))          # "Hi 🙂"
```

**Why BPE starts from the 256 base bytes (`0–255`):**
- Every UTF-8 string is representable as bytes.
- Therefore the tokenizer can encode **any** language, emoji, symbol, or even malformed text (with a safe decode policy) without an `<|unk|>` token.
- The initial vocabulary is exactly: byte `0 -> 0`, byte `1 -> 1`, ..., byte `255 -> 255`.

> [!note]
> A "character-level" tokenizer over Unicode code points would need 150k+ base symbols. Byte-level base vocab keeps the base fixed at 256.

### 3.2 The BPE training loop (`train`)

**Core idea:** repeatedly find the most frequent adjacent pair of tokens and merge it into a new token.

#### Step A — Count adjacent pairs (`get_stats`)

```python
def get_stats(ids, counts=None):
    """Count frequencies of adjacent token pairs."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):  # consecutive pairs
        counts[pair] = counts.get(pair, 0) + 1
    return counts
```

#### Step B — Merge a pair everywhere (`merge`)

```python
def merge(ids, pair, idx):
    """Replace all occurrences of `pair` in `ids` with token id `idx`."""
    newids = []
    i = 0
    while i < len(ids):
        # if we match the pair, emit the new token
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids
```

#### Step C — Train: repeat until target vocab size

```python
def train(text, vocab_size, verbose=False):
    """Train a byte-level BPE tokenizer.

    Returns:
        merges: dict[(int,int), int]  pair -> new token id
        vocab:  dict[int, bytes]      token id -> bytes
    """
    assert vocab_size >= 256
    num_merges = vocab_size - 256

    # input text as raw bytes (0..255)
    ids = list(text.encode("utf-8"))

    merges = {}  # (int, int) -> int
    vocab = {idx: bytes([idx]) for idx in range(256)}  # base byte vocab

    for i in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break  # nothing left to merge
        # pick the pair with the highest count (break ties deterministically if desired)
        pair = max(stats, key=stats.get)
        idx = 256 + i
        ids = merge(ids, pair, idx)
        merges[pair] = idx
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
        if verbose:
            print(f"merge {i+1}/{num_merges}: {pair} -> {idx} ({vocab[idx]!r}) had {stats[pair]} occurrences")
    return merges, vocab
```

### 3.3 Worked toy trace: `"aaabdaaabac"`

We use a toy string so the merges are easy to see. Start with bytes (for ASCII, bytes == ordinals):

```text
text = "aaabdaaabac"
ids  = [97, 97, 97, 98, 100, 97, 97, 97, 98, 97, 99]
        a   a   a   b   d    a   a   a   b   a   c
```

**Initial pair counts:**
- `(97, 97)` "aa" -> 3 times (positions 0-1, 1-2, 5-6, 6-7? let's count carefully)
- `(97, 98)` "ab" -> 2
- `(98, 100)` "bd" -> 1
- `(100, 97)` "da" -> 1
- `(98, 97)` "ba" -> 1
- `(97, 99)` "ac" -> 1

The most frequent is `(97, 97)` with count 4? Let's be precise by running the logic mentally:
`a a a b d a a a b a c`
pairs: (a,a),(a,a),(a,b),(b,d),(d,a),(a,a),(a,a),(a,b),(b,a),(a,c)
so counts: (a,a)=4, (a,b)=2, (b,d)=1, (d,a)=1, (b,a)=1, (a,c)=1. **Winner: (97,97) -> 256** (let's call it `Z` = "aa").

**After merge 1 (pair (97,97) -> 256):**
```text
ids = [256, 97, 98, 100, 256, 97, 98, 97, 99]
       Z    a   b   d    Z    a   b   a   c
```

**Counts now:** (256,97)=2, (97,98)=2, (98,100)=1, (100,256)=1, (256,97)=2 (same as first), (98,97)=1, (97,99)=1.
So (256,97) "Z+a" = "aaa"? Wait - actual pairs: (Z,a),(a,b),(b,d),(d,Z),(Z,a),(a,b),(b,a),(a,c) -> (256,97)=2, (97,98)=2, rest 1. Tie. With `max`, Python keeps the first encountered; a real implementation may define tie-breaking. Let's assume we pick (256,97) -> 257 ("aaa").

**After merge 2 ( (256,97) -> 257 ):**
```text
ids = [257, 98, 100, 257, 98, 97, 99]
       aaa  b   d    aaa  b   a   c
```

**Counts:** (257,98)=2, (98,100)=1, (100,257)=1, (98,97)=1, (97,99)=1. Winner: (257,98) -> 258 ("aaab").

**After merge 3 ((257,98) -> 258):**
```text
ids = [258, 100, 258, 97, 99]
      "aaab" d  "aaab" a  c
```

Now no pair repeats. Training would stop being useful.

**What happened:** the tokenizer learned reusable chunks (`aa`, `aaa`, `aaab`) purely from frequency. On real corpora, this yields subwords like `ing`, `tion`, ` the`.

> [!tip] Key observation
> BPE is a **compression** algorithm repurposed for tokenization. Frequent patterns become single tokens.

### 3.4 Encode and decode

Encoding applies merges in the **same order** they were learned. Decoding concatenates bytes and turns them back into UTF-8.

```python
def get_pairs(ids):
    """Return the set of adjacent pairs present in ids."""
    return set(zip(ids, ids[1:]))

def encode(text, merges):
    """Encode a string into BPE token ids."""
    ids = list(text.encode("utf-8"))
    if len(ids) < 2:
        return ids
    while True:
        pairs = get_pairs(ids)
        # only consider pairs that exist in our merges
        candidate = {p: merges[p] for p in pairs if p in merges}
        if not candidate:
            break
        # apply the earliest-learned merge (lowest new id) first
        pair = min(candidate, key=candidate.get)
        ids = merge(ids, pair, candidate[pair])
    return ids

def decode(ids, vocab):
    """Decode token ids back into a string.

    Uses errors='replace' so invalid byte sequences don't crash decoding.
    """
    text_bytes = b"".join(vocab[idx] for idx in ids)
    return text_bytes.decode("utf-8", errors="replace")
```

**Why `errors="replace"` matters:** a model may generate an arbitrary sequence of token IDs (especially during early training or adversarial prompts). Some byte-token combinations can form invalid UTF-8. `errors="replace"` yields `�` instead of throwing, which is safer for demos and tooling.

#### End-to-end demo

```python
text = "aaabdaaabac"
merges, vocab = train(text, vocab_size=259, verbose=True)  # 3 merges

original_ids = list(text.encode("utf-8"))
encoded = encode(text, merges)
decoded = decode(encoded, vocab)

print("original bytes:", original_ids)
print("encoded ids:   ", encoded)
print("decoded text:  ", decoded)
print("same?", decoded == text)
print("compression:   ", len(original_ids), "->", len(encoded))
```

This is the minimal BPE heart. A production tokenizer wraps this with pre-tokenization, special tokens, and serialization.

### 3.5 Regex pre-tokenization (GPT-2 vs. GPT-4)

**Problem with raw BPE:** if you run BPE over the whole text at once, common words merge with adjacent punctuation depending on frequency. You might get separate tokens for `"dog."`, `"dog!"`, `"dog?"` — wasting vocabulary on superficial variants.

**Solution:** split text into chunks first using a regex, then run BPE **within each chunk** (never across chunk boundaries).

#### GPT-2-style pattern (conceptual)

GPT-2 uses a pattern that separates contractions, letters, numbers, punctuation, and whitespace:

```python
import regex as re  # pip install regex (supports \p{L}, \p{N})

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

#### GPT-4 `cl100k_base` / `o200k_base` pattern (conceptual)

GPT-4 improves handling (notably **number chunking** and case-insensitive contraction matching):

```python
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
```

Key differences to notice:
- `\p{N}{1,3}` groups digits in chunks of **up to 3** (GPT-4) instead of letting arbitrarily long numbers form one blob. This makes arithmetic more consistent (more on this in Section 5).
- Contractions are case-insensitive (`(?i:...)`).
- Whitespace/newline handling is more structured.

#### How pre-tokenization fits in

```python
def pretokenize(text, pattern):
    return re.findall(pattern, text)

# Training: count stats within each chunk
def get_stats_pretokenized(text, pattern):
    counts = {}
    for chunk in pretokenize(text, pattern):
        ids = list(chunk.encode("utf-8"))
        get_stats(ids, counts)
    return counts
```

> [!warning]
> Regex pre-tokenization is a major source of tokenizer behavior differences. Two BPE tokenizers with the same merge algorithm but different regexes will tokenize the same text differently.

### 3.6 Special tokens & vocabulary resizing

Special tokens are **control symbols** that are not learned from text merges but are added explicitly to the vocabulary.

Examples:
- `<|endoftext|>` — document separator / end of generation (GPT-style)
- `<|im_start|>`, `<|im_end|>` — chat message boundaries
- `<|pad|>`, `<|unk|>` — used in some tokenizer designs (byte-level BPE usually avoids `<|unk|>`)
- Tool/function-call markers (model-specific)

```python
special_tokens = {
    "<|endoftext|>": 100256,
    "<|im_start|>": 100257,
    "<|im_end|>": 100258,
}
# In encode/decode, special tokens must be matched and handled as atomic IDs.
```

**Important rules:**
- Special tokens should never be split by BPE merges.
- Their IDs must be reserved/unique in the vocab.
- The chat template and model must agree on the exact strings and IDs.

#### What happens if you add tokens later during fine-tuning?

If you add new domain or control tokens after pretraining:

1. **Resize the embedding matrix** (and LM head if untied): $V \to V + k$.
   - In PyTorch/HF: `model.resize_token_embeddings(new_vocab_size)`.
2. **Initialize the new rows.** Random init works, but a common practical trick is to initialize each new token's embedding as the **average of its constituent subword embeddings** (so the model starts from a reasonable place).
3. **Train** (at least SFT) so the model learns how to use the new tokens.

> [!warning] Don't add tokens casually
> New token rows are under-trained at first. If you add many tokens, expect to do meaningful continued training; otherwise the model may behave unpredictably when those tokens appear.

## 4. Practical Engineering: Datasets, Vocabulary Size ($V$), & Domain Tuning

Building a tokenizer that "works" is easy. Building one that is **efficient and fair across your target domains** is the real engineering work.

### 4.1 How tokenizer training data is curated

Tokenizer training data is **not chosen randomly**. It is a deliberately designed mixture.

**Common curation steps:**

1. **Define the target domain/language mix.** Match (or slightly overweight) what the model will see: web text, code, math, scientific papers, chat, multilingual data.
2. **Sample deliberately, not proportionally by raw size.** A giant noisy web crawl can drown out small but important domains (code, medical, low-resource languages).
3. **Upsample specialized domains.** If you care about medicine, legal text, or a specific language, increase its share so the tokenizer learns useful merges for it.
4. **Deduplicate and de-boilerplate.** Repeated templates (HTML chrome, nav bars, spam) can over-allocate merges to junk patterns.
5. **Normalize carefully (or not at all).** Over-normalization can destroy information (case, spacing, Unicode forms). Many GPT-style tokenizers keep text largely intact and rely on byte-level robustness.
6. **Measure on held-out text.** Evaluate the tokenizer on data it was *not* trained on.

#### Token fertility (compression ratio)

A key metric is **token fertility**: how many tokens a tokenizer needs to represent a unit of text.

Common forms:
- **tokens per word** (lower is usually better for that language/domain)
- **tokens per character/byte**
- **compression ratio**: $\frac{\text{bytes}}{\text{tokens}}$ (higher means more compact)

```python
def fertility_stats(text, encode_fn):
    ids = encode_fn(text)
    words = text.split()
    return {
        "tokens": len(ids),
        "words": len(words),
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
        "tokens_per_word": len(ids) / max(len(words), 1),
        "bytes_per_token": len(text.encode("utf-8")) / max(len(ids), 1),
    }
```

**Why it matters:** higher fertility means longer sequences for the same content -> more context consumed, higher latency/cost, and less effective context window.

> [!note]
> A tokenizer can look "good" on English and be wasteful on code, Hindi, or Arabic. Always measure fertility on your real target distribution.

### 4.2 The vocabulary size ($V$) trade-off

Choosing $V$ (vocab size) is a real systems decision.

#### The embedding parameter cost

The token embedding table has:

$$
\text{params}_{\text{embedding}} = V \times d_{\text{model}}
$$

If the LM head is **untied** (separate output projection), you pay roughly another $V \times d_{\text{model}}$:

$$
\text{params}_{\text{embedding+head (untied)}} \approx 2 \times V \times d_{\text{model}}
$$

(With **tied embeddings**, input and output share the same matrix, saving the extra $V \times d_{\text{model}}$.)

#### Concrete example

Let $d_{\text{model}} = 2048$:

| Vocab $V$ | Embedding params ($V \times d$) | Untied (embed + head) | What it means |
|---:|---:|---:|---|
| 32,000 | 65.5M | 131M | Cheap, but longer sequences |
| 100,000 | 204.8M | 409.6M | Balanced for larger models |
| 200,000 | 409.6M | 819.2M | Large parameter tax |

For a **0.5B–3B** model, a few hundred million extra embedding/head parameters is a big fraction of the budget. For a **7B–70B+** model, it's often worth paying for better compression.

#### The trade-off

| Smaller $V$ (e.g., 32k) | Larger $V$ (e.g., 100k–200k+) |
|---|---|
| Fewer embedding parameters | More embedding parameters (memory + compute on output layer) |
| Sequences are longer (more tokens per text) | Sequences are shorter (better compression) |
| More compute spent in attention over longer sequences | Less sequence-length pressure; faster/cheaper per text |
| Each token seen more often (denser training signal) | **Under-trained tail tokens**: rare tokens get few updates |
| Better fit for small models | Better fit for large models with capacity to spare |

> [!warning] Under-trained tail tokens
> If a token appears extremely rarely during pretraining, its embedding row gets few gradient updates. This can produce weird behavior ("glitch tokens") or brittle representations for rare symbols/names.

**Rule of thumb:**
- Small model / edge / limited memory: lean toward **32k–64k**.
- General-purpose medium/large LLM: **100k-ish** is common.
- Very large multilingual/multimodal systems: **150k–200k+** can pay off.

### 4.3 Case sensitivity & whitespace myths

#### Case sensitivity

`"the"`, `"The"`, `"tHe"`, and `"THE"` are **not** collapsed into one token ID in modern LLM tokenizers.

Why this is intentional:
- **Lossless round-tripping:** decoding must recover the original text exactly (including case).
- **Semantics differ by context:** `us` (pronoun) vs. `US` (country), `go` (verb) vs. `Go` (programming language/board game name), `march` vs. `March`.
- **Format matters:** code, acronyms, proper nouns, and prompts are case-sensitive.

```python
# Illustrative (IDs will vary by tokenizer)
samples = ["the", "The", "tHe", "THE"]
# A real tokenizer will often produce different IDs for these forms.
```

**How the model learns they're related:** during pretraining, the Transformer sees these forms in overlapping contexts and learns embedding/attention weights that make their representations behave similarly when appropriate.

#### Whitespace

Whitespace is not "thrown away" by good tokenizers. Spaces (and often leading-space + word chunks) are encoded as tokens.

- `" hello"` (leading space) is often a *different* token than `"hello"`.
- Indentation (`"    "` vs. `"  "`) matters a lot for code.
- Newlines are tokens too.

This is why tokenization quality directly affects code generation and formatting.

> [!note]
> The goal of tokenization is usually **lossless representation** of the original string, not normalization into a canonical form.

## 5. Famous Quirks & Failure Modes of LLM Tokenization (Inspired by Karpathy)

Many "LLM is dumb" moments are actually **tokenization artifacts**. The model sees token IDs, not characters.

### 5.1 Why LLMs struggle to spell words or reverse strings

Humans see `Strawberry` as letters. A tokenizer may see a few chunks:

```text
"Strawberry"  -> ["Str", "aw", "berry"]   (illustrative)
```

The model doesn't natively operate on characters; it operates on those token IDs. So questions like:
- "How many r's are in Strawberry?"
- "Reverse the string 'strawberry'"
- "What is the 5th letter?"

require character-level reasoning over a representation that is not character-aligned.

**Why reversal is hard:** to reverse a string, the model must unpack tokens into characters, reverse, then re-pack — all inside a learned next-token predictor.

> [!tip]
> If a task is character-sensitive, ask the model to use code, or give the string in a spaced format (`S t r a w b e r r y`).

### 5.2 Why LLMs struggle with simple arithmetic

Numbers are tokenized as strings, not as numeric values. The chunking can be inconsistent across tokenizers:

```text
"123456"  -> ["123", "456"]      (3-digit grouping, illustrative)
"12345"   -> ["123", "45"]       (leftover chunk)
"98"      -> ["98"]
"99"      -> ["99"]              (or sometimes different splits)
```

Consequences:
- The same "kind" of number can be split differently depending on length.
- Digit boundaries don't align with place value the way humans write arithmetic.
- The model must learn arithmetic patterns over token chunks, not over digits.

This is why LLMs can be oddly better at some number problems than others and why tool use (calculator/code) is preferred for reliable math.

### 5.3 Why GPT-2 struggled with Python indentation compared to GPT-4

Python is indentation-sensitive. GPT-2's tokenizer was not optimized for code/whitespace the way later tokenizers were.

- GPT-2 could represent spaces inefficiently (e.g., breaking runs of spaces into awkward chunks), making indentation costly and noisy.
- GPT-4-era tokenizers (`cl100k_base` / `o200k_base`) better handle whitespace patterns, so indentation and code structure consume fewer, more consistent tokens.

**Effect:** worse tokenization -> longer code sequences, weaker indentation patterns, more formatting errors.

> [!note]
> Tokenizer quality is a hidden factor in coding-model performance.

### 5.4 Why non-English scripts often suffer higher token fertility and cost

If a tokenizer's training data/merges are dominated by English, common English words become single tokens, while other scripts get fragmented into many small byte/subword pieces.

```text
English:    "internationalization" -> maybe 1-3 tokens
Some other: "..." (same meaning)    -> may become many more tokens
```

Impacts:
- **Higher cost** (more tokens billed/processed)
- **Smaller effective context** (the same content uses more of the window)
- **Worse latency**
- **Potentially weaker performance** (model has less room/context per idea)

This is a fairness and product-quality issue, not just an efficiency issue.

### 5.5 Trailing-space and prompt-boundary sensitivity

Because leading/trailing spaces attach to tokens, these can tokenize differently:

```text
"hello"
" hello"
"hello "
" hello "
```

Small formatting changes can change token boundaries and occasionally nudge model behavior. This also shows up with:
- trailing spaces at end of prompts
- different newline endings
- JSON/code formatting variants

### 5.6 "Glitch tokens" (e.g., `SolidGoldMagikarp`)

A famous failure mode occurs when there is a **mismatch between tokenizer training data and LLM pretraining data**.

**How it happens (simplified):**
1. A token exists in the tokenizer vocabulary (it was present in the tokenizer's training corpus / merge construction).
2. That token is rare, absent, or weirdly distributed in the model's actual pretraining data.
3. The model's embedding for that token is poorly learned (under-trained).
4. When the token appears, the model can behave erratically: evasive outputs, bizarre completions, or unstable behavior.

`SolidGoldMagikarp` became a well-known example in the GPT-2/early GPT era: a token that existed but was linked to odd training-data artifacts.

> [!warning] Practical lesson
> Tokenizer and model training corpora should be aligned. Also audit rare/long-tail tokens, especially when importing or extending a tokenizer.

### 5.7 Other common tokenization gotchas

| Gotcha | What happens | Why |
|---|---|---|
| **`<|endoftext|>` in user text** | Can confuse boundaries or trigger odd behavior if mishandled | It's a control token, not normal text |
| **Partial UTF-8 / invalid bytes** | Decode errors or replacement chars | Byte sequences may not form valid UTF-8 |
| **Language/script switches** | Token boundaries get less efficient | Merges learned mostly in one domain don't transfer perfectly |
| **Long repeated characters** | Can split into surprising chunks | Depends on merges/regex rules |
| **Code identifiers with mixed case/symbols** | More tokens than expected | `_`, camelCase, and symbols create boundaries |

## 6. Common Beginner Misconceptions (Myth vs. Reality Summary Table)

| Myth | Reality |
|---|---|
| **"The tokenizer is a neural network that understands word meanings."** | The tokenizer (BPE/WordPiece/Unigram) is a **deterministic preprocessing algorithm** built from statistics (frequency counts / probability models). It does not understand meaning. Meaning emerges later in the LLM's learned embeddings and Transformer weights. |
| **"Unknown words get added to the vocabulary dynamically while chatting."** | The vocabulary and merge rules are **frozen** after tokenizer training. At inference time, unseen words are decomposed into existing subwords/bytes. With byte-level BPE, there is no true `<|unk|>`; any string can be represented. |
| **"Token IDs are assigned alphabetically or by word length."** | Base bytes are fixed (0–255), but learned BPE token IDs are assigned in **merge-learning order** (the next frequent pair gets the next ID). Special tokens are assigned explicit reserved IDs. Order is not alphabetical and not by word length. |
| **"Case sensitivity was removed in modern tokenizers."** | Most modern LLM tokenizers are **case-preserving**. `"the"`, `"The"`, and `"THE"` can map to different IDs. This preserves meaning and enables lossless decoding; the model learns their relationships from context. |
| **"Token IDs change as they pass through self-attention layers."** | Token IDs are **fixed integers** for the input sequence. What changes is each token's **hidden vector representation** as attention and feed-forward layers contextualize it. The output layer maps final vectors back to scores over the same fixed vocabulary IDs. |

> [!tip] One-line summary
> **Tokenizer = fixed rules for text <-> IDs. Model = learned meaning over those IDs.**

---

## 7. Quick Reference & Next Steps

### Minimal BPE cheat sheet

```text
1. UTF-8 encode text -> bytes in [0..255]
2. Count adjacent pairs
3. Merge most frequent pair -> new token ID (256, 257, ...)
4. Repeat until vocab_size is reached
5. Encode: apply merges in learned order
6. Decode: concatenate token bytes -> UTF-8 (errors="replace")
```

### Practical checklist when building your own tokenizer

- [ ] Start with a **byte-level base** (256 tokens) for full coverage.
- [ ] Choose a **pre-tokenization regex** (GPT-2/GPT-4 style) before training merges.
- [ ] Train on a **representative, deduplicated domain mixture**.
- [ ] Measure **token fertility** on held-out English, code, and target languages/domains.
- [ ] Pick $V$ based on model size and latency/cost goals.
- [ ] Reserve and handle **special tokens** as atomic symbols.
- [ ] Save both `vocab` and `merges` (and the regex/special-token config) for exact reproducibility.
- [ ] Test round-trip: `decode(encode(text)) == text` (for valid UTF-8 inputs).

### Suggested repo layout (for a from-scratch BPE project)

```text
.
├── README.md                  # this guide (publish-ready)
├── tokenizer/
│   ├── __init__.py
│   ├── base.py                # shared helpers
│   ├── basic_bpe.py           # byte-level BPE (no regex)
│   └── regex_bpe.py           # GPT-style regex + BPE
├── data/
│   └── sample.txt
├── scripts/
│   ├── train.py
│   ├── encode.py
│   └── decode.py
└── tests/
    └── test_roundtrip.py
```

### Further reading / references

- Andrej Karpathy, **`minbpe`** — minimal, educational BPE implementation (the flow this guide follows).
- Andrej Karpathy, *"Let's build the GPT Tokenizer"* (video/lecture) — excellent intuition for quirks and design choices.
- OpenAI `tiktoken` tokenizer behavior (`cl100k_base`, `o200k_base`) for production reference points.
- SentencePiece / Unigram LM paper & implementation for the non-BPE subword alternative.

---

> [!success] You now have the mental model
> If you remember only three things: (1) the tokenizer is a frozen pre-neural step, (2) BPE learns merge rules over bytes to balance vocab size and sequence length, and (3) token IDs are fixed while their contextual vectors evolve through the Transformer — you understand the core of how LLMs read text.
