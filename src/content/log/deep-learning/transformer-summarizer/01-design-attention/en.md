---
title: "Building a Summarizer with Transformers (1): Choosing the Architecture and Attention"
date: 2026-11-27T17:13:00+09:00
description: "What if I built a summarization model myself? Why encoder+decoder, the three attentions and their masks, computing scores and √d_k, −∞ masking, position embeddings and the FFN"
tags: ["DL", "DeepLearning", "PyTorch"]
draft: false
---
## Introduction

In the lecture we covered Seq2Seq, Attention, the Transformer, BERT and GPT. Q, K and V were familiar words. But when I tried to write one post covering the Transformer, BART and T5, I couldn't even explain the architecture. If someone had asked "so what are the scores, exactly?", I couldn't have answered.

So I narrowed it down to one question. **What if I built a summarization model with a Transformer myself?** I worked through what that needs, one piece at a time, and I'm keeping the parts I got wrong.

This is a three-part series. This post picks the architecture and builds its parts (attention, masks, position information, FFN). The [next post](https://def-uk.github.io/log/deep-learning/transformer-summarizer/02-train-generate) assembles the parts, trains the model and generates summaries, and the [last post](https://def-uk.github.io/log/deep-learning/transformer-summarizer/03-bart-t5) looks at what BART and T5 solved.

## What architecture should a summarizer have?

It's a model that takes a long article and outputs a short summary. A Transformer gives three choices: encoder-only like BERT, decoder-only like GPT, or both, like the original Transformer.

What made it click for me was picturing a reporter writing a summary. The reporter reads the whole article, keeps it spread out on the desk, and writes the summary one word at a time from the start. While reading, they move freely back and forth through the article, but while writing they can't know the next word they haven't written yet.

That gives two conditions. The article should be read while seeing both directions, and the summary should be written while seeing only what came before. An **encoder+decoder architecture**, with the encoder doing the first job and the decoder the second, matches this scene exactly.

### How many vectors does the encoder pass on?

At first I thought the encoder hands over a single vector summarizing the whole article. That's how RNN seq2seq worked before attention. Feed a 5-token article into a Transformer encoder and you get 5 vectors back. In shapes, (B, 5, D) goes in and (B, 5, D) comes out.

Squeezing everything into one vector loses more information the longer the article is. It's like reading the article, keeping a one-line note and putting the article away. A Transformer encoder leaves the article spread out on the desk.

### Can't GPT summarize?

Give GPT "[article] Summary:" and it continues from there. It does summarize. The catch is the decoder's future mask. Each decoder token can see only itself and the tokens before it.

![Encoder vs decoder masks](./image/01.en.svg)

So if the article goes into a single decoder sequence, the tokens of the first sentence are built without knowing the rest of the article. Article tokens in an encoder see both directions. The last token, "Summary:", does see the whole article, so GPT can summarize, but the encoder is better at reading the article.

I had the mask direction backwards at first. I said it hides the lower-left triangle, but the lower left and the diagonal are what stays visible; what's hidden is the upper right (the future). That's why the code uses `torch.triu(..., diagonal=1)` to set only the part above the diagonal to True.

## Where are the attentions, and how many?

This architecture has attention in three places.

![The three attentions](./image/02.en.svg)

| Attention | Query (looking) | Key, Value (looked at) | Mask |
| --- | --- | --- | --- |
| ① Encoder self | article | article | article padding |
| ② Decoder self | summary | summary | future (+ summary padding) |
| ③ Cross | summary | article (encoder output) | article padding |

② checks "what have I written so far?", and ③ takes that and asks "where in the article should I look?". ③'s Query is the summary token vector after ②, so it already carries information from the words written before it.

There are two kinds of masks. The padding mask stops tokens from looking at the blanks (PAD) added to even out lengths, and the future mask stops them from looking at later tokens that haven't been written yet.

### Even article-to-article attention needs a mask

Articles go in as a batch. When lengths differ, the shorter one gets PAD to match the shape.

```txt
Article A: [gov, has, raised, its, budget]   → length 5
Article B: [rain, fell, hard, PAD, PAD]      → length 3, 2 PADs
```

Without a mask, "rain" in article B would also spread weight onto the two meaningless PAD slots. So ① needs a padding mask too.

### Why doesn't cross-attention have a future mask?

At first I put a future mask on ③ as well. Going back to why the future mask exists showed me I was wrong. When generating a summary, the next word doesn't exist yet. Seeing information during training that won't exist during generation is cheating, so it gets hidden.

The article is different. The reporter can look at the last paragraph even while writing the first word of the summary. So ③ only needs a padding mask for the article's PAD. Remembering that the padding mask always blocks **PAD on the looked-at side (Key)** makes the table fall into place.

## So what are the scores?

Attention runs in three steps. Score how well the Query matches each Key (scores), turn the scores into ratios that sum to 1 (softmax), and mix the Values by those ratios.

I worked out just the "budget" position by hand for the summary [start, gov, budget], with vector length d = 2.

| Token | Key | Dot product with "budget"'s Query [1, 2] |
| --- | --- | --- |
| start | [0, 1] | 2 |
| gov | [1, 1] | 3 |
| budget | [2, 0] | 2 |

Divide the scores [2, 3, 2] by √2 and apply softmax, and you get about [0.25, 0.50, 0.25]. The output at the "budget" position is the three tokens' Values mixed at these ratios.

![Score, weight, mix](./image/03.en.svg)

In practice every Query–Key pair is computed at once, giving a (T_q, T_k) score table. Row i, column j is how much token i looks at token j.

### Q @ K doesn't multiply

My first attempt at the scores code was `Q @ K`. Check the shapes and it's (T_q, d) @ (T_k, d), which doesn't multiply. K has to stand up as (d, T_k), but on a 3-D tensor with a batch axis, `K.T` flips every axis. `transpose(-2, -1)` swaps only the last two.

```py
scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # (B, T_q, d) @ (B, d, T_k) = (B, T_q, T_k)
```

### Why divide by √d_k?

A dot product adds up d products, so the score grows as d grows. I ran 100,000 dot products of random vectors with mean-0, variance-1 components for each d.

| d | Std before dividing | After dividing by √d |
| --- | --- | --- |
| 2 | 1.43 | 1.01 |
| 64 | 8.00 | 1.00 |
| 512 | 22.68 | 1.00 |

The standard deviation grows with √d, and dividing by √d brings it back to about 1.

Large scores make softmax pile onto one side. [2, 3, 2] becomes [0.21, 0.58, 0.21] after softmax, but the same scores times 8, [16, 24, 16], become [0.0003, 0.9993, 0.0003]. It effectively looks at one token, and nudging the scores barely changes the weights, so the gradient gets close to 0. That's why we divide by √d_k to keep the scores at a steady size.

![Softmax saturation as scores grow](./image/04.en.svg)

d_k is the length of one vector, not the sentence length. With multiple heads it's the length of one head, so with d_model 256 and 8 heads you divide by √32.

### Masked spots get −∞, not 0

A mask changes the scores at blocked positions so their weight after softmax is 0. So what should they be changed to? Softmax puts e^x on each score to get the ratios, and e^0 = 1, so 0 doesn't block anything.

[2, 3, 0] becomes [0.26, 0.71, 0.04] after softmax, so 0.04 leaks into the blocked spot. [2, 3, −∞] gives e^(−∞) = 0, so it's blocked exactly: [0.27, 0.73, 0].

![Masking with 0 vs −∞](./image/05.en.svg)

Here's the finished function.

```py
import torch
import math

def attention(Q, K, V, mask=None):
    # Q: (B, T_q, d)   K, V: (B, T_k, d)   mask: True = block
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)    # 1. scores (B, T_q, T_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))  # blocked spots get -inf
    weights = scores.softmax(dim=-1)                      # 2. ratios, sum to 1 over the Key axis
    out = weights @ V                                     # 3. mix (B, T_q, d)
    return out, weights
```

Softmax runs over the last axis because one Query splits its ratio among the Keys. The padding mask has shape (B, T_k), so `unsqueeze(1)` turns it into (B, 1, T_k) and applies it to every Query row.

## How does it know the order?

Look at the function again: there's no token order information anywhere. I fed [gov, has, raised, its, budget] in reverse, and "gov"'s encoder output was the same up to the last decimal places. Scores come only from dot products, and softmax and the weighted sum don't care about the order they add things in.

For summarization that's fatal. "The government sued the company" and "The company sued the government" use the same words with opposite meanings. So position information is added to the token embeddings before attention.

Here I use learned position embeddings, the same as BART. Each position number is looked up in a table like a token. The original Transformer uses a fixed sin/cos pattern, and T5 adds the distance between tokens to the attention scores, which the [last post](https://def-uk.github.io/log/deep-learning/transformer-summarizer/03-bart-t5) covers.

```py
tok_emb = nn.Embedding(V, D, padding_idx=PAD)   # token lookup table
pos_emb = nn.Embedding(MAX_LEN, D)              # position lookup table (0 ~ MAX_LEN-1)
x = tok_emb(x_ids) + pos_emb(torch.arange(T))   # (B, T, D)
```

The position table has only MAX_LEN rows, so longer inputs can't go in. That's why the tokenizer cuts them with `truncation=True`. This was why BERT accepts only 512 tokens and KoBART only 1,024.

## What does the FFN do?

Every Transformer layer has an FFN after the attention. If attention gathers information from other tokens, the FFN processes what was gathered, one token at a time. It doesn't mix tokens.

```py
ffn = nn.Sequential(nn.Linear(D, 4 * D), nn.ReLU(), nn.Linear(4 * D, D))   # (B, T, D) -> (B, T, D)
```

An encoder layer is ① → FFN, and a decoder layer is ② → ③ → FFN. After each step the input is added back and LayerNorm is applied.

## Wrapping up

Looking back, this post followed a few questions in order.

1. What architecture should a summarizer have? A bidirectional encoder reads the article, and a decoder that sees only what came before writes the summary.
2. How many vectors does the encoder pass on? One per token, all of them.
3. Can't GPT do it? It can, but early article tokens don't know what comes later.
4. How many attentions, and which masks? Three. The padding mask goes by the looked-at side, and cross-attention has no future mask.
5. What are the scores? The Q–K dot product table, `Q @ K.transpose(-2, -1)`.
6. Why divide by √d_k? Large scores make softmax pile up and the gradient vanishes.
7. Why −∞ for blocked spots? e^0 = 1, so 0 doesn't block.
8. How does it know the order? Attention doesn't, so position embeddings are added.
9. The FFN? It processes the gathered information token by token.

I'm going to remember attention as "score, turn into ratios, mix", and masks as "seeing during training what won't exist during generation is cheating". In the [next post](https://def-uk.github.io/log/deep-learning/transformer-summarizer/02-train-generate) I put these parts together, train the model and generate summaries.

Reference: Codeit AI Engineering course, NLP lectures; Vaswani et al., "Attention Is All You Need" (2017)
