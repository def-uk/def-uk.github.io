---
title: "Building a Summarizer with Transformers (2): Assembly, Training, Generation"
date: 2026-11-27T17:14:00+09:00
description: "A Summarizer class assembled with nn.Transformer and its mask arguments, teacher forcing that shifts the target by one, the end token, and a generation loop that writes the summary one token at a time"
tags: ["DL", "DeepLearning", "PyTorch"]
draft: false
---
## Introduction

In the [previous post](https://def-uk.github.io/log/deep-learning/transformer-summarizer/01-design-attention) I decided what architecture a Transformer summarizer should have and built its parts one by one. But once I knew the parts, I got stuck again at "so how do you train it?". I'd heard in the lecture code that decoder_input_ids is the target shifted by one, but I couldn't explain why it has to be shifted.

This post assembles the parts into a Summarizer class, trains it on (article, summary) pairs, and goes as far as generating a summary one token at a time with the trained model.

## What the previous post settled

So you can follow along without the previous post, here's only what's needed.

Picture a reporter writing a summary. The reporter keeps the article spread out on the desk and writes the summary one word at a time from the start. So I chose an encoder+decoder architecture: an encoder that sees the article in both directions reads it, and a decoder that sees only what came before writes the summary. Attention appears in three places.

| Attention | Query (looking) | Key, Value (looked at) | Mask |
| --- | --- | --- | --- |
| ① Encoder self | article | article | article padding |
| ② Decoder self | summary | summary | future (+ summary padding) |
| ③ Cross | summary | article (encoder output) | article padding |

PAD is the blank added to even out batch lengths, and the future mask hides later tokens that haven't been written yet. The padding mask always blocks PAD on the looked-at side (Key). On top of that come position embeddings, which tell each token its position, and the FFN, which processes information token by token.

## How do the parts connect?

PyTorch's `nn.Transformer` already contains the encoder and decoder layers with the ①②③ attentions and FFNs inside. Add embeddings (token + position) in front and an `lm_head` that turns vectors into scores over the V vocabulary words at the end, and you have a summarizer.

![Summarizer structure](./image/01.en.svg)

The top row is the encoder reading the article, the bottom row the decoder writing the summary. The only link between them is the arrow carrying the encoder's final output (memory) down into the decoder's ③. The article spread out on the reporter's desk is this memory.

```py
import torch
import torch.nn as nn

class Summarizer(nn.Module):
    def __init__(self, V, D=256, nhead=8, n_layers=3, max_len=512, pad=0):
        super().__init__()
        self.pad = pad
        self.tok_emb = nn.Embedding(V, D, padding_idx=pad)   # token lookup table
        self.pos_emb = nn.Embedding(max_len, D)              # position lookup table
        self.transformer = nn.Transformer(
            d_model=D, nhead=nhead,
            num_encoder_layers=n_layers, num_decoder_layers=n_layers,
            dim_feedforward=4 * D, dropout=0.1, batch_first=True)
        self.lm_head = nn.Linear(D, V)                       # vector -> scores over V words

    def embed(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.tok_emb(ids) + self.pos_emb(pos)          # (B, T, D)

    def forward(self, src_ids, tgt_ids):
        src_pad = (src_ids == self.pad)                       # (B, T_src) article PAD
        tgt_pad = (tgt_ids == self.pad)                       # (B, T_tgt) summary PAD
        T = tgt_ids.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                       device=src_ids.device), diagonal=1)   # future mask
        h = self.transformer(
            self.embed(src_ids), self.embed(tgt_ids),
            src_key_padding_mask    = src_pad,   # ① encoder self: article PAD
            tgt_mask                = causal,    # ② decoder self: future
            tgt_key_padding_mask    = tgt_pad,   # ② decoder self: summary PAD
            memory_key_padding_mask = src_pad)   # ③ cross: the looked-at side is the article
        return self.lm_head(h)                                 # (B, T_tgt, V)
```

### Read the mask arguments by their names

`nn.Transformer` has six mask arguments, and this model uses four. The names all look alike, so at first I tried to put the summary's PAD into `src_key_padding_mask`.

Reading the names as a rule sorted it out. src is the article, tgt is the summary, memory is the encoder output. A name ending in `key_padding_mask` blocks PAD positions, and a plain `mask` blocks Query–Key position pairs.

| Argument | What goes in | Which attention |
| --- | --- | --- |
| src_key_padding_mask | article PAD | ① |
| tgt_mask | future mask | ② |
| tgt_key_padding_mask | summary PAD | ② |
| memory_key_padding_mask | article PAD | ③ |

The last row is the key one. ③'s looked-at side is the article, so the article's PAD goes in a second time. The future mask `causal` uses `triu(..., diagonal=1)` to set only the part above the diagonal to True, hiding only later tokens.

### Following the shapes with numbers

Reading the class alone didn't tell me how the tensors change, so I plugged in numbers: 2 articles, article length 5, summary length 3, D = 256, vocabulary V = 4,000.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| src_ids | (2, 5) | article token ids |
| tgt_ids | (2, 3) | summary token ids |
| embed(src_ids) | (2, 5, 256) | ids to vectors, position added |
| encoder output memory | (2, 5, 256) | one vector per article token |
| decoder output h | (2, 3, 256) | one vector per summary token |
| lm_head(h) | (2, 3, 4000) | next-word scores at each summary position |

The final (2, 3, 4000) is, for each summary position, the score of each of the 4,000 words being the next word. That's what gets graded during training.

## Why shift the target summary by one?

Say the target summary is [gov, budget, hike]. The decoder's job is to predict the next word at every position. So a start token `<s>` goes in front of the decoder input, and an end token `</s>` goes at the end of the target. The input ends up shifted one position behind the target.

![Shifted input in teacher forcing](./image/02.en.svg)

| Position | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Decoder input | `<s>` | gov | budget | hike |
| Target | gov | budget | hike | `</s>` |

Position 0 sees only `<s>` and predicts "gov"; position 3 sees `<s> gov budget hike` and predicts `</s>`. **One target sentence becomes four next-word questions answered at once.** This is called teacher forcing, because whatever the model produced earlier, the next position's input is the correct answer.

This also showed me why the future mask is essential. The whole target goes in, so without the mask position 0 could just copy "gov" from the next slot.

The lecture code's decoder_input_ids was exactly this shifted input. The start token differs by model, though. BART uses `</s>` and T5 uses PAD as the start token; the `<s>` in this post is just a choice that makes it easier to explain.

```py
# Written for a single target summary. In practice these are batch tensors.
dec_in = [BOS] + summary_ids      # [<s>, gov, budget, hike]   decoder input
labels = summary_ids + [EOS]      # [gov, budget, hike, </s>]  target

logits = model(src_ids, dec_in)                    # (B, T, V)
loss = F.cross_entropy(logits.reshape(-1, V),      # (B*T, V)
                       labels.reshape(-1),         # (B*T,)
                       ignore_index=PAD)           # PAD positions are not graded

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`ignore_index=PAD` leaves the PAD positions of the target summary out of grading. Whatever comes out at those positions doesn't affect the loss.

### Why add an end token?

The `</s>` at the end of the target is also something to predict: "the summary ends here". Without it the model never learns to stop, and during generation it keeps writing until the maximum length or repeats itself.

## How do you write a summary without the answer?

After training there's no target. Start from `<s>`, pick the next token from the last position's scores, append it and feed it back in, and repeat until `</s>` comes out.

```py
@torch.no_grad()
def summarize(model, src_ids, max_len=64):
    model.eval()
    out = [BOS]                                   # start with just <s>
    for _ in range(max_len):
        dec_in = torch.tensor([out])              # (1, current length)
        logits = model(src_ids, dec_in)           # (1, current length, V)
        next_id = logits[0, -1].argmax().item()   # next token from the last position's scores (greedy)
        if next_id == EOS:                        # stop at the end token
            break
        out.append(next_id)                       # append and feed back in
    return out[1:]                                # return without <s>
```

![Training vs generation](./image/03.en.svg)

Here's why only the last position is used. If the input is `<s> gov budget`, three positions come out, but the first two predict "gov" and "budget", which are already written. The new information is only at the last position, which predicts the word after "budget".

### How do training and generation differ?

Same model, but it runs quite differently.

|  | Training | Generation |
| --- | --- | --- |
| Target summary | yes | no |
| Decoder input | the whole target, shifted by one | tokens made so far, appended one by one |
| Computation | all positions at once | one token at a time, repeated |
| Weights | change via `backward()` and `step()` | don't change |

At first I thought `eval()` and `no_grad()` freeze the weights. The weights don't change during generation because `backward()` and `step()` are never called. `eval()` turns off dropout, and `no_grad()` skips gradient computation to save memory and time.

The loop above is greedy: it picks the single highest score. Options like `num_beams=4` turn it into beam search, which grows several candidate sentences together. It's also wasteful, since every step reruns the encoder. Real libraries compute memory once and also cache the decoder's earlier computations (KV cache).

## Wrapping up

This post, too, regrouped as questions in order.

1. How do the parts connect? Embedding → nn.Transformer → lm_head. The only link between encoder and decoder is memory → ③.
2. The mask arguments? src is the article, tgt the summary, memory the encoder output. `key_padding_mask` blocks PAD, `mask` blocks position pairs.
3. What goes into the decoder? The target shifted by one. One sentence answers many next-word questions at once (teacher forcing).
4. Why is the future mask essential? The whole target goes in, so without it the model copies.
5. Why add the end token? So the model learns to stop.
6. How does generation work? Pick one token at a time from the last position's scores and append it.
7. How do training and generation differ? Whether there's a target, all at once vs one at a time, and whether the weights change.

I'm going to remember it as "training shifts the target and does it all at once; generation appends what it wrote, one at a time". In the [next post](https://def-uk.github.io/log/deep-learning/transformer-summarizer/03-bart-t5) I look at why this Summarizer struggles when trained from random weights, and how BART and T5 solved that.

Reference: Codeit AI Engineering course, NLP lectures; PyTorch documentation, `nn.Transformer`
