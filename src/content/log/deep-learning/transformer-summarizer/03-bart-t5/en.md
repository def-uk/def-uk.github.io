---
title: "Building a Summarizer with Transformers (3): What BART and T5 Solved"
date: 2026-11-27T17:15:00+09:00
description: "Why training from scratch fails, how BERT, BART and T5 pretrain and what their decoders take in and write, how they differ from the original Transformer, and what happened when I fine-tuned KoBART myself"
tags: ["DL", "DeepLearning", "PyTorch"]
draft: false
---
## Introduction

I originally wanted to write one post covering the Transformer, BART and T5. When I sat down to write it, I couldn't even explain the Transformer's architecture, so in the two earlier posts ([choosing the architecture and attention](https://def-uk.github.io/log/deep-learning/transformer-summarizer/01-design-attention), [assembly, training, generation](https://def-uk.github.io/log/deep-learning/transformer-summarizer/02-train-generate)) I built a summarization model myself. Now I'm back to BART and T5, which is what I meant to write about.

Having built one, I had two questions. If the architecture is the same, why not just train the model I built? And on the same skeleton, what did BART and T5 choose differently? At the end I fine-tuned KoBART myself to check the answer.

## What the two earlier posts built

So you can follow along without the earlier posts, here's only what's needed.

Picture a reporter writing a summary. The reporter keeps the article spread out on the desk and writes the summary one word at a time from the start. So I chose an encoder+decoder architecture: an encoder that sees the article in both directions reads it, and a decoder that sees only what came before writes the summary. Attention appears in three places: article to article (①), summary to summary (②), and summary to article, the cross-attention (③).

Assembled in PyTorch, this is the Summarizer. It adds a learned position table to the token embeddings, passes through `nn.Transformer`, and ends with an `lm_head` that scores every vocabulary word. Training uses teacher forcing. The decoder input is the target shifted by one, and each position predicts the next token.

| Position | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Decoder input | `<s>` | gov | budget | hike |
| Target | gov | budget | hike | `</s>` |

Grading uses cross-entropy, and PAD positions are left out with `ignore_index`. The `</s>` at the end of the target teaches the model to stop. Generation starts from `<s>`, picks and appends the next token one at a time, and stops when `</s>` comes out.

## Why not just train it from scratch?

The Summarizer starts from random weights. That leaves far too much to learn from a few thousand (article, summary) pairs: word meanings, grammar, and what matters in an article. **It has to learn the language and the summarizing task at the same time, from little data.**

It's like handing someone who doesn't know the language a few thousand articles and summaries and telling them to learn to summarize. Typical results, I read, are near-identical summaries for every article, repeated words, or grammatical summaries that have nothing to do with the article.

BART and T5's answer was simple. Pretrain the same encoder+decoder architecture on a large amount of unlabeled text first. The language is learned first, and the summary data only has to teach summarizing.

## How do you make training pairs without labels?

Training needs (input, target) pairs. How do you make pairs from text nobody wrote summaries for?

The answer is to deliberately corrupt a sentence and use it as the input, with the original sentence as the target. Pairs appear without anyone labeling anything, and the same training code still works. I compared how BERT, BART and T5 pretrain using one sentence, "shipping is really fast".

![BERT, BART and T5 pretraining](./image/01.en.svg)

| Model | Input | Predicts | How |
| --- | --- | --- | --- |
| BERT (encoder only) | shipping is [MASK] fast | really | one word at the masked spot |
| BART | `shipping is <mask> fast` | `shipping is really fast </s>` | decoder rewrites the whole sentence |
| T5 | `shipping is <extra_id_0> fast` | `<extra_id_0> really <extra_id_1> </s>` | decoder writes only the blanks |

At first I thought BERT gets no answer to learn from. BERT is graded against the original word at the masked spot too. It just has no decoder, so it can predict only one word per [MASK]. BART and T5 write their answers with a decoder, so one blank can hold several words.

T5's `<extra_id_0>` is a tag meaning "blank number 0". The decoder writes the tag followed by the blank's content, and the next tag `<extra_id_1>` marks where blank 0 ends. With several blanks, the tags are what tell you which content belongs to which blank.

```txt
Input:   shipping is <extra_id_0> fast <extra_id_1> I'm happy
Output:  <extra_id_0> really <extra_id_1> so <extra_id_2> </s>
```

### Why did BART and T5 set different puzzles?

Both write their answers with a decoder. The difference is what they're asked to write.

T5 writes only the blanks, so its targets are short. Only about 15% of a long text is masked, so training is cheap and the same budget covers more text. The T5 paper also compared rewriting the whole sentence and found similar performance, with writing only the masked parts being cheaper to train, I read.

BART rewrites the whole sentence, so it costs more. In return it practices writing complete, fluent sentences a lot. Reading damaged text and writing complete text resembles reading a long article and writing a short summary.

T5 also takes tasks differently. It puts the task name in as text, like "summarize: article", into the encoder. Classification works the same way: feed in "sentiment: shipping is really fast" and it answers "positive" in text. Every task is fitted into one format: text in, text out.

## What does T5's decoder take in and write?

What held me up longest with T5 was the decoder side. Since a sentence with holes goes into the encoder, I assumed a similar sentence goes into the decoder. It doesn't. The decoder input is just the target shifted by one, exactly as with the Summarizer.

![T5 decoder input and output](./image/02.en.svg)

| Position | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Decoder input | `<pad>` | `<extra_id_0>` | really | `<extra_id_1>` |
| Target | `<extra_id_0>` | really | `<extra_id_1>` | `</s>` |

The loss covers all four positions. Not only "really" but the tags and `</s>` are targets too. Intact tokens like "shipping is" and "fast" are in neither the decoder input nor the target.

The start token is `<pad>`. T5's vocabulary has no token meaning "start", so it reuses the existing id-0 `<pad>` as the start signal. This leading `<pad>` is not treated as padding. The decoder looks at it normally and predicts `<extra_id_0>` from it.

So does it never learn "shipping is ... fast"? The decoder doesn't write those words, but the gradient from predicting "really" flows back through ③ cross-attention into the encoder, so the representations of "shipping is" and "fast" are updated too. And each sentence is masked in different places, so in other sentences "fast" gets masked and becomes a target.

### Side by side with BART's decoder

BART's decoder input is also the target shifted by one. But because the target is the whole sentence, the decoder rewrites even the intact tokens.

![BART decoder input and output](./image/03.en.svg)

I first drew this figure with 4 slots, like `</s> shipping is really fast`, and then fixed it. The BART tokenizer adds `<s>` and `</s>` around the sentence, so the target becomes `<s> shipping is really fast </s>`. Shift that by one and put the start token `</s>` in front, and the decoder input becomes 5 slots starting with `</s> <s>`.

Seeing them side by side showed me why T5 felt unfamiliar. T5 **understands like BERT and writes like GPT.** The encoder sees the full context in both directions, and the decoder writes the answer one token at a time. Both BART and T5 are general models pretrained by restoring damaged text; summarizing is learned afterwards by fine-tuning.

## How does T5 know positions?

The Summarizer and BART use a position table, looking up one vector per position number and adding it. The table has a fixed number of rows, so a 700-token article has no rows to look up in a 512-row table.

T5 has no such table. Instead of "gov is at position 3", it adds distance information like "gov is 2 slots before budget" to the attention scores.

![T5 relative position bias](./image/04.en.svg)

```py
scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)    # (B, T_q, T_k)
scores = scores + rel_bias                           # (T_q, T_k), row i col j = learned value for distance j - i
scores = scores.masked_fill(mask, float('-inf'))
weights = scores.softmax(dim=-1)
```

At first I thought this value is added to the weights after softmax. That would break each row summing to 1. Adding it to the scores lets softmax turn everything into ratios on its own. It's the same place where masking changes blocked scores to −∞.

The same distance gets the same value, so "the word right before" is treated the same anywhere in the sentence. Real T5 groups distances into 32 buckets with a learned value per bucket, and farther distances get wider buckets. Since it's not a table that needs one row per sentence position, the length limit is looser too.

## How does it differ from the original Transformer?

The skeleton is the same, but putting the details side by side showed quite a few differences.

|  | Original Transformer | BART | T5 |
| --- | --- | --- | --- |
| Position information | fixed sin/cos pattern | learned position table | per-distance-bucket value added to scores |
| FFN activation | ReLU | GELU | ReLU (GEGLU in mT5) |
| Normalization | LayerNorm | LayerNorm | RMSNorm |
| Normalization position | after each step | after each step | before each step |
| Divide by √d_k | yes | yes | no |
| Pretraining | none | restore the whole document | restore only masked spans |
| Loss function | cross-entropy + label smoothing | cross-entropy | cross-entropy |

At first I thought different models would mean different loss functions. All three use plain cross-entropy; what differs is **what they give as the target**. BART uses the whole original document, T5 only the masked spans.

The normalization position is a one-line difference in code.

```py
x = norm(x + attn(x))   # after each step: original Transformer, BART
x = x + attn(norm(x))   # before each step: T5
```

With normalization in front, as in T5, the input x is added through to the next layer without passing through normalization. I read that this keeps training steadier even with deep stacks. Instead of dividing by √d_k, T5 initializes the Query weights small, which keeps the scores from growing.

## What happens when I fine-tune KoBART?

Does keeping the skeleton and only switching the starting point to pretrained weights really help? I checked with KoBART (`gogamza/kobart-base-v2`).

I kept the experiment small. From the news-article summarization data we got for a course assignment, I trained on 3,000 examples for just 1 epoch and graded summaries of 100 validation articles. On a Mac Studio (MPS), 375 steps took about 100 seconds.

The config files matched the table above. KoBART uses GELU and a learned position table; mT5 uses GEGLU and 32 distance buckets. The decoder start token was `</s>` (id 1) for KoBART and `<pad>` (id 0) for mT5.

Article token counts had a median of 406 and a maximum of 940. Cutting inputs at 512 tokens lost the tail of 25.9% of articles. That's how much the position table's row limit bites on real data.

```py
import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

tok = AutoTokenizer.from_pretrained("gogamza/kobart-base-v2")
model = BartForConditionalGeneration.from_pretrained("gogamza/kobart-base-v2").to("mps")
EOS, PAD = tok.eos_token_id, tok.pad_token_id

def encode(text, max_len):
    ids = tok(text, add_special_tokens=False)["input_ids"][: max_len - 1]
    return ids + [EOS]                      # tokens + </s>, truncated if long

# Batching: articles are right-padded with PAD, targets (labels) with -100
# input_ids, attention_mask, labels = collate([...])

opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
for input_ids, attention_mask, labels in train_loader:
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                labels=labels)              # shifts by one inside; cross-entropy without -100
    out.loss.backward()
    opt.step(); opt.zero_grad()

summary_ids = model.generate(input_ids=..., attention_mask=...,
                             num_beams=4, max_new_tokens=128,
                             no_repeat_ngram_size=3)
```

Pass just the labels and the model does the rest itself: it shifts the target by one with `</s>` in front, and it computes cross-entropy leaving out the `-100` positions. The `dec_in` and `ignore_index` I wrote by hand for the Summarizer are all inside this.

I graded with ROUGE. The widely used `rouge_score` package keeps only English letters and digits by default, so Korean scores 0. I counted by whitespace-separated words instead.

### Loss went down, so why didn't ROUGE-1?

These are results on 100 validation articles. Target summaries average 29.5 words.

|  | Before fine-tuning | After fine-tuning |
| --- | --- | --- |
| Validation loss | 7.49 | 1.45 |
| ROUGE-1 | 28.97 | 27.54 |
| ROUGE-2 | 16.36 | 14.93 |
| ROUGE-L | 22.04 | 24.48 |
| Output length (avg. words) | 64.1 | 20.2 |

Training loss dropped sharply, from an average of 3.81 over the first 25 steps to 1.76 at step 50. I took it that, already knowing the language, the model quickly picked up just how to summarize.

But ROUGE-1 actually went down a little. Looking at the outputs before fine-tuning explained it. BART, pretrained on restoration, nearly rewrites the input article before it learns to summarize. Copying the first 64 words of the article on average, it's bound to overlap a lot with the target.

|  | Text (translated from Korean) |
| --- | --- |
| Target | Renault Samsung signed an MOU with LG Chem on the 31st to cooperate on reusing used and retired batteries as energy storage systems (ESS); Renault Samsung will supply used batteries from its EV "SM3 Z.E." and LG Chem plans to use them to develop new ESS. |
| Before fine-tuning | Renault Samsung Motors and LG Chem will cooperate on a new business reusing used and retired EV batteries as energy storage systems (ESS). |
| After fine-tuning | Renault Samsung said on the 31st that it signed an MOU with LG Chem and agreed to cooperate on a new business reusing used and retired domestic EV batteries as energy storage systems (ESS). |

The output before fine-tuning is nearly the article's first sentence, while after fine-tuning it writes a new summary sentence including the date and the MOU. ROUGE only counts overlapping words, so an output that copies the article still scores well. I had to read the outputs instead of trusting the numbers.

The fine-tuned summaries averaging 20.2 words, shorter than the targets, probably cost ROUGE points too. More data and epochs, or tuning `length_penalty` and `min_new_tokens`, I've left for next time. I also haven't yet compared it side by side with the Summarizer trained from random weights.

## Wrapping up

This post, too, regrouped as questions in order.

1. What if I just train the model I built? It has to learn the language and summarizing at once from little data, so it easily fails.
2. How do you make training pairs without labels? A corrupted sentence as input, the original as target.
3. How is this different from BERT? BERT predicts one word at the masked spot; BART and T5 write the answer with a decoder.
4. How do BART and T5 differ? BART rewrites the whole sentence; T5 writes only the blanks.
5. What goes into T5's decoder? The target shifted by one, `<pad> <extra_id_0> really <extra_id_1>`. Intact tokens never go in.
6. How does T5 know positions? Instead of a position table, it adds distance values to the scores before softmax.
7. And versus the original Transformer? Same loss; different activation, normalization, position information and pretraining target.
8. What happened when I fine-tuned KoBART? In 100 seconds of training, output that copied the article turned into summary sentences. Don't judge by ROUGE alone; read the outputs.

After writing all three, I can answer my original question in one sentence. Build a summarizer with a Transformer yourself and you end up with the same skeleton as BART and T5; the difference is where you start. For BART versus T5, I'm going to remember "rewriting vs filling in the blanks".

Reference: Codeit AI Engineering course, NLP lectures; Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension" (2019); Raffel et al., "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer" (2019)
