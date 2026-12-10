---
title: "PEFT Notes (1): Freeze the Model, Attach Only Notes"
date: 2026-12-10T15:30:00+09:00
description: "Notes on PEFT, which freezes a pretrained model and trains only small modules. Covers where Adapter, LoRA, Prompt Tuning and Prefix Tuning attach, and what to actually use in practice"
tags: ["DL", "DeepLearning", "PyTorch"]
draft: false
---
## Introduction

I heard about both fine-tuning and LoRA once each in lectures. But after a while, not much of it stuck. So I'm writing this post to sort out PEFT properly once.

It got long, so I split it into two parts. This part only covers why PEFT is needed, where the four main methods attach, and what to actually use. Following the tensor shapes and computing the forward and backward passes by hand comes in Part 2.

## What's wrong with retraining a big model all the way through?

Say there's a set of lecture notes that seniors who took the same professor's class have handed down and added to over several years. It covers almost everything in the course. But this year the professor says some parts will go deeper. The notes as they are won't be enough, and writing new ones from scratch would waste everything the seniors built up.

A pretrained model is these notes. The surest way to fit it to a new task is to copy the whole notebook and rewrite it from start to finish, and that's full fine-tuning. The problem is how big a desk you need to do the rewriting.

For inference, each parameter only needs 2 bytes for its weight (FP16). For training, you also have to hold the gradient, the two values Adam keeps track of, and a precise master copy, which comes to about 16 bytes. For a 7B model, it works out like this.

|  | Per parameter | 7B model |
| --- | --- | --- |
| Inference | 2 bytes | About 14GB |
| Full fine-tuning | About 16 bytes | About 112GB |

Training memory is 8 times that of inference. On top of that, every new task adds another full 7B copy. Exactly where the 16 bytes come from is traced in Part 2.

## Then why not just freeze part of it?

The easiest way to cut memory is to freeze most of the weights. Frozen parameters aren't updated, so they only need their 2-byte weight. But which part you freeze matters.

![Comparing what is trained in full fine-tuning, partial freezing and PEFT](./image/01.en.svg)

Training only the final classifier head and freezing everything else is called partial freezing. In notebook terms, you leave the earlier chapters alone and only rewrite the summary at the end. If the parts the professor wants to go deeper on are in the earlier chapters, there's nothing you can do.

PEFT (Parameter-Efficient Fine-Tuning) also freezes all the weights. The difference is that it **attaches new small modules in places that also reach into the earlier layers' computation, and trains only those**. It's like leaving the seniors' notes untouched and sticking my own note wherever something needs fixing, so notes stuck in the earlier chapters can change the earlier layers' representations too.

If you train just 1% of a 7B model, that's 7 billion × 2 bytes + 70 million × 16 bytes = 14GB + 1.12GB, about 15GB. 112GB drops to 15GB, and all you need to store per task is the small module. The memory for saving intermediate forward-pass values (activations) isn't included here, and apparently that doesn't shrink much even with PEFT.

## Where should the small modules go?

The four main PEFT methods differ only in where they attach the small module. But that difference in placement decides inference speed, training stability, and what model sizes they work well on. In notebook terms: a note slipped between chapters, a sticky note next to a sentence, a note on the first page, and a note at the start of every chapter.

![Where the four methods attach in a Transformer layer](./image/02.en.svg)

### What if you slip a note between layers?

**Adapter (Houlsby et al., 2019)** inserts one small module after the Attention and one after the FFN in every Transformer layer. The module is a bottleneck that shrinks the dimension and then expands it again. For BERT-base, it shrinks 768 dimensions to 64 and then brings them back to 768.

The module starts out adding nothing, so before training its output is identical to the original model. The downside is speed. There's one more step between layers that every inference has to pass through, and because of the nonlinear function (ReLU) in the middle, it can't be merged into the original weights and removed even after training. A note slipped between chapters has to be flipped past every time you read.

![Structure of the Adapter bottleneck module](./image/03.en.svg)

### What if you put a sticky note next to the sentence?

**LoRA (Hu et al., 2021)** doesn't edit the weight W directly. It learns the amount to change, ΔW, separately and adds it to W. The sentence in the notes stays as it is and a sticky note goes next to it.

But learning ΔW in full would be the same size as W, so nothing would be saved. So ΔW is written as the product BA of two small matrices. For a single 768 × 768 weight, it works out like this.

| How the change is written | Numbers to train |
| --- | --- |
| ΔW in full (768 × 768) | 589,824 |
| B (768 × 8) and A (8 × 768) | 12,288 |

You only need to train 2.08%. The 8 in the middle is called the rank r. This works thanks to the assumption that a pretrained model already knows most of what it needs, so there are only a few directions to change. It's like notes that already cover almost everything, with only a few topics to fix.

The reason LoRA is so widely used is inference speed. After training, W + BA can be added ahead of time and combined into a single matrix (merging), and the merged matrix is the same size as W, so **inference is exactly as fast as the original model**. If you leave it unmerged, you can keep one base model and swap in just the A and B for each task.

![LoRA side path and merging after training](./image/04.en.svg)

### What if you put a note on the first page?

If you put "Tell me whether the following review is positive or negative" in front of a chatbot's input, the weights stay the same but what it does changes. That's because the sentence tokens look at the instruction in front through Attention and change their own representations. **Prompt Tuning (Lester et al., 2021) finds this instruction through training instead of having a person choose it.**

A word has to be picked from the vocabulary, which isn't differentiable. So instead of words, it trains the vectors themselves. These vectors are called virtual tokens (a soft prompt), and about 20 of them go at the very front of the input. For BERT-base, only 20 × 768 = 15,360 values need training.

It trains the fewest values, but its weakness is clear too. The only place the virtual tokens enter directly is the first layer's input, so they reach deeper layers only indirectly, through the frozen layers in between. That's why it doesn't work well on small models, and the paper says it only caught up with full fine-tuning once the model passed billions of parameters.

![How Prompt Tuning's virtual tokens pass through the layers](./image/05.en.svg)

### What if you put a note at the start of every chapter?

**Prefix Tuning (Li & Liang, 2021) is the method that tackles Prompt Tuning's weakness head-on.** Instead of attaching only in front of the input, it attaches trained vectors directly in front of the Key and Value in the Attention of every layer.

In Attention, the Key decides "how much to look at each token," and the Value decides "what to take when it looks." Prefix Tuning can set these two separately in every layer, so it affects deep layers directly. That's why it works well even on small models.

The catch is that training the vectors directly is unstable, so the paper apparently trained them by producing the vectors through a small MLP. Once training is done, the MLP is thrown away and only the resulting vectors are kept.

![How Prefix Tuning attaches in front of the Key and Value](./image/06.en.svg)

## So which one should you use?

I lined up the four methods attached to a single BERT-base. Adapter uses a bottleneck of 64, LoRA uses r = 8 on query and value, and the two prompt-based ones are counted with 20 virtual tokens.

|  | Adapter | LoRA | Prompt Tuning | Prefix Tuning |
| --- | --- | --- | --- | --- |
| Where it attaches | After Attention and FFN in every layer | Side path next to the weight | Very front of the input | In front of Key and Value in every layer |
| Trainable parameters | 2,379,264 | 294,912 | 15,360 | 368,640 |
| Inference speed | Slower | Unchanged once merged | Slower by the added input length | Slower by the added Key/Value length |
| Weakness | Inference latency | Settings like r have to be chosen | Weak on small models | Unstable if trained directly |

All four have in common that the big model is frozen and only small modules are trained. In practice, people usually start with LoRA. It keeps inference speed intact, and it's also the simplest to attach.

## How do you attach it in code?

With Hugging Face's peft library it only takes a few lines. Here's an example of attaching LoRA to a BERT classification model.

```py
from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

config = LoraConfig(
    r=8,                                # rank: the size between the two small matrices
    lora_alpha=16,                      # strength of what gets added, usually 1~2x r
    target_modules=["query", "value"],  # which layers to attach to; names differ by model
    lora_dropout=0.1,
    task_type="SEQ_CLS",                # also trains the classification head
)
model = get_peft_model(model, config)
model.print_trainable_parameters()      # prints the number and ratio of trainable parameters

# after training, merge into W + BA and use it like the original model
merged = model.merge_and_unload()
```

Counting it myself, even LoRA's 294,912 plus the classification head's 1,538 is under 0.3% of all of BERT-base. There are really just three things to decide. r usually starts at 8, lora\_alpha is set to 1\~2 times r, and target\_modules is filled in after checking the model's layer names (query, value for BERT; q\_proj, v\_proj for Llama).

The learning rate is apparently set higher than for full fine-tuning (usually around 2e-5), at about 1e-4 to 3e-4. Because far fewer values are being trained, they barely move with a small learning rate.

## Wrapping up

1. Why is full fine-tuning so heavy? Training takes about 16 bytes per parameter, so a 7B model needs 112GB, 8 times inference (14GB).
2. Can't you just freeze part of it? Partial freezing that trains only the head can't fix the earlier layers. PEFT freezes everything but attaches small modules in places that also reach the earlier layers, so even a 7B model can be trained in about 15GB.
3. How do the four methods differ? In where they attach. Adapter goes between layers, LoRA next to the weights, Prompt Tuning at the very front of the input, and Prefix Tuning in front of the Key and Value in every layer.
4. Why does LoRA split the matrix in two? Writing the change as the product of two small matrices means training only 2.08% for a 768 × 768 weight.
5. Why does everyone start with LoRA? Once it's merged into the original weights after training, inference is as fast as the original model.
6. Why is Prompt Tuning weak on small models? It only touches the first layer's input directly, so its effect on deep layers is only indirect. Prefix Tuning fixes this by attaching to every layer.

From now on I plan to remember it all with one question: where does the note go? Between chapters, a sticky note next to the sentence, the first page, the start of every chapter. Why each method was designed that way, and how the numbers actually move, I'll follow by hand in Part 2.

Reference: Codeit AI Engineering course PEFT lecture, jjaegii, ["PEFT: Parameter-Efficient Fine-Tuning"](https://jjaegii.tistory.com/34) (공부 메모장, 2024), Houlsby et al., "Parameter-Efficient Transfer Learning for NLP" (2019), Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021), Lester et al., "The Power of Scale for Parameter-Efficient Prompt Tuning" (2021), Li & Liang, "Prefix-Tuning: Optimizing Continuous Prompts for Generation" (2021)
