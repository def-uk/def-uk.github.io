---
title: "Transformer로 요약 모델 만들기(2): 조립, 학습, 생성"
date: 2026-11-27T17:14:00+09:00
description: "부품을 nn.Transformer로 조립한 Summarizer 클래스와 마스크 인자, 정답을 한 칸 미는 teacher forcing과 끝 토큰, 한 토큰씩 요약을 뽑는 생성 루프"
tags: ["DL", "DeepLearning", "PyTorch"]
draft: false
---
## 들어가며

[앞 글](https://def-uk.github.io/log/deep-learning/transformer-summarizer/01-design-attention)에서 Transformer로 요약 모델을 만든다면 어떤 구조여야 하는지 정하고, 그 부품을 하나씩 만들었다. 근데 부품을 알고 나니 "그래서 학습은 어떻게 시키는데?"에서 다시 막혔다. 강의 코드에서 decoder_input_ids가 정답을 한 칸 민 거라는 말은 들었는데, 왜 밀어야 하는지는 설명하지 못했다.

이번 글은 부품을 조립해 Summarizer 클래스를 만들고, (기사, 요약) 쌍으로 학습시키고, 학습된 모델로 요약을 한 토큰씩 뽑는 데까지 간다.

## 앞 글에서 정한 것

앞 글을 안 읽었어도 따라올 수 있게 필요한 것만 추려 둔다.

요약하는 기자를 떠올리면 쉽다. 기자는 기사를 책상에 펼쳐 둔 채 요약문을 앞에서부터 한 단어씩 쓴다. 그래서 기사는 앞뒤를 모두 보는 인코더가 읽고, 요약문은 앞쪽만 보는 디코더가 쓰는 인코더+디코더 구조를 골랐다. Attention은 세 군데 있다.

| Attention | Query (보는 쪽) | Key, Value (보이는 쪽) | 마스크 |
| --- | --- | --- | --- |
| ① 인코더 Self | 기사 | 기사 | 기사 패딩 |
| ② 디코더 Self | 요약 | 요약 | 미래 (+ 요약 패딩) |
| ③ 교차 | 요약 | 기사 (인코더 출력) | 기사 패딩 |

PAD는 배치 길이를 맞추려고 붙인 빈칸이고, 미래 마스크는 아직 안 쓴 뒤 토큰을 가린다. 패딩 마스크는 늘 보이는 쪽(Key)의 PAD를 막는다. 여기에 토큰 위치를 알려 주는 위치 임베딩과, 토큰마다 정보를 가공하는 FFN이 붙는다.

## 부품을 어떻게 이어 붙일까

PyTorch의 `nn.Transformer`에는 인코더와 디코더 층, 그 안의 ①②③ Attention과 FFN이 이미 다 들어 있다. 앞에 임베딩(토큰 + 위치)을, 뒤에 벡터를 어휘 V개의 점수로 바꾸는 `lm_head`를 붙이면 요약 모델이 된다.

![Summarizer 구조](./image/01.ko.svg)

윗줄은 기사를 읽는 인코더, 아랫줄은 요약을 쓰는 디코더다. 두 줄을 잇는 건 인코더 최종 출력(memory)이 디코더의 ③으로 내려가는 화살표 하나다. 기자가 책상에 펼쳐 둔 기사가 이 memory다.

```py
import torch
import torch.nn as nn

class Summarizer(nn.Module):
    def __init__(self, V, D=256, nhead=8, n_layers=3, max_len=512, pad=0):
        super().__init__()
        self.pad = pad
        self.tok_emb = nn.Embedding(V, D, padding_idx=pad)   # 토큰 번호표
        self.pos_emb = nn.Embedding(max_len, D)              # 위치 번호표
        self.transformer = nn.Transformer(
            d_model=D, nhead=nhead,
            num_encoder_layers=n_layers, num_decoder_layers=n_layers,
            dim_feedforward=4 * D, dropout=0.1, batch_first=True)
        self.lm_head = nn.Linear(D, V)                       # 벡터 -> 어휘 V개의 점수

    def embed(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.tok_emb(ids) + self.pos_emb(pos)          # (B, T, D)

    def forward(self, src_ids, tgt_ids):
        src_pad = (src_ids == self.pad)                       # (B, T_src) 기사 PAD
        tgt_pad = (tgt_ids == self.pad)                       # (B, T_tgt) 요약 PAD
        T = tgt_ids.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                       device=src_ids.device), diagonal=1)   # 미래 마스크
        h = self.transformer(
            self.embed(src_ids), self.embed(tgt_ids),
            src_key_padding_mask    = src_pad,   # ① 인코더 Self: 기사 PAD
            tgt_mask                = causal,    # ② 디코더 Self: 미래
            tgt_key_padding_mask    = tgt_pad,   # ② 디코더 Self: 요약 PAD
            memory_key_padding_mask = src_pad)   # ③ 교차: 보이는 쪽이 기사
        return self.lm_head(h)                                 # (B, T_tgt, V)
```

### 마스크 인자는 이름으로 읽는다

`nn.Transformer`에는 마스크 인자가 여섯 개 있고, 여기서는 네 개를 쓴다. 이름이 다 비슷해서 처음엔 `src_key_padding_mask`에 요약 쪽 PAD를 넣으려 했다.

이름을 규칙으로 읽으니 풀렸다. src는 기사, tgt는 요약, memory는 인코더 출력이다. 뒤에 `key_padding_mask`가 붙으면 PAD 자리를 막고, 그냥 `mask`면 Query와 Key의 자리 쌍을 막는다.

| 인자 | 넣는 것 | 어느 Attention |
| --- | --- | --- |
| src_key_padding_mask | 기사 PAD | ① |
| tgt_mask | 미래 마스크 | ② |
| tgt_key_padding_mask | 요약 PAD | ② |
| memory_key_padding_mask | 기사 PAD | ③ |

마지막 줄이 핵심이다. ③의 보이는 쪽이 기사라서 기사 PAD를 한 번 더 넣는다. 미래 마스크 `causal`은 `triu(..., diagonal=1)`로 대각선 위만 True로 만들어 뒤쪽 토큰만 가린다.

### 모양을 숫자로 따라가 보기

클래스만 읽어서는 텐서가 어떻게 변하는지 감이 안 와서 숫자를 넣어 봤다. 기사 2개, 기사 길이 5, 요약 길이 3, D = 256, 어휘 V = 4,000이다.

| 텐서 | 모양 | 뜻 |
| --- | --- | --- |
| src_ids | (2, 5) | 기사 토큰 번호 |
| tgt_ids | (2, 3) | 요약 토큰 번호 |
| embed(src_ids) | (2, 5, 256) | 번호를 벡터로, 위치도 더함 |
| 인코더 출력 memory | (2, 5, 256) | 기사 토큰마다 벡터 하나 |
| 디코더 출력 h | (2, 3, 256) | 요약 토큰마다 벡터 하나 |
| lm_head(h) | (2, 3, 4000) | 요약 자리마다 다음 단어 점수 |

마지막 (2, 3, 4000)은 요약의 자리마다 어휘 4,000개 각각이 다음 단어일 점수다. 학습에서 채점하는 게 이 값이다.

## 정답 요약을 왜 한 칸 밀어 넣을까

정답 요약이 [정부, 예산, 증액]이라고 하자. 디코더가 할 일은 매 자리에서 다음 단어를 맞히는 거다. 그래서 디코더 입력 맨 앞에 시작 토큰 `<s>`를 붙이고, 정답 끝에는 끝 토큰 `</s>`를 붙인다. 입력이 정답보다 한 칸씩 뒤로 밀린 모양이 된다.

![teacher forcing으로 한 칸 민 입력](./image/02.ko.svg)

| 자리 | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 디코더 입력 | `<s>` | 정부 | 예산 | 증액 |
| 맞혀야 할 정답 | 정부 | 예산 | 증액 | `</s>` |

0번 자리는 `<s>`만 보고 "정부"를, 3번 자리는 `<s> 정부 예산 증액`을 보고 `</s>`를 맞힌다. **정답 문장 하나로 다음 단어 맞히기 4문제를 한 번에 푸는 거다.** 이걸 teacher forcing이라고 한다. 앞에서 모델이 뭘 냈든 다음 자리 입력에는 정답을 넣어 주기 때문이다.

여기서 미래 마스크가 왜 꼭 필요한지도 보였다. 정답을 통째로 넣으니 안 막으면 0번 자리가 옆 칸의 "정부"를 보고 베끼면 끝이다.

강의 코드의 decoder_input_ids가 바로 이 한 칸 민 입력이었다. 다만 시작 토큰은 모델마다 다르다. BART는 `</s>`를, T5는 PAD를 시작 토큰으로 쓰고, 이 글의 `<s>`는 설명하기 쉽게 정한 것이다.

```py
# 정답 요약 하나를 기준으로 썼다. 실제로는 배치 텐서다.
dec_in = [BOS] + summary_ids      # [<s>, 정부, 예산, 증액]   디코더 입력
labels = summary_ids + [EOS]      # [정부, 예산, 증액, </s>]  맞혀야 할 정답

logits = model(src_ids, dec_in)                    # (B, T, V)
loss = F.cross_entropy(logits.reshape(-1, V),      # (B*T, V)
                       labels.reshape(-1),         # (B*T,)
                       ignore_index=PAD)           # PAD 자리는 채점 안 함

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`ignore_index=PAD`는 요약 정답에 붙은 PAD 자리를 채점에서 뺀다. 그 자리에서 무슨 값이 나오든 손실에 영향이 없다.

### 끝 토큰은 왜 붙일까

정답 끝의 `</s>`도 맞혀야 할 정답이다. "여기서 요약이 끝난다"를 맞히는 문제다. 이게 없으면 모델은 멈추는 법을 못 배워서, 생성할 때 최대 길이까지 계속 쓰거나 같은 말을 반복한다.

## 정답 없이 요약은 어떻게 쓸까

학습이 끝나면 정답이 없다. `<s>`에서 시작해서, 마지막 자리 점수로 다음 토큰을 고르고, 그걸 붙여 다시 넣기를 `</s>`가 나올 때까지 반복한다.

```py
@torch.no_grad()
def summarize(model, src_ids, max_len=64):
    model.eval()
    out = [BOS]                                   # 처음엔 <s>만
    for _ in range(max_len):
        dec_in = torch.tensor([out])              # (1, 현재 길이)
        logits = model(src_ids, dec_in)           # (1, 현재 길이, V)
        next_id = logits[0, -1].argmax().item()   # 마지막 자리 점수로 다음 토큰 (greedy)
        if next_id == EOS:                        # 끝 토큰이면 멈춤
            break
        out.append(next_id)                       # 붙여서 다시 넣기
    return out[1:]                                # <s> 빼고 반환
```

![학습과 생성 비교](./image/03.ko.svg)

마지막 자리만 쓰는 이유는 이렇다. 입력이 `<s> 정부 예산`이면 출력도 세 자리가 나오는데, 앞 두 자리가 맞히는 "정부", "예산"은 이미 써 둔 단어다. 새 정보는 "예산 다음 단어"를 맞히는 마지막 자리에만 있다.

### 학습과 생성은 뭐가 다를까

같은 모델인데 돌리는 방식이 꽤 달랐다.

|  | 학습할 때 | 생성할 때 |
| --- | --- | --- |
| 정답 요약 | 있음 | 없음 |
| 디코더 입력 | 정답을 한 칸 밀어 통째로 | 지금까지 만든 토큰을 하나씩 붙여서 |
| 계산 | 모든 자리를 한 번에 | 한 토큰씩 반복 |
| 가중치 | `backward()`와 `step()`으로 바뀜 | 안 바뀜 |

처음엔 `eval()`과 `no_grad()`가 가중치를 고정한다고 생각했다. 생성할 때 가중치가 안 바뀌는 건 `backward()`와 `step()`을 부르지 않기 때문이다. `eval()`은 dropout을 끄고, `no_grad()`는 기울기 계산을 건너뛰어 메모리와 시간을 아낀다.

위 루프는 가장 높은 점수 하나를 고르는 greedy다. `num_beams=4` 같은 옵션을 주면 후보 문장 여러 개를 같이 키워 가는 beam search가 된다. 그리고 매 스텝 인코더까지 다시 돌려서 낭비가 크다. 실제 라이브러리는 memory를 한 번만 계산하고, 디코더의 앞부분 계산도 저장해 다시 쓴다(KV 캐시).

## 마치며

이번 글도 질문 순서대로 다시 묶어 봤다.

1. 부품은 어떻게 잇나? 임베딩 → nn.Transformer → lm_head. 인코더와 디코더를 잇는 건 memory → ③ 하나다.
2. 마스크 인자는? src는 기사, tgt는 요약, memory는 인코더 출력. `key_padding_mask`는 PAD를, `mask`는 자리 쌍을 막는다.
3. 디코더 입력에는 뭘 넣나? 정답을 한 칸 밀어서. 문장 하나로 다음 단어 맞히기 여러 문제를 한 번에 푼다(teacher forcing).
4. 미래 마스크는 왜 꼭 필요한가? 정답을 통째로 넣으니 안 막으면 베낀다.
5. 끝 토큰은 왜 붙이나? 멈추는 법을 배우게 하려고.
6. 생성은 어떻게 하나? 마지막 자리 점수로 한 토큰씩 골라 붙인다.
7. 학습과 생성은 뭐가 다른가? 정답이 있느냐, 한 번에냐 하나씩이냐, 가중치가 바뀌느냐.

"학습은 정답을 한 칸 밀어 한 번에, 생성은 내가 쓴 걸 붙여 하나씩"으로 기억하기로 했다. [다음 글](https://def-uk.github.io/log/deep-learning/transformer-summarizer/03-bart-t5)에서는 이 Summarizer를 무작위 가중치에서 학습시키면 왜 잘 안 되는지, BART와 T5가 그걸 어떻게 풀었는지 본다.

참고: 코드잇 AI 엔지니어링 과정 자연어 처리 강의, PyTorch 문서 `nn.Transformer`
