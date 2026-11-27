---
title: "Transformer로 요약 모델 만들기(3): BART와 T5는 무엇을 해결했나"
date: 2026-11-27T17:15:00+09:00
description: "처음부터 학습하면 안 되는 이유, BERT·BART·T5 사전학습과 디코더 입출력 비교, 원래 Transformer와의 차이, KoBART를 직접 파인튜닝해 본 결과"
tags: ["DL", "DeepLearning", "PyTorch"]
draft: false
---
## 들어가며

처음엔 Transformer, BART, T5를 묶어서 글을 쓰려고 했다. 막상 쓰려니 Transformer 구조부터 설명이 안 돼서, 앞의 두 글([구조 고르기와 Attention](https://def-uk.github.io/log/deep-learning/transformer-summarizer/01-design-attention), [조립, 학습, 생성](https://def-uk.github.io/log/deep-learning/transformer-summarizer/02-train-generate))에서 요약 모델을 직접 만들어 봤다. 이제 원래 쓰려던 BART와 T5로 돌아온다.

직접 만들어 보고 나니 두 가지가 궁금했다. 구조가 같다면 직접 만든 모델을 그냥 학습시키면 안 되나? 같은 뼈대 위에서 BART와 T5는 뭘 다르게 골랐을까? 마지막에는 KoBART를 직접 파인튜닝해서 답을 확인해 봤다.

## 처음부터 학습하면 왜 안 될까

Summarizer는 무작위 가중치에서 출발한다. 그러면 수천 건의 (기사, 요약) 쌍으로 배워야 할 게 너무 많다. 단어 뜻, 한국어 문법, 기사에서 뭐가 중요한지까지 전부다. **언어를 배우는 일과 요약을 배우는 일을 적은 데이터로 한 번에 하는 셈이다.**

한국어를 모르는 사람에게 기사와 요약 몇천 개만 주고 요약을 배우라는 것과 같다. 이러면 어떤 기사에도 비슷한 요약을 내거나, 같은 단어를 반복하거나, 기사와 상관없는 요약을 쓰기 쉽다고 한다.

BART와 T5의 답은 간단했다. 같은 인코더+디코더 구조를 라벨 없는 대량의 글로 먼저 사전학습해 둔다. 언어는 먼저 배워 두고, 요약 데이터로는 요약만 배우게 하는 거다.

## 라벨 없이 학습 쌍을 어떻게 만들까

학습은 (입력, 정답) 쌍이 있어야 돌아간다. 사람이 요약을 써 주지 않은 글로는 쌍을 어떻게 만들까.

답은 문장을 일부러 망가뜨려 입력으로 쓰고, 원래 문장을 정답으로 쓰는 거다. 라벨을 달지 않아도 쌍이 생기고, 학습 코드도 그대로 쓸 수 있다. "배송이 정말 빨라요" 한 문장으로 BERT, BART, T5의 사전학습을 비교해 봤다.

![BERT, BART, T5 사전학습 비교](./image/01.ko.svg)

| 모델 | 입력 | 맞히는 것 | 어떻게 맞히나 |
| --- | --- | --- | --- |
| BERT (인코더만) | 배송이 [MASK] 빨라요 | 정말 | 가린 자리에서 단어 1개 |
| BART | `배송이 <mask> 빨라요` | `배송이 정말 빨라요 </s>` | 디코더가 문장 전체를 다시 씀 |
| T5 | `배송이 <extra_id_0> 빨라요` | `<extra_id_0> 정말 <extra_id_1> </s>` | 디코더가 빈칸 내용만 씀 |

처음엔 BERT는 정답을 안 준다고 생각했다. BERT도 가린 자리의 원래 단어로 채점을 받는다. 다만 디코더가 없어서 [MASK] 한 칸에서 단어 하나만 맞힐 수 있다. BART와 T5는 디코더가 답을 쓰니까 한 칸에 여러 단어가 들어가도 된다.

T5의 `<extra_id_0>`은 "0번 빈칸"이라는 꼬리표다. 디코더는 꼬리표와 빈칸 내용을 이어서 쓰고, 다음 꼬리표 `<extra_id_1>`로 0번 빈칸이 끝났다고 표시한다. 빈칸이 여러 개면 꼬리표가 있어야 어디까지가 어느 빈칸인지 알 수 있다.

```txt
입력:  배송이 <extra_id_0> 빨라요 <extra_id_1> 만족해요
출력:  <extra_id_0> 정말 <extra_id_1> 그래서 <extra_id_2> </s>
```

### BART와 T5는 왜 다르게 냈을까

둘 다 디코더가 답을 쓴다. 차이는 무엇을 쓰게 하느냐다.

T5는 빈칸 내용만 쓰니까 정답이 짧다. 긴 글에서 15% 정도만 가리므로 학습이 싸고, 같은 비용으로 더 많은 글을 볼 수 있다. T5 논문에서는 문장 전체를 다시 쓰는 방식과도 비교했는데, 성능은 비슷하고 가린 부분만 쓰는 쪽이 학습이 싸다고 한다.

BART는 문장 전체를 다시 쓰니 비용이 더 든다. 대신 완전한 문장을 끝까지 매끄럽게 쓰는 연습을 많이 한다. 망가진 글을 읽고 완전한 글을 쓰는 연습은 긴 기사를 읽고 짧은 요약을 쓰는 일과 닮았다.

T5는 과제를 넣는 방식도 다르다. "summarize: 기사"처럼 과제 이름을 글로 붙여 인코더에 넣는다. 분류도 "감정 분류: 배송이 정말 빨라요"를 넣으면 "긍정"이라고 글로 답한다. 모든 과제를 "글을 넣으면 글이 나온다"는 형식 하나로 맞춘 거다.

## T5 디코더는 뭘 받고 뭘 쓸까

T5에서 제일 오래 막힌 건 디코더 쪽이었다. 인코더에 구멍 난 문장이 들어가니까 디코더에도 비슷한 문장이 들어가는 줄 알았다. 아니었다. 디코더 입력은 Summarizer 때와 똑같이 정답을 한 칸 민 것뿐이다.

![T5 디코더 입출력](./image/02.ko.svg)

| 자리 | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| 디코더 입력 | `<pad>` | `<extra_id_0>` | 정말 | `<extra_id_1>` |
| 맞혀야 할 정답 | `<extra_id_0>` | 정말 | `<extra_id_1>` | `</s>` |

loss는 네 자리 모두에 걸린다. "정말"뿐 아니라 꼬리표와 `</s>`도 맞혀야 할 정답이다. "배송이", "빨라요" 같은 멀쩡한 토큰은 디코더 입력에도 정답에도 없다.

시작 토큰은 `<pad>`다. T5 어휘에는 시작을 뜻하는 토큰이 없어서, 이미 있는 0번 `<pad>`를 시작 신호로 쓴다. 이 맨 앞 `<pad>`는 패딩 취급을 받지 않는다. 디코더가 정상적으로 보고 거기서 `<extra_id_0>`을 맞힌다.

그럼 "배송이 빨라요"는 안 배울까. 디코더가 이 단어들을 쓰지는 않지만, "정말"을 맞힌 loss의 기울기가 ③ 교차 Attention을 타고 인코더로 흘러가서 "배송이", "빨라요"의 표현도 업데이트된다. 문장마다 가리는 자리도 달라서, 다른 문장에서는 "빨라요"가 가려져 정답이 된다.

### BART 디코더와 나란히 보면

BART도 디코더 입력은 정답을 한 칸 민 것이다. 다만 정답이 문장 전체라서 멀쩡한 토큰까지 디코더가 다시 쓴다.

![BART 디코더 입출력](./image/03.ko.svg)

이 그림은 처음에 `</s> 배송이 정말 빨라요`처럼 4칸으로 그렸다가 고쳤다. BART 토크나이저는 문장 앞뒤에 `<s>`, `</s>`를 붙여서 정답이 `<s> 배송이 정말 빨라요 </s>`가 된다. 이걸 한 칸 밀고 맨 앞에 시작 토큰 `</s>`를 넣으니 디코더 입력이 `</s> <s>`로 시작하는 5칸이 됐다.

나란히 놓고 보니 T5가 왜 낯설었는지 보였다. T5는 **BERT처럼 이해하고, GPT처럼 쓴다.** 인코더는 앞뒤 문맥을 다 보고, 디코더는 답을 한 토큰씩 쓴다. BART와 T5 모두 망가진 글을 복원하며 사전학습한 범용 모델이고, 요약은 그 뒤에 파인튜닝으로 배운다.

## T5는 위치를 어떻게 알까

Summarizer와 BART는 위치 번호마다 벡터 한 줄씩을 꺼내 더하는 위치 표를 쓴다. 이 표는 줄 수가 정해져 있어서, 512줄짜리 표에 700토큰 기사가 들어오면 꺼낼 줄이 없다.

T5에는 이런 표가 없다. "정부는 3번 자리" 대신 "정부는 예산보다 2칸 앞"이라는 거리 정보를 Attention 점수에 더한다.

![T5 상대 위치 값](./image/04.ko.svg)

```py
scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)    # (B, T_q, T_k)
scores = scores + rel_bias                           # (T_q, T_k), i행 j열 = 거리 j - i에 따른 학습 값
scores = scores.masked_fill(mask, float('-inf'))
weights = scores.softmax(dim=-1)
```

처음엔 이 값을 softmax 뒤 가중치에 더하는 줄 알았다. 그러면 줄의 합이 1이 깨진다. 점수에 더해야 softmax가 알아서 비율로 바꿔 준다. 마스크가 막을 자리의 점수를 −∞로 바꾸는 것과 같은 자리다.

거리가 같으면 같은 값이라, 문장 어디에 있든 바로 앞 단어는 똑같이 다룬다. 실제 T5는 거리를 32개 구간으로 묶어 구간마다 학습된 값을 쓰고, 먼 거리일수록 구간이 넓다. 문장 길이만큼 줄이 필요한 표가 아니라서 길이 제약도 덜하다.

## 원래 Transformer와는 뭐가 다를까

큰 뼈대는 같지만 세부까지 나란히 놓으니 다른 게 꽤 있었다.

|  | 원래 Transformer | BART | T5 |
| --- | --- | --- | --- |
| 위치 정보 | sin/cos 고정 패턴 | 학습되는 위치 표 | 거리 구간별 값을 점수에 더함 |
| FFN 활성화 함수 | ReLU | GELU | ReLU (mT5는 GEGLU) |
| 정규화 | LayerNorm | LayerNorm | RMSNorm |
| 정규화 위치 | 각 단계 뒤 | 각 단계 뒤 | 각 단계 앞 |
| √d_k로 나누기 | 함 | 함 | 안 함 |
| 사전학습 | 없음 | 문서 전체 복원 | 가린 구간만 복원 |
| 손실 함수 | cross-entropy + label smoothing | cross-entropy | cross-entropy |

처음엔 모델이 다르니 손실 함수도 다를 줄 알았다. 셋 다 cross-entropy 그대로고, 다른 건 **무엇을 정답으로 주느냐**다. BART는 원래 문서 전체를, T5는 가린 구간만 정답으로 준다.

정규화 위치는 코드로 보면 한 줄 차이다.

```py
x = norm(x + attn(x))   # 각 단계 뒤: 원래 Transformer, BART
x = x + attn(norm(x))   # 각 단계 앞: T5
```

T5처럼 정규화를 앞에 두면 입력 x가 정규화를 거치지 않고 다음 층으로 그대로 더해져 내려간다. 층을 깊게 쌓아도 학습이 덜 흔들린다고 한다. √d_k로 나누지 않는 대신 T5는 Query 가중치의 초기값을 작게 잡아 점수가 커지는 걸 막는다.

## KoBART로 직접 파인튜닝해 보면

뼈대는 같고 출발점만 사전학습 가중치로 바꾸면 정말 나아질까. KoBART(`gogamza/kobart-base-v2`)로 확인해 봤다.

실험은 작게 잡았다. 강의 미션에서 받은 신문 기사 요약 데이터 중 3,000건으로 1 epoch만 학습하고, 검증 기사 100건을 요약해 채점했다. 375스텝이 약 100초 걸렸다.

설정 파일을 열어 보니 앞의 표와 같았다. KoBART는 GELU와 학습되는 위치 표를, mT5는 GEGLU와 거리 구간 32개를 쓴다. 디코더 시작 토큰도 KoBART는 `</s>`(id 1), mT5는 `<pad>`(id 0)였다.

기사 토큰 수는 중앙값 406, 가장 긴 게 940이었다. 512토큰으로 자르니 기사의 25.9%가 뒷부분을 잃었다. 위치 표의 줄 수 제한이 실제 데이터에서는 이 정도로 걸린다.

```py
import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

tok = AutoTokenizer.from_pretrained("gogamza/kobart-base-v2")
model = BartForConditionalGeneration.from_pretrained("gogamza/kobart-base-v2").to("mps")
EOS, PAD = tok.eos_token_id, tok.pad_token_id

def encode(text, max_len):
    ids = tok(text, add_special_tokens=False)["input_ids"][: max_len - 1]
    return ids + [EOS]                      # 토큰 + </s>, 길면 자른다

# 배치: 기사는 PAD로, 정답(labels)은 -100으로 오른쪽을 채운다
# input_ids, attention_mask, labels = collate([...])

opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
for input_ids, attention_mask, labels in train_loader:
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                labels=labels)              # 안에서 한 칸 밀고, -100을 뺀 cross-entropy
    out.loss.backward()
    opt.step(); opt.zero_grad()

summary_ids = model.generate(input_ids=..., attention_mask=...,
                             num_beams=4, max_new_tokens=128,
                             no_repeat_ngram_size=3)
```

labels만 넘기면 정답을 한 칸 밀어 맨 앞에 `</s>`를 넣는 것도, `-100` 자리를 빼고 cross-entropy를 계산하는 것도 모델이 알아서 한다. Summarizer에서 손으로 짠 `dec_in`과 `ignore_index`가 이 안에 다 들어 있다.

채점은 ROUGE로 했다. 많이 쓰는 `rouge_score` 패키지는 영문과 숫자만 남겨서 한국어는 0점이 나온다. 그래서 띄어쓰기(어절) 단위로 직접 셌다.

### loss는 내려갔는데 ROUGE-1은 왜 그대로지?

검증 기사 100건의 결과다. 정답 요약은 평균 29.5어절이다.

|  | 파인튜닝 전 | 파인튜닝 후 |
| --- | --- | --- |
| 검증 loss | 7.49 | 1.45 |
| ROUGE-1 | 28.97 | 27.54 |
| ROUGE-2 | 16.36 | 14.93 |
| ROUGE-L | 22.04 | 24.48 |
| 생성 길이 (평균 어절) | 64.1 | 20.2 |

학습 loss는 첫 25스텝 평균 3.81에서 50스텝에 1.76으로 뚝 떨어졌다. 언어는 이미 아니까 요약하는 방식만 금방 익힌 걸로 이해했다.

근데 ROUGE-1은 오히려 조금 떨어졌다. 파인튜닝 전 출력을 열어 보고 이해가 됐다. 복원으로 사전학습한 BART는 요약을 배우기 전엔 기사를 거의 그대로 다시 쓴다. 평균 64어절씩 기사 앞부분을 베끼니 정답과 겹치는 단어가 많을 수밖에 없다.

|  | 내용 |
| --- | --- |
| 정답 | 르노삼성은 LG화학과 31일 업무협약을 체결 하며 중고, 폐배터리를 에너지저장장치(ESS)로 재사용하는 사업에 협력하며 삼성르노는 전기차 'SM3 Z.E.'의 중고배터리를 제공하고 LG화학은 새 ESS 개발에 활용할 계획이다. |
| 파인튜닝 전 | 르노삼성자동차와 LG화학이 전기차의 중고·폐배터리를 에너지저장장치(ESS)로 재사용하는 신규 사업에 협력한다. |
| 파인튜닝 후 | 르노삼성은 31일 LG화학과 업무협약(MOU)을 맺고 국내 전기차 중고·폐배터리를 에너지저장장치(ESS)로 재사용하는 신규 사업에 협력하기로 했다고 밝혔다. |

파인튜닝 전 출력은 기사 첫 문장을 거의 그대로 옮긴 거고, 파인튜닝 후에는 날짜와 업무협약을 넣어 요약 문장을 새로 썼다. ROUGE는 단어가 얼마나 겹치는지만 세서 기사를 베낀 출력도 점수를 잘 받는다. 숫자만 보지 말고 출력을 직접 읽어 봐야 했다.

파인튜닝 후 요약이 20.2어절로 정답보다 짧은 것도 ROUGE를 깎았을 거다. 데이터와 epoch를 늘리거나 `length_penalty`, `min_new_tokens`를 만져 보는 건 다음에 해 볼 일로 남겨 두었다. 무작위 가중치에서 시작한 Summarizer와 나란히 비교하는 것도 아직 못 했다.

## 마치며

이번 글도 질문 순서대로 다시 묶어 봤다.

1. 직접 만든 모델을 그냥 학습시키면? 언어와 요약을 적은 데이터로 한 번에 배워야 해서 실패하기 쉽다.
2. 라벨 없이 학습 쌍은 어떻게 만드나? 망가뜨린 문장을 입력으로, 원래 문장을 정답으로.
3. BERT와는 뭐가 다른가? BERT는 가린 자리에서 단어 하나를 맞히고, BART와 T5는 디코더가 답을 쓴다.
4. BART와 T5는 뭐가 다른가? BART는 문장 전체를 다시 쓰고, T5는 빈칸 내용만 쓴다.
5. T5 디코더에는 뭐가 들어가나? 정답을 한 칸 민 `<pad> <extra_id_0> 정말 <extra_id_1>`. 멀쩡한 토큰은 들어가지 않는다.
6. T5는 위치를 어떻게 아나? 위치 표 대신 거리 값을 softmax 전 점수에 더한다.
7. 원래 Transformer와는? 손실 식은 같고, 활성화 함수·정규화·위치 정보·사전학습 정답이 다르다.
8. KoBART를 파인튜닝해 보니? 100초 학습으로 기사를 베끼던 출력이 요약 문장이 됐다. ROUGE만 보면 안 되고 출력을 직접 읽어 봐야 한다.

세 편을 다 쓰고 나니 처음 질문에 한 문장으로 답할 수 있게 됐다. Transformer로 요약 모델을 직접 만들면 BART, T5와 같은 뼈대가 나오고, 차이는 어디서 출발하느냐다. BART와 T5는 "다시 쓰기 vs 빈칸 채우기"로 기억해 두려고 한다.

참고: 코드잇 AI 엔지니어링 과정 자연어 처리 강의, Lewis et al., 「BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension」(2019), Raffel et al., 「Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer」(2019)
