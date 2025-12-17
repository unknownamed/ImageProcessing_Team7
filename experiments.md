# 실험 내용
- --
## 실험 규칙
- Config 기준을 기본값으로 사용한다
- 모델 구조(Encoder, Decoder, Tokenizer, Vocab)중 하나라도 바뀌면 "Baseline v2"처럼 새 섹션을 만들고 기록한다.
- 평가는 "Eval=101" 또는 "Eval=FULL"을 기준으로 한다.

## Config 기준
- embed_dim = 256
- attention_dim = 256
- decoder_dim = 512
- dropout = 0.5 
- batch_size = 32
- num_epochs = 15      
- learning_rate = 4e-4
- image_size = 224

- --

# BaseLine v1 
기본 모델 구조 (ResNet encoder + Attention)
### Exp 0) baseline1
- 실험 날짜:
- 실행 장치: 
- 학습 범위:
- 결과물:
- 결과:
  - BLEU-4:
  - METEOR:
  - CIDEr-D:
- 비고: