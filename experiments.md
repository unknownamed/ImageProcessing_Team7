# 실험 내용
- --
## 실험 규칙
- Config 기준을 기본값으로 사용한다
- 모델 구조(Encoder, Decoder, Tokenizer, Vocab)중 하나라도 바뀌면 "Baseline v2"처럼 새 섹션을 만들고 기록한다.
- 평가는 val_loader 데이터셋에 대해 캡션을 생성하고, BLEU-4/METEOR/CIDEr-D 점수 결과를 계산한다. (기본 약 3,000장)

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
- 실험 날짜: 2025.12.17
- 실행 장치: cuda
- 학습 범위: FULL
- 결과물: 
  - ./saved_models/encoder_baseline1.pth
  - ./saved_models/decoder_baseline1.pth
  - ./results/generated_baseline1.csv
- 결과:
  - BLEU-4: 0.1228
  - METEOR: 0.3262
  - CIDEr-D: 0.7508
- 비고: FULL 학습 + 평가 소요 시간: 총 1h 33m

### Exp 01) baseline1_stepLR_s5_g05
- 실험 날짜: 2025.12.19
- 실행 장치: cuda
- 학습 범위: FULL
- 결과물: 
  - ./saved_models/encoder_baseline1_stepLR_s5_g05.pth
  - ./saved_models/decoder_baseline1_stepLR_s5_g05.pth
  - ./results/generated_baseline1_stepLR_s5_g05.csv
- 결과:
  - BLEU-4: 0.1196
  - METEOR: 0.3243
  - CIDEr-D: 0.7282
- 비고: 
  - 학습률 스케줄링(StepLR) 적용 (step_size = 5, gamma = 0.5)
  - epoch 1~5: lr = 4e-4
  - epoch 6~10: lr = 2e-4
  - epoch 11~15: lr = 1e-4
  - FULL 학습 + 평가 소요 시간: 총 2h 25m

### Exp 02) baseline1stepLR_s5_g08
- 실험 날짜: 2025.12.19
- 실행 장치: cuda
- 학습 범위: FULL
- 결과물: 
  - ./saved_models/encoder_baseline1_stepLR_s5_g08.pth
  - ./saved_models/decoder_baseline1_stepLR_s5_g08.pth
  - ./results/generated_baseline1_stepLR_s5_g08.csv
- 결과:
  - BLEU-4: 0.1222
  - METEOR: 0.3264
  - CIDEr-D: 0.7493
- 비고: 
  - 학습률 스케줄링(StepLR) 적용 (step_size = 5, gamma = 0.8)
  - epoch 1~5: lr = 2e-4
  - epoch 6~10: lr = 1.6e-4
  - epoch 11~15: lr = 1.28e-4
  - FULL 학습 + 평가 소요 시간: 총 1h 51m
- --
# BaseLine v2
모델 구조 (EVA encoder + 기존과 동일)
### Exp 0) baseline2
- 실험 날짜: 2025.12.20
- 실행 장치: cuda
- 학습 범위: FULL
- 결과물: 
  - ./saved_models/encoder_baseline2.pth
  - ./saved_models/decoder_baseline2.pth
  - ./results/generated_baseline2.csv
- 결과:
  - BLEU-4: 0.1590
  - METEOR: 0.3863
  - CIDEr-D: 1.0616
- 비고: 
  - StepLR: OFF
  - 학습률 baseline1 exp0과 동일하게 4e-4로 동일하게 비교