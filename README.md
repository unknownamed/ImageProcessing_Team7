# 이미지 캡셔닝 · 사진 한 장을 영어 문장으로

사진을 입력하면 모델이 물체와 동작을 찾아 영어 한 문장으로 설명합니다. 이미지 특징을 뽑는 인코더와 학습 설정을 바꿔 가며 어떤 조합이 문장을 더 잘 만드는지 비교하는 영상처리 팀 프로젝트입니다.

<img src="docs/demo/walkthrough.gif" width="720" alt="사진 입력, 캡션 생성, 단어별 Attention 확인 화면">

[시연 영상 재생 · MP4](https://cdn.jsdelivr.net/gh/unknownamed/ImageProcessing_Team7@e8a1905344eacdb2fd0ab181ac40cf97afc18d0a/docs/demo/walkthrough.mp4) · 공개 사진 64장으로 별도 학습한 소형 모델의 시연입니다.

`Python` · `PyTorch` · `timm` · `NLTK` · `pycocoevalcap`

| 항목 | 내용 |
| --- | --- |
| 기간 | 2025년 12월 (12월 16일 첫 회의, 12월 20일 마지막 커밋) |
| 형태 | 영상처리 수업 팀 프로젝트 4명 |
| 맡은 부분 | 추론(Beam Search), 단어별 Attention 시각화 |

## 주요 기능

| 기능 | 내용 |
| --- | --- |
| 캡션 생성 | 이미지 특징 → Attention → LSTM 디코더가 단어를 하나씩 선택 (Beam Search, 폭 3) |
| 인코더 비교 | ResNet-101과 EVA-02(`timm`)를 같은 디코더에 연결해 비교 |
| 학습률 실험 | StepLR로 5에폭마다 학습률을 0.5배, 0.8배로 줄인 설정 비교 |
| 평가 | 검증 사진 3,000장에 대해 BLEU-4, METEOR, CIDEr-D 계산, 생성 문장 CSV 저장 |
| Attention 시각화 | 단어를 생성할 때 사진의 어느 영역을 봤는지 히트맵으로 겹쳐 표시 |

학습·검증에는 Flickr30k와 팀이 추가한 사진 데이터를 사용합니다. 학습률과 임베딩 크기 같은 설정은 [config.py](config.py)에, 실험 규칙과 결과는 [experiments.md](experiments.md)에 있습니다.

## 평가 결과

![BLEU-4, METEOR, CIDEr-D에서 네 설정의 점수를 비교한 점도표](docs/demo/caption-metrics.png)

| 설정 | BLEU-4 | METEOR | CIDEr-D |
| --- | ---: | ---: | ---: |
| ResNet-101 | 0.1228 | 0.3262 | 0.7508 |
| ResNet-101 · StepLR (γ = 0.5) | 0.1196 | 0.3243 | 0.7282 |
| ResNet-101 · StepLR (γ = 0.8) | 0.1222 | 0.3264 | 0.7493 |
| EVA-02 | 0.1590 | 0.3863 | 1.0616 |

네 설정 중 EVA-02가 세 지표 모두 가장 높았습니다. 같은 검증 사진 3,000장의 점수이고, 값은 [results](results)의 `metrics_*.txt`에서 읽었습니다.

같은 사진(`sports_car (154).jpg`)에 대해 저장된 문장은 다음과 같습니다.

| 설정 | 생성 문장 |
| --- | --- |
| ResNet-101 | *a red convertible sports car is displayed indoors in a brightly lit showroom , its polished body reflecting the lights* |
| EVA-02 | *a red coupe is displayed indoors during the daytime .* |

[ResNet-101 생성 문장](results/generated_baseline1.csv) · [EVA-02 생성 문장](results/generated_baseline2.csv)

## 내가 한 일

추론 단계와 Attention 시각화를 맡았습니다. 역할은 [회의록](proceedings.md)에 정리되어 있습니다.

- **Beam Search 추론**: 기존 Greedy 방식 대신 후보 문장 3개를 유지하며 단어를 고릅니다. 후보가 어느 이전 문장에서 이어졌는지에 따라 Attention 가중치 이력도 함께 옮겨, 최종 문장에 맞는 주목 영역을 얻습니다. [`model.py`](model.py)의 `beam_search`
- **단어별 Attention 시각화**: 단어마다 주목 영역을 사진 위에 히트맵으로 겹쳐 그립니다(`visualize_attention`). 평가 중에는 앞의 사진 5장에서 단어 하나씩을 골라 한 장으로 묶어 저장합니다. [`utils.py`](utils.py)의 `save_attention_group`
- **평가 흐름 정리**: `generate_caption`이 단어와 Attention을 함께 돌려주도록 맞추고, 저장된 가중치를 CPU에서도 불러오도록 고쳤습니다. 점수 저장 방식과 `requirements.txt`도 정리했습니다. [`main.py`](main.py)
- 근거: [구현 커밋 de733d7](https://github.com/Pongchi/ImageProcessing_Team7/commit/de733d7d759147a2af515a2968b30650c12cb87d) · [저장 문구 수정 cc49ac7](https://github.com/Pongchi/ImageProcessing_Team7/commit/cc49ac7)

## 실행 방법

`requirements.txt`와 `config.py` 기준입니다. 데이터는 Kaggle API(`kaggle.json`)로 내려받도록 되어 있습니다.

```bash
pip install -r requirements.txt
python main.py
```

메뉴에서 `1`은 학습, `2`는 저장된 실험 이름을 불러와 평가, `3`은 종료입니다. 평가에는 학습으로 만든 체크포인트(`saved_models/`)가 필요하며, 이 폴더는 저장소에 포함하지 않았습니다. 저장된 점수와 생성 문장은 내려받자마자 [results](results)에서 볼 수 있습니다.

## 구조

```text
.
├── main.py          # 학습·평가 메뉴
├── model.py         # EVA-02/ResNet 인코더, Attention, LSTM 디코더, Beam Search
├── dataset.py       # Flickr 데이터 준비, 단어장, 데이터 로더
├── utils.py         # BLEU-4·METEOR·CIDEr-D, Attention 시각화
├── config.py        # 경로와 하이퍼파라미터
├── experiments.md   # 실험 기록
├── results/         # 설정별 생성 문장 CSV와 점수
└── docs/demo/       # 시연 영상과 평가 그림
```

## 참고

- [팀 원본 저장소](https://github.com/Pongchi/ImageProcessing_Team7)
- [기존 팀 README](https://github.com/unknownamed/ImageProcessing_Team7/blob/975d94a95ae53eaf753904e70ee60fe75cc395c4/README.md)
- 시연 사진 출처: Flickr / COCO (CC BY 2.0), 시연 영상 하단 표기 기준
