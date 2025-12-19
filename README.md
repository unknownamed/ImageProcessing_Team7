# 🖼️ Image Captioning with Spatial Attention

> **ImageProcessing_Team7** | 이미지 캡셔닝 및 설명 가능한 어텐션 메커니즘 구현

---

## 📖 프로젝트 개요

본 프로젝트는 ResNet-101과 LSTM을 결합한 **Encoder-Decoder 구조**를 바탕으로, 이미지 내의 핵심 객체를 식별하고 자연어 문장을 생성하는 VLM 모델입니다. 특히 **Spatial Attention** 기술을 적용하여 모델이 문장을 생성할 때 이미지의 어느 부분을 참고하는지 시각적으로 증명하는 데 초점을 맞췄습니다.

---

## ✨ 핵심 기능 (Key Features)

### 🚀 1. Advanced Beam Search Inference

* **기존 방식의 한계:** Greedy Search의 단기적 선택으로 인한 문장 반복 및 문법 결함 해결.
* **개선:** 상위 `k`개의 시퀀스 후보를 유지하는 **Beam Search** 알고리즘을 구현하여 문장의 전역 최적화 및 자연어 품질을 극대화했습니다.

### 👁️ 2. Explainable AI: Attention Visualization

* **시각적 근거:** 모델이 단어를 생성할 때 참조하는 픽셀 영역을 **Heatmap** 형태로 시각화합니다.
* **자동화 리포트:** 평가 시 상위 5개 샘플에 대한 통합 분석 이미지(`group_analysis_report.png`)를 자동으로 생성하여 모델의 신뢰성을 정성적으로 검증합니다.

---

## 🛠️ 기술 스택 및 환경 (Tech Stack)

### Prerequisites

* **Language:** Python 3.8+
* **Framework:** PyTorch (with Torchvision)
* **Libraries:** OpenCV, Matplotlib, NLTK, Pandas, Pillow, tqdm

### Installation

```bash
git clone https://github.com/YourRepo/ImageProcessing_Team7.git
cd ImageProcessing_Team7
pip install -r requirements.txt

```

---

## 📂 프로젝트 구조 (Architecture)

```text
├── config.py          # 하이퍼파라미터 및 경로 설정
├── dataset.py         # COCO 데이터 전처리 및 데이터 로더
├── model.py           # EncoderCNN, Attention, DecoderRNN (Beam Search 포함)
├── main.py            # Train/Eval 통합 제어 (CLI 메뉴 방식)
├── utils.py           # 성능 지표(BLEU, CIDEr) 계산 및 시각화 로직
└── results/           # 생성된 캡션 및 시각화 리포트 저장 폴더

```

---

## 📊 실험 결과 (Experimental Results)

### Quantitative Analysis (정량적 평가)

| Tag | BLEU-4 | METEOR | CIDEr-D |
| --- | --- | --- | --- |
| **Baseline (Greedy)** | 0.XXX | 0.XXX | 0.XXX |
| **Advanced (Beam Search)** | **0.YYY** | **0.YYY** | **0.YYY** |

### Qualitative Analysis (정성적 평가)

통합 시각화 리포트를 통해 모델이 '사물'과 '동작'에 대해 정확한 어텐션을 형성하고 있음을 확인했습니다.

---

## 💻 사용 방법 (Usage)

시스템을 실행하면 인터랙티브 메뉴가 표시됩니다.

1. **모델 학습:** `1`번 선택 후 실험 이름 입력
2. **모델 평가 및 시각화:** `2`번 선택하여 저장된 모델 로드
3. **결과 확인:** `./results/` 폴더 내의 CSV 및 분석 이미지 확인

---

## 🤝 팀 정보 및 기여자 (Contributors)

정원준, 정철진, 박아정, 황대겸

---
