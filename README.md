# 이미지 캡셔닝 · 사진 한 장을 영어 문장으로

사진을 입력하면 모델이 물체와 동작을 찾아 영어로 한 문장을 만듭니다. 영상처리 7조는 이미지 특징을 추출하는 모델을 바꿔 가며, 같은 평가 사진을 얼마나 잘 설명하는지 비교했습니다.

문장을 만들 때는 다음 단어의 후보를 여러 개 유지합니다. 단어별로 사진의 어느 영역에 주목했는지도 겹쳐 볼 수 있어, 생성 문장과 이미지의 대응을 눈으로 확인할 수 있습니다.

<img src="docs/demo/walkthrough.gif" width="700" alt="공개 사진 64장으로 별도 학습한 시연 · 문장 생성과 단어별 Attention">

[시연 영상 재생 · MP4](https://cdn.jsdelivr.net/gh/unknownamed/ImageProcessing_Team7@e8a1905344eacdb2fd0ab181ac40cf97afc18d0a/docs/demo/walkthrough.mp4) · 공개 사진 64장으로 별도 학습한 시연 · 문장 생성과 단어별 Attention

## 사진 한 장에서 평가 결과까지

팀은 같은 사진에 대해 이미지 특징을 뽑는 인코더와 학습 설정을 바꾸며 문장 품질을 비교했습니다. 디코더는 사진의 어느 영역을 참고할지 계산해 영어 단어를 하나씩 선택합니다. 최종 문장은 정답 캡션들과 비교해 BLEU-4, METEOR, CIDEr-D로 평가합니다. 아래 표에서는 점수와 실제 생성 문장을 함께 볼 수 있습니다.

위 시연은 공개 사진 64장으로 학습한 별도 소형 모델의 추론입니다. 저장한 모델을 CPU에서 다시 실행했을 때 강아지와 기차 사진의 문장은 영상과 일치했습니다. 단어별 주목 영역의 값은 저장된 결과와 최대 약 0.00024 차이가 났습니다. 팀 실험 3,000장의 점수는 보관된 결과를 비교한 값입니다.

## 같은 자동차 사진에서 실제로 달라진 단어

저장된 두 결과 CSV에서 `sports_car (154).jpg` 행을 나란히 보면 모델 점수만으로는 알 수 없는 차이가 보입니다.

| 설정 | 저장된 생성 문장 |
| --- | --- |
| ResNet-101 기본 | *a red convertible sports car is displayed indoors in a brightly lit showroom , its polished body reflecting the lights* |
| EVA-02 | *a red coupe is displayed indoors during the daytime .* |

두 문장 모두 빨간 자동차와 실내 전시를 언급합니다. 첫 문장은 차체 반사와 조명을 덧붙였고, 두 번째 문장은 차종을 *coupe*라고 골랐습니다. 이것만으로 실제 차종이나 어느 설명이 더 정확한지는 판정할 수 없습니다. 아래 지표는 검증 사진 전체에서 기준 캡션과 비교한 결과입니다. [ResNet-101 생성 문장](results/generated_baseline1.csv) · [EVA-02 생성 문장](results/generated_baseline2.csv)

**한 단어를 선택할 때 무엇을 보관하나요?** Beam Search는 부분 문장 여러 개를 유지하고 후보를 확장한 뒤 상위 후보를 고릅니다. 이때 단어만 옮기면 선택된 문장과 다른 후보의 강조 영역이 표시될 수 있습니다. 구현에서는 후보가 어느 이전 문장에서 왔는지에 따라 Attention 가중치 이력도 함께 옮기고, 종료 토큰이 나온 후보는 따로 보관합니다. 시연의 단어별 강조 화면은 이렇게 선택된 문장의 이력을 사용합니다. [후보 선택과 Attention 이력](model.py) · [시각화](utils.py)

## 모델을 바꾸면 문장이 얼마나 달라졌나요?

![세 지표에서 ResNet-101 기본 설정, 두 StepLR 설정과 EVA-02의 점수를 비교한 점도표](docs/demo/caption-metrics.png)

**그림 1. 같은 검증 사진 3,000장에 대한 캡션 평가.** 각 표식은 해당 설정에서 저장한 점수입니다. 세 패널은 지표별 눈금을 사용하며, 오른쪽일수록 점수가 높습니다. StepLR 두 행은 ResNet-101의 학습률을 5에폭마다 각각 0.5배와 0.8배로 줄인 실험입니다.

| 설정 | BLEU-4 | METEOR | CIDEr-D |
| --- | ---: | ---: | ---: |
| ResNet-101 | 0.1228 | 0.3262 | 0.7508 |
| ResNet-101 · StepLR (γ = 0.5) | 0.1196 | 0.3243 | 0.7282 |
| ResNet-101 · StepLR (γ = 0.8) | 0.1222 | 0.3264 | 0.7493 |
| EVA-02 | 0.1590 | 0.3863 | 1.0616 |

비교한 네 설정에서 EVA-02가 세 지표 모두 가장 높았습니다. [그림 PDF](docs/demo/caption-metrics.pdf) · [네 설정의 실험 기록](experiments.md) · [설정별 생성 문장과 점수](results)

[모델 구현](model.py) · [실행 진입점](main.py) · [황대겸의 구현 커밋](https://github.com/Pongchi/ImageProcessing_Team7/commit/de733d7d759147a2af515a2968b30650c12cb87d)

## 저장된 결과부터 읽기

[생성 문장 CSV](results/generated_baseline2.csv)에는 사진 파일명과 모델의 설명이 한 행씩 짝지어 있습니다. [EVA-02 점수](results/metrics_baseline2.txt)와 [기본 모델 점수](results/metrics_baseline1.txt)는 설치 없이 비교할 수 있습니다. 황대겸은 Beam Search와 단어별 Attention 시각화를 구현했습니다.

모델을 다시 학습하려면 [설정](config.py)에 지정된 학습·검증 이미지와 CSV를 준비합니다. 평가 메뉴에서 기존 실험을 불러오려면 해당 체크포인트도 필요합니다. 공개 저장소를 내려받은 직후에는 위 시연과 저장된 결과로 동작을 확인할 수 있습니다.

[팀 원본 저장소](https://github.com/Pongchi/ImageProcessing_Team7) · [기존 팀 README](https://github.com/unknownamed/ImageProcessing_Team7/blob/975d94a95ae53eaf753904e70ee60fe75cc395c4/README.md)
