# 이미지 캡셔닝 · 사진 한 장을 영어 문장으로

영상처리 7조는 사진을 설명하는 문장을 생성하고, 모델을 바꾸면 설명의 품질이 어떻게 달라지는지 비교했습니다. 황대겸은 여러 문장 후보를 유지하는 **Beam Search**와 단어별로 모델이 주목한 영역을 표시하는 기능을 구현했습니다.

<img src="https://raw.githubusercontent.com/unknownamed/unknownamed/295d053e6f4f40e1c72d8a934779e0228ec40daf/assets/image-processing-attention-demo.gif" width="680" alt="영어 설명이 생성될 때 단어별로 사진의 어느 영역에 주목하는지 보여주는 시연">

위 시연은 공개 사진 64장으로 별도 재학습한 모델의 동작입니다. 아래 수치는 팀의 원래 실험 결과입니다.

## 모델을 바꾸면 문장이 얼마나 달라졌나요?

| 팀 실험 | BLEU-4 ↑ | METEOR ↑ | CIDEr-D ↑ |
| --- | ---: | ---: | ---: |
| ResNet-101 기본 설정 | 0.1228 | 0.3262 | 0.7508 |
| EVA-02 | 0.1590 | 0.3863 | 1.0616 |

비교한 네 설정에서 EVA-02가 세 지표 모두 가장 높았습니다. [네 설정의 실험 기록](experiments.md) · [설정별 생성 문장과 점수](results)

[모델 구현](model.py) · [실행 진입점](main.py) · [황대겸의 구현 커밋](https://github.com/Pongchi/ImageProcessing_Team7/commit/de733d7d759147a2af515a2968b30650c12cb87d)

[팀 원본 저장소](https://github.com/Pongchi/ImageProcessing_Team7) · [기존 팀 README](https://github.com/unknownamed/ImageProcessing_Team7/blob/975d94a95ae53eaf753904e70ee60fe75cc395c4/README.md)
