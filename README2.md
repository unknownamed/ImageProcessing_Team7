Vision Encoder 학습여부 : 고정
이미지로부터 시각적 특징 벡터를 추출.
eva02_base_patch16_clip_224 (timm)
CLIP 방식으로 pre-trained된 timm(PyTorch Image Models) 라이브러리를 통해 접근할 수 있는 EVA02 계열의 모델이다.

Text Decoder 학습여부 : 학습
구글이 개발한 모델로 시각적 특징을 입력받아 캡션을 생성하는 NLP(자연어 처리 모델)입니다.
T5ForConditionalGeneration
Hugging Face Transformers 라이브러리에서 제공하는 클래스로,
Seq2Seq (Sequence-to-Sequence) 모델과 유사하게 인코더-디코더 구조를 사용하며,
각 구성 요소는 트랜스포머(Transformer) 블록으로 이루어져 있습니다
Text-to-Text를 Transformer지만 강력한 디코더를 활용하여 고품질 캡션을 생성하고자 T5를 선택
T5의 내장 인코더를 기능적으로 우회하고 vision_encoder와 연결하고,
T5의 모든 가중치를 requires_grad=False로 명시적으로 고정했습니다.
이로써 T5 모델은 순수한 텍스트 디코더 역할만 수행하게 됩니다.

순서
1. model.py 파일을 실행하여 VLM (Vision-Language Model)의 학습을 진행합니다.
2. generate_captions.py 파일을 실행하여 모델을 통해 3,000개 이미지의 캡션 생성합니다.
3. compute_metrics.py 이미지 캡셔닝 모델의 성능을 정량적으로 평가합니다.

필수 설치
# PyTorch 설치 (CUDA 버전에 맞춰 설치 권장) + CUDA도 설치 필요
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu11
# 주요 라이브러리 설치
pip install timm           # Vision Encoder (EVA-02) 관련
pip install transformers    # Text Decoder (T5) 및 토크나이저 관련
pip install pandas pillow   # 데이터 처리 및 이미지 로드