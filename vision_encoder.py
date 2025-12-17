import torch
import torch.nn as nn
import timm


class VisionEncoder(nn.Module):
    """이미지에서 특징 벡터(Feature Map)를 추출하는 인코더 클래스"""

    def __init__(self, model_name='eva02_base_patch16_clip_224.merged2b'):
        super().__init__()
        # 사전 학습된 가중치가 포함된 Vision Transformer 모델 로드
        self.model = timm.create_model(model_name, pretrained=True)

        # 모델을 평가 모드로 설정
        self.model.eval()

        # 인코더 가중치 고정 (Fine-tuning 시 디코더만 학습하기 위함)
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        입력 이미지 x로부터 특징 맵 추출
        반환 크기: [Batch, Sequence_Length(197), Hidden_Dimension(768)]
        """
        return self.model.forward_features(x)