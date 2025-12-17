import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput


class TextDecoder(nn.Module):
    def __init__(self, decoder_name='t5-base'):
        super().__init__()
        # T5 모델 및 토크나이저 로드
        self.t5_model = T5ForConditionalGeneration.from_pretrained(decoder_name)
        self.tokenizer = T5Tokenizer.from_pretrained(decoder_name, legacy=False)

        # 인코더는 고정(Freeze), 디코더만 학습(Fine-tuning) 하도록 설정
        for param in self.t5_model.get_encoder().parameters():
            param.requires_grad = False
        for param in self.t5_model.get_decoder().parameters():
            param.requires_grad = True

    def forward(self, visual_features, labels=None):
        """Vision Encoder의 출력을 T5 인코더 출력으로 속여서 Cross-Attention 수행"""
        encoder_outputs = BaseModelOutput(last_hidden_state=visual_features)

        # T5 모델의 forward 실행
        outputs = self.t5_model(
            encoder_outputs=encoder_outputs,
            labels=labels,
            return_dict=True
        )
        return outputs

    def generate(self, visual_features, max_length=50, **kwargs):
        """이미지 특징으로부터 캡션 토큰 생성"""
        # 1. 시각 특징을 T5 호환 형식으로 래핑
        wrapped_encoder_outputs = BaseModelOutput(last_hidden_state=visual_features)

        # 2. 시작 토큰 설정
        decoder_start_token_id = self.t5_model.config.decoder_start_token_id
        batch_size = visual_features.shape[0]

        # 3. 디코더 입력 초기값 생성 (Start Token)
        decoder_input_ids = torch.full(
            (batch_size, 1),
            decoder_start_token_id,
            dtype=torch.long,
            device=visual_features.device
        )

        # 4. T5 자체 generate 함수 호출
        return self.t5_model.generate(
            encoder_outputs=wrapped_encoder_outputs,
            decoder_input_ids=decoder_input_ids,
            max_length=max_length,
            **kwargs
        )