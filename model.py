import os
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from transformers import T5Tokenizer

# 사용자 정의 모듈 로드
from vision_encoder import VisionEncoder
from text_decoder import TextDecoder


def setup_image_transform(model_name='eva02_base_patch16_clip_224.merged2b'):
    """모델 설정에 맞는 이미지 전처리(Transform) 생성"""
    model = timm.create_model(model_name, pretrained=False)
    config = resolve_data_config({}, model=model)
    return create_transform(**config)


class CaptioningDataset(Dataset):
    """이미지와 캡션 데이터를 로드하는 데이터셋 클래스"""

    def __init__(self, data_root, csv_file, tokenizer, image_transform, max_length=50):
        self.data_root = data_root
        self.df = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.transform = image_transform
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 이미지 로드
        img_path = os.path.join(self.data_root, row['filename'])
        image = Image.open(img_path).convert('RGB')
        pixel_values = self.transform(image)

        # 캡션 토크나이징
        inputs = self.tokenizer(
            row['caption'],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        labels = inputs.input_ids.clone().squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'pixel_values': pixel_values,
            'labels': labels,
            'filename': row['filename']
        }


class FinalCaptioningModel(nn.Module):
    """Vision Encoder와 Text Decoder를 결합한 전체 모델"""

    def __init__(self, vision_encoder, text_decoder):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.text_decoder = text_decoder

    def forward(self, pixel_values, labels=None):
        visual_features = self.vision_encoder(pixel_values)
        return self.text_decoder(visual_features=visual_features, labels=labels)

    def generate_caption(self, pixel_values, **kwargs):
        """추론 시 사용: 숫자(ID) 형태의 텐서를 반환 (배치 처리 가능)"""
        self.eval()
        with torch.no_grad():
            visual_features = self.vision_encoder(pixel_values)
            generated_ids = self.text_decoder.generate(
                visual_features=visual_features,
                **kwargs
            )
        return generated_ids


def main(data_dir='./data', batch_size=32, epochs=10, lr=5e-5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = './final_captioning_model_weights.pth'

    # 1. 환경 설정 및 모델 초기화
    tokenizer = T5Tokenizer.from_pretrained('t5-base', legacy=False)
    image_transform = setup_image_transform()

    model = FinalCaptioningModel(
        VisionEncoder(model_name='eva02_base_patch16_clip_224.merged2b'),
        TextDecoder(decoder_name='t5-base')
    ).to(device)

    # 2. 데이터셋 준비
    train_ds = CaptioningDataset(os.path.join(data_dir, 'TRAIN', 'images'),
                                 os.path.join(data_dir, 'TRAIN', 'train.csv'),
                                 tokenizer, image_transform)
    val_ds = CaptioningDataset(os.path.join(data_dir, 'VAL', 'images'),
                               os.path.join(data_dir, 'VAL', 'val.csv'),
                               tokenizer, image_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    # 3. 기존 가중치가 있다면 로드, 없으면 학습 시작
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"가중치 로드 완료: {weights_path}")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        print(f"학습 시작 (Device: {device})")

        for epoch in range(epochs):
            # --- Training ---
            model.train()
            total_loss = 0
            for batch in train_loader:
                pixel_values = batch['pixel_values'].to(device)
                labels = batch['labels'].to(device)

                optimizer.zero_grad()
                loss = model(pixel_values, labels).loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # --- Validation ---
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    pixel_values = batch['pixel_values'].to(device)
                    labels = batch['labels'].to(device)
                    val_loss += model(pixel_values, labels).loss.item()

            print(
                f"Epoch {epoch + 1}/{epochs} | Train Loss: {total_loss / len(train_loader):.4f} | Val Loss: {val_loss / len(val_loader):.4f}")

        # 모델 저장
        torch.save(model.state_dict(), weights_path)
        print("모델 가중치 저장 완료.")


if __name__ == '__main__':
    main(data_dir='C:/Temp/data/student_data/data', batch_size=64, epochs=10)