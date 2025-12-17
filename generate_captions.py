import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import T5Tokenizer

# model.py에서 정의한 클래스 및 함수 재사용
from model import setup_image_transform, CaptioningDataset, FinalCaptioningModel
from vision_encoder import VisionEncoder
from text_decoder import TextDecoder

# --- 설정 (Paths & Hyperparameters) ---
DATA_DIR = 'C:/Temp/data/student_data/data'
VAL_ROOT = os.path.join(DATA_DIR, 'VAL', 'images')
VAL_CSV = os.path.join(DATA_DIR, 'VAL', 'val.csv')
WEIGHTS_PATH = './final_captioning_model_weights.pth'
OUTPUT_CSV = 'C:/Temp/data/student_data/metrics/results/generated.csv'

T5_NAME = 't5-base'
MODEL_NAME = 'eva02_base_patch16_clip_224.merged2b'
BATCH_SIZE = 64
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def generate_captions():
    print(f"[ 1/3 ] 모델 로드 및 설정 중... (장치: {DEVICE})")

    # 1. 모델 초기화 및 가중치 로드
    tokenizer = T5Tokenizer.from_pretrained(T5_NAME, legacy=False)
    image_transform = setup_image_transform(MODEL_NAME)

    model = FinalCaptioningModel(
        VisionEncoder(model_name=MODEL_NAME),
        TextDecoder(decoder_name=T5_NAME)
    )

    # 가중치 로드 후 GPU 이동
    if os.path.exists(WEIGHTS_PATH):
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location='cpu'))
        model.to(DEVICE)
        model.eval()
        print(f"      > 가중치 로드 완료: {WEIGHTS_PATH}")
    else:
        print(f"      ❌ 오류: 가중치 파일을 찾을 수 없습니다. ({WEIGHTS_PATH})")
        return

    # 2. 데이터 로더 준비
    val_dataset = CaptioningDataset(VAL_ROOT, VAL_CSV, tokenizer, image_transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 3. 배치 단위 캡션 생성
    results = []
    print(f"[ 2/3 ] {len(val_dataset)}개 이미지에 대한 캡션 생성 시작 (배치 크기: {BATCH_SIZE})")

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            pixel_values = batch['pixel_values'].to(DEVICE)
            filenames = batch['filename']

            # 모델을 통한 토큰 생성
            generated_ids = model.generate_caption(
                pixel_values=pixel_values,
                max_length=50,
                do_sample=True,
                top_k=50,
                temperature=0.7,
                min_length=8
            )

            # 토큰을 문장으로 변환 (배치 처리)
            captions = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            # 결과 수집
            for fname, cap in zip(filenames, captions):
                results.append({'filename': fname, 'caption': cap})

            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(val_loader):
                print(f"      > 진행도: {len(results)}/{len(val_dataset)} 완료")

    # 4. 결과 저장
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    print(f"[ 3/3 ] 저장 완료: {OUTPUT_CSV}")


if __name__ == '__main__':
    generate_captions()