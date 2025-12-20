# main.py
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from tqdm import tqdm
import warnings

from config import Config
from dataset import get_train_loader, get_val_loader, build_vocab_from_train
from model import build_model
from utils import compute_metrics, save_attention_group

# 경고 메시지 비활성화
warnings.filterwarnings("ignore")

# 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_vocab(transform):
    """
    학습 데이터를 기반으로 단어장(Vocabulary)을 구축합니다.
    """
    print("⏳ Vocabulary 구축 중...")
    vocab = build_vocab_from_train(Config, transform)
    return vocab

def train_mode(transform, vocab, experiment_tag):
    """
    모델 학습 파이프라인을 실행합니다.
    - 데이터 로더 및 모델 초기화
    - 학습 루프 실행 (Loss 계산 및 가중치 업데이트)
    - 학습 완료된 모델 저장
    """
    print("\n" + "="*30)
    print(f"🚀 [Train] 시작 (Epochs: {Config.num_epochs})")
    print("="*30)

    # 1. 데이터셋 및 모델 초기화
    print("⏳ 데이터 로더 및 모델 준비 중...")
    train_loader, _ = get_train_loader(Config, transform)
    
    encoder, decoder = build_model(Config, len(vocab))
    encoder.to(device)
    decoder.to(device)
    
    # 2. 손실 함수 및 최적화 설정
    pad_idx = vocab.stoi["<PAD>"]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    
    params = list(decoder.parameters()) + list(encoder.parameters())
    optimizer = optim.Adam(params, lr=Config.learning_rate)
    
    # 학습률 스케줄러 (5 에폭마다 0.5배 감소)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # 3. 학습 루프
    # 인코더 파라미터 동결 여부에 따라 모드 설정
    encoder_trainable = any(p.requires_grad for p in encoder.parameters())
    if encoder_trainable:
        encoder.train()
    else:
        encoder.eval()
    decoder.train()

    for epoch in range(Config.num_epochs):
        total_loss = 0 

        with tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=True) as pbar:
            for idx, (imgs, captions, _) in enumerate(pbar):
                imgs = imgs.to(device)
                captions = captions.to(device)

                optimizer.zero_grad()
                
                # 인코더 특징 추출
                if encoder_trainable:
                    features = encoder(imgs)
                else:
                    with torch.no_grad():
                        features = encoder(imgs)
                
                # 디코더 순전파
                outputs, _ = decoder(features, captions)

                # Loss 계산 (타겟 캡션의 <SOS> 이후부터 비교)
                targets = captions[:, 1:]
                outputs = outputs[:, :-1, :]
                loss = criterion(outputs.reshape(-1, outputs.shape[2]), targets.reshape(-1))

                # 역전파 및 가중치 업데이트
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix(loss=loss.item())

            # 에폭 종료 후 평균 Loss 기록
            avg_loss = total_loss / len(train_loader)
            pbar.set_postfix(avg_loss=f"{avg_loss:.4f}")
    
        scheduler.step()

    # 4. 모델 체크포인트 저장
    print("\n💾 모델 저장 중...")
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)

    enc_name = f"encoder_{experiment_tag}.pth"
    dec_name = f"decoder_{experiment_tag}.pth"
    torch.save(encoder.state_dict(), os.path.join(Config.OUTPUT_DIR, enc_name))
    torch.save(decoder.state_dict(), os.path.join(Config.OUTPUT_DIR, dec_name))
    print(f"✅ 저장 완료: {os.path.join(Config.OUTPUT_DIR, enc_name)}")

def eval_mode(transform, vocab, experiment_tag):
    """
    저장된 모델을 로드하여 검증 데이터셋에 대한 평가를 수행합니다.
    - 캡션 생성 (Inference)
    - Attention Map 시각화 저장
    - 정량적 지표 계산 (BLEU, METEOR, CIDEr)
    """
    print("\n" + "="*30)
    print("🧐 [Eval] 평가 시작")
    print("="*30)

    # 1. 모델 초기화 및 가중치 로드
    encoder, decoder = build_model(Config, len(vocab))
    encoder.to(device)
    decoder.to(device)

    encoder_path = os.path.join(Config.OUTPUT_DIR, f"encoder_{experiment_tag}.pth")
    decoder_path = os.path.join(Config.OUTPUT_DIR, f"decoder_{experiment_tag}.pth")

    if not os.path.exists(encoder_path) or not os.path.exists(decoder_path):
        print(f"❌ 오류: 모델 파일을 찾을 수 없습니다. ({Config.OUTPUT_DIR})")
        return

    encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    print("✅ 모델 로드 완료")

    # 2. 검증 데이터 로드
    val_loader = get_val_loader(Config, transform, vocab)

    # 3. 추론 (Inference)
    encoder.eval()
    decoder.eval()
    
    hyp_dict = {}
    visualization_results = [] 

    with torch.no_grad():
        for i, (img, _, img_id) in enumerate(tqdm(val_loader, desc="캡션 생성 중")):
            img = img.to(device)
            img_filename = img_id[0]
            
            features = encoder(img)
            generated_words, alphas = decoder.generate_caption(features, vocab)
            generated_sentence = ' '.join(generated_words)
            
            hyp_dict[img_filename] = generated_sentence
            
            # 시각화를 위해 상위 5개 샘플 데이터 수집
            if i < 5:
                visualization_results.append({
                    'img_path': os.path.join(Config.VAL_IMAGE_DIR, img_filename),
                    'words': generated_words,
                    'alphas': alphas
                })
            
    # Attention Map 시각화 저장
    if visualization_results:
        save_attention_group(visualization_results, save_dir=Config.RESULT_DIR)

    # 4. 평가 지표 계산 (Metrics)
    val_df = pd.read_csv(Config.VAL_CSV_FILE)
    ref_dict = dict(zip(val_df.iloc[:, 0], val_df.iloc[:, 1]))
    
    # 공통된 키에 대해서만 평가 수행
    final_ref = {k: ref_dict[k] for k in hyp_dict.keys() if k in ref_dict}
    final_hyp = {k: v for k, v in hyp_dict.items() if k in ref_dict}

    if not os.path.exists(Config.RESULT_DIR):
        os.makedirs(Config.RESULT_DIR)
    
    # 생성 결과 CSV 저장
    results_df = pd.DataFrame(list(final_hyp.items()), columns=['filename', 'caption'])
    results_df.to_csv(os.path.join(Config.RESULT_DIR, f"generated_{experiment_tag}.csv"), index=False)

    bleu4, meteor, cider_d = compute_metrics(final_ref, final_hyp)
    
    print("\n" + "="*40)
    print(f" 📊 [평가 결과: {experiment_tag}]")
    print(f" BLEU-4   : {bleu4:.4f}")
    print(f" METEOR   : {meteor:.4f}")
    print(f" CIDEr-D  : {cider_d:.4f}")
    print("="*40)

    # 평가 점수 TXT 저장
    metrics_path = os.path.join(Config.RESULT_DIR, f"metrics_{experiment_tag}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"TAG: {experiment_tag}\n")
        f.write(f"BLEU-4   : {bleu4:.4f}\n")
        f.write(f"METEOR   : {meteor:.4f}\n")
        f.write(f"CIDEr-D  : {cider_d:.4f}\n")

def main():
    """
    VLM 프로젝트 메인 진입점 (CLI 메뉴 제공)
    """
    # 전처리 파이프라인 설정 (CLIP 정규화 계수 사용)
    transform = transforms.Compose([
        transforms.Resize((Config.image_size, Config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    ])

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    while True:
        print("\n" + "▒"*30)
        print("   VLM Project Controller")
        print("▒"*30)
        print("1. Train Model")
        print("2. Evaluate Model")
        print("3. Exit")
        print("-" * 30)
        
        choice = input("👉 Select Menu (1/2/3): ").strip()

        if choice == '1':
            vocab = load_vocab(transform)
            experiment_tag = input("Enter Experiment Name (e.g., v1): ").strip() or "final"
            train_mode(transform, vocab, experiment_tag)
            
            sub_choice = input("\nRun Evaluation Now? (y/n): ").lower()
            if sub_choice == 'y':
                eval_mode(transform, vocab, experiment_tag)

        elif choice == '2':
            vocab = load_vocab(transform)
            experiment_tag = input("Enter Experiment Name to Load: ").strip() or "final"
            eval_mode(transform, vocab, experiment_tag)

        elif choice == '3':
            print("Terminating program. Goodbye! 👋")
            sys.exit()
        
        else:
            print("⚠️ Invalid input.")

if __name__ == "__main__":
    main()