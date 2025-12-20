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

# [모듈 임포트]
from config import Config
from dataset import get_train_loader, get_val_loader, build_vocab_from_train
from model import build_model
from utils import compute_metrics, save_attention_group  # [수정] 그룹 시각화 함수 추가 임포트

# 설정
warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# [공통 함수] 단어장(Vocab) 준비
# ==========================================
def load_vocab(transform):
    print("⏳ 단어장(Vocabulary) 구축 중...")
    vocab = build_vocab_from_train(Config, transform)
    return vocab

# ==========================================
# [기능 1] 학습 모드 (Train)
# ==========================================
def train_mode(transform, vocab, experiment_tag):
    print("\n" + "="*30)
    print(f"🚀 [학습 모드] 시작 (Epochs: {Config.num_epochs})")
    print("="*30)

    # 1. 데이터셋 준비
    print("⏳ 데이터 로더 생성 중...")
    train_loader, _ = get_train_loader(Config, transform)
    
    # 2. 모델 준비
    print("🏗️ 모델 구축 중...")
    encoder, decoder = build_model(Config, len(vocab))
    encoder.to(device)
    decoder.to(device)
    
    pad_idx = vocab.stoi["<PAD>"]
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    params = list(decoder.parameters()) + list(encoder.parameters())
    optimizer = optim.Adam(params, lr=Config.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    #StepLR을 사용한 학습률 스케쥴링

    # 3. 학습 루프
    #인코더가 실제로 학습 가능한 파라미터 확인
    encoder_trainable = any(p.requires_grad for p in encoder.parameters())
    #동결이면 인코더는 eval 모드
    if encoder_trainable:
        encoder.train()
    else:
        encoder.eval()
    decoder.train()

    for epoch in range(Config.num_epochs):
        total_loss = 0 

        # tqdm으로 감싼 학습 루프
        with tqdm(train_loader, desc=f"Epoch {epoch + 1}", leave=True) as pbar:
            for idx, (imgs, captions, _) in enumerate(pbar):
                imgs = imgs.to(device)
                captions = captions.to(device)

                optimizer.zero_grad()
                if encoder_trainable:
                    features = encoder(imgs)
                else:
                    with torch.no_grad():
                        features = encoder(imgs)
                outputs, _ = decoder(features, captions)

                targets = captions[:, 1:]
                outputs = outputs[:, :-1, :]
                loss = criterion(outputs.reshape(-1, outputs.shape[2]), targets.reshape(-1))

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                pbar.set_postfix(loss=loss.item())

            # 루프가 끝나면, '평균 Loss'를 계산해서 바 뒤에 기록합니다.
            avg_loss = total_loss / len(train_loader)
            pbar.set_postfix(avg_loss=f"{avg_loss:.4f}")
    
        scheduler.step()

    # 4. 모델 저장
    print("\n💾 모델 저장 중...")
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)

    enc_name = f"encoder_{experiment_tag}.pth"
    dec_name = f"decoder_{experiment_tag}.pth"
    torch.save(encoder.state_dict(), os.path.join(Config.OUTPUT_DIR, enc_name))
    torch.save(decoder.state_dict(), os.path.join(Config.OUTPUT_DIR, dec_name))
    print(f"✅ 저장 완료: {Config.OUTPUT_DIR} 폴더 | 파일명: {enc_name}, {dec_name}")

# ==========================================
# [기능 2] 평가 모드 (Evaluate)
# ==========================================
def eval_mode(transform, vocab, experiment_tag):
    print("\n" + "="*30)
    print("🧐 [평가 모드] 시작")
    print("="*30)

    # 1. 모델 준비 및 로드
    encoder, decoder = build_model(Config, len(vocab))
    encoder.to(device)
    decoder.to(device)

    encoder_path = os.path.join(Config.OUTPUT_DIR, f"encoder_{experiment_tag}.pth")
    decoder_path = os.path.join(Config.OUTPUT_DIR, f"decoder_{experiment_tag}.pth")

    if not os.path.exists(encoder_path) or not os.path.exists(decoder_path):
        print(f"❌ 오류: 저장된 모델 파일이 없습니다! ({Config.OUTPUT_DIR})")
        print("   먼저 '1. 모델 학습'을 실행해주세요.")
        return

    encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    print("✅ 저장된 모델 로드 성공!")

    # 2. 데이터셋 준비
    val_loader = get_val_loader(Config, transform, vocab)

    # 3. 추론 (Inference)
    encoder.eval()
    decoder.eval()
    
    hyp_dict = {}
    visualization_results = [] # [추가 기능 구현] 상위 5개 사진의 시각화 데이터를 담을 리스트

    with torch.no_grad():
        for i, (img, _, img_id) in enumerate(tqdm(val_loader, desc="캡션 생성 중")):
            img = img.to(device)
            img_filename = img_id[0]
            
            features = encoder(img)
            # [수정 사항] model.py의 수정된 generate_caption 인터페이스에 맞춰 (단어리스트, 어텐션리스트) 수신
            generated_words, alphas = decoder.generate_caption(features, vocab)
            generated_sentence = ' '.join(generated_words)
            
            hyp_dict[img_filename] = generated_sentence
            
            # [추가 기능 구현] 상위 5개 이미지에 대해 원본 경로와 모델 결과값 저장
            if i < 5:
                visualization_results.append({
                    'img_path': os.path.join(Config.VAL_IMAGE_DIR, img_filename),
                    'words': generated_words,
                    'alphas': alphas
                })
            
            # [테스트용] 100장만 하고 중단
            #if i >= 100: break

    # [추가 기능 구현] 루프 종료 후, 수집된 5장의 결과를 하나의 이미지 파일로 병합하여 즉시 띄움
    if visualization_results:
        save_attention_group(visualization_results, save_dir=Config.RESULT_DIR)

    # 4. 점수 계산
    val_df = pd.read_csv(Config.VAL_CSV_FILE)
    ref_dict = dict(zip(val_df.iloc[:, 0], val_df.iloc[:, 1]))
    
    final_ref = {k: ref_dict[k] for k in hyp_dict.keys() if k in ref_dict}
    final_hyp = {k: v for k, v in hyp_dict.items() if k in ref_dict}

    if not os.path.exists(Config.RESULT_DIR):
        os.makedirs(Config.RESULT_DIR)
    
    results_df = pd.DataFrame(list(final_hyp.items()), columns=['filename', 'caption'])
    results_df.to_csv(os.path.join(Config.RESULT_DIR, f"generated_{experiment_tag}.csv"), index=False)

    bleu4, meteor, cider_d = compute_metrics(final_ref, final_hyp)
    
    print("\n" + "="*40)
    print(f" 📊 [최종 평가 결과]")
    print(f" BLEU-4   : {bleu4:.4f}")
    print(f" METEOR   : {meteor:.4f}")
    print(f" CIDEr-D : {cider_d:.4f}")
    print("="*40)
    print(f"📄 생성된 캡션 저장됨: {os.path.join(Config.RESULT_DIR, f'generated_{experiment_tag}.csv')}")

    #5. 점수 텍스트 저장
    metrics_path = os.path.join(Config.RESULT_DIR, f"metrics_{experiment_tag}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"TAG: {experiment_tag}\n")
        f.write(f"BLEU-4   : {bleu4:.4f}\n")
        f.write(f"METEOR   : {meteor:.4f}\n")
        f.write(f"CIDEr-D : {cider_d:.4f}\n")

# ==========================================
# [메인] 메뉴 선택창
# ==========================================
def main():
    transform = transforms.Compose([
        transforms.Resize((Config.image_size, Config.image_size)),
        transforms.ToTensor(),
        # CNN : transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    ])

    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    while True:
        print("\n" + "▒"*30)
        print("   VLM 프로젝트 메뉴")
        print("▒"*30)
        print("1. 모델 학습 (Train & Save)")
        print("2. 모델 평가 (Load & Eval)")
        print("3. 종료 (Exit)")
        print("-" * 30)
        
        choice = input("👉 메뉴를 선택하세요 (1/2/3): ").strip()

        if choice == '1':
            vocab = load_vocab(transform)
            experiment_tag = input("실험 이름 입력 (예: baseline1): ").strip() or "final"
            train_mode(transform, vocab, experiment_tag)
            
            sub_choice = input("\n바로 평가(Evaluate)를 진행할까요? (y/n): ").lower()
            if sub_choice == 'y':
                eval_mode(transform, vocab, experiment_tag)

        elif choice == '2':
            vocab = load_vocab(transform)
            experiment_tag = input("불러올 실험 이름 입력 (예: baseline1): ").strip() or "final"
            eval_mode(transform, vocab, experiment_tag)

        elif choice == '3':
            print("프로그램을 종료합니다. 고생하셨습니다! 👋")
            sys.exit()
        
        else:
            print("⚠️ 잘못된 입력입니다.")

if __name__ == "__main__":
    main()