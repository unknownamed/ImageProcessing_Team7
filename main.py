# main.py
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings
import nltk

# [모듈 임포트]
from config import Config
from dataset import FlickrDataset, MyCollate
from model import EncoderCNN, DecoderRNN
from utils import compute_metrics

# 설정
warnings.filterwarnings("ignore")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# [공통 함수] 단어장(Vocab) 준비
# ==========================================
def load_vocab(transform):
    """
    평가만 하더라도 단어장(인덱스<->단어 매핑)은 필요하므로,
    학습 데이터셋을 잠시 읽어서 Vocab을 구축해서 리턴합니다.
    """
    print("⏳ 단어장(Vocabulary) 구축 중...")
    # 학습 데이터셋 전체 혹은 일부를 읽어서 단어장 생성
    temp_dataset = FlickrDataset(
        Config.TRAIN_IMAGE_DIR, 
        Config.TRAIN_CSV_FILE, 
        transform=transform, 
        is_train=True, 
        limit=Config.train_subset_size # Config 설정 따름
    )
    return temp_dataset.vocab

# ==========================================
# [기능 1] 학습 모드 (Train)
# ==========================================
def train_mode(transform, vocab):
    print("\n" + "="*30)
    print(f"🚀 [학습 모드] 시작 (Epochs: {Config.num_epochs})")
    print("="*30)

    # 1. 데이터셋 준비
    train_dataset = FlickrDataset(
        Config.TRAIN_IMAGE_DIR, 
        Config.TRAIN_CSV_FILE, 
        transform=transform, 
        is_train=True, 
        limit=Config.train_subset_size,
        vocab=vocab # 미리 만든 vocab 사용 (dataset.py 수정 필요 시 자동 처리됨)
    )
    # 위에서 만든 vocab을 dataset에 주입 (Dataset 클래스 구조상 init에서 만들지만, 통일성을 위해)
    train_dataset.vocab = vocab 
    
    pad_idx = vocab.stoi["<PAD>"]
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.batch_size, 
        shuffle=True, 
        collate_fn=MyCollate(pad_idx=pad_idx), 
        num_workers=0
    )

    # 2. 모델 초기화
    encoder = EncoderCNN(Config.embed_dim).to(device)
    decoder = DecoderRNN(Config.embed_dim, Config.attention_dim, Config.decoder_dim, len(vocab)).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    params = list(decoder.parameters()) + list(encoder.resnet.parameters())
    optimizer = optim.Adam(params, lr=Config.learning_rate)

    # 3. 학습 루프
    encoder.train()
    decoder.train()

    for epoch in range(Config.num_epochs):
        for idx, (imgs, captions, _) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            imgs = imgs.to(device)
            captions = captions.to(device)
            
            optimizer.zero_grad()
            features = encoder(imgs)
            outputs, _ = decoder(features, captions)
            
            targets = captions[:, 1:]
            outputs = outputs[:, :-1, :]
            loss = criterion(outputs.reshape(-1, outputs.shape[2]), targets.reshape(-1))
            
            loss.backward()
            optimizer.step()

    # 4. 모델 저장
    print("\n💾 모델 저장 중...")
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
    
    torch.save(encoder.state_dict(), os.path.join(Config.OUTPUT_DIR, "encoder_final.pth"))
    torch.save(decoder.state_dict(), os.path.join(Config.OUTPUT_DIR, "decoder_final.pth"))
    print(f"✅ 저장 완료: {Config.OUTPUT_DIR} 폴더")

# ==========================================
# [기능 2] 평가 모드 (Evaluate)
# ==========================================
def eval_mode(transform, vocab):
    print("\n" + "="*30)
    print("🧐 [평가 모드] 저장된 모델을 불러옵니다...")
    print("="*30)

    # 1. 모델 초기화 및 가중치 로드
    encoder_path = os.path.join(Config.OUTPUT_DIR, "encoder_final.pth")
    decoder_path = os.path.join(Config.OUTPUT_DIR, "decoder_final.pth")

    if not os.path.exists(encoder_path) or not os.path.exists(decoder_path):
        print(f"❌ 오류: 저장된 모델 파일이 없습니다! ({Config.OUTPUT_DIR})")
        print("   먼저 '1. 모델 학습'을 실행해주세요.")
        return

    encoder = EncoderCNN(Config.embed_dim).to(device)
    decoder = DecoderRNN(Config.embed_dim, Config.attention_dim, Config.decoder_dim, len(vocab)).to(device)

    # ★ 핵심: 저장된 가중치(Weights) 불러오기
    encoder.load_state_dict(torch.load(encoder_path))
    decoder.load_state_dict(torch.load(decoder_path))
    print("✅ 모델 로드 성공!")

    # 2. 데이터셋 준비
    val_dataset = FlickrDataset(
        Config.VAL_IMAGE_DIR, 
        Config.VAL_CSV_FILE, 
        vocab=vocab, 
        transform=transform, 
        is_train=False
    )
    pad_idx = vocab.stoi["<PAD>"]
    # 평가도 100장만 하려면 슬라이싱 필요 (여기선 DataLoader에서 끊음)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=MyCollate(pad_idx=pad_idx), num_workers=0)

    # 3. 추론 (Inference)
    encoder.eval()
    decoder.eval()
    
    hyp_dict = {}
    
    with torch.no_grad():
        for i, (img, _, img_id) in enumerate(tqdm(val_loader, desc="캡션 생성 중")):
            img = img.to(device)
            img_filename = img_id[0]
            
            features = encoder(img)
            generated_words = decoder.generate_caption(features, vocab)
            generated_sentence = ' '.join(generated_words)
            
            hyp_dict[img_filename] = generated_sentence
            
            # [테스트용] 100장만 하고 중단 (전체 평가하려면 아래 두 줄 삭제/주석)
            if i >= 100: break 

    # 4. 점수 계산
    val_df = pd.read_csv(Config.VAL_CSV_FILE)
    ref_dict = dict(zip(val_df.iloc[:, 0], val_df.iloc[:, 1]))
    
    final_ref = {k: ref_dict[k] for k in hyp_dict.keys() if k in ref_dict}
    final_hyp = {k: v for k, v in hyp_dict.items() if k in ref_dict}

    if not os.path.exists(Config.RESULT_DIR):
        os.makedirs(Config.RESULT_DIR)
    
    results_df = pd.DataFrame(list(final_hyp.items()), columns=['filename', 'caption'])
    results_df.to_csv(os.path.join(Config.RESULT_DIR, "generated.csv"), index=False)

    bleu4, meteor, cider_d = compute_metrics(final_ref, final_hyp)
    
    print("\n" + "="*40)
    print(f" 📊 [최종 평가 결과]")
    print(f" BLEU-4  : {bleu4:.4f}")
    print(f" METEOR  : {meteor:.4f}")
    print(f" CIDEr-D : {cider_d:.4f}")
    print("="*40)
    print(f"📄 생성된 캡션 저장됨: {os.path.join(Config.RESULT_DIR, 'generated.csv')}")

# ==========================================
# [메인] 메뉴 선택창
# ==========================================
def main():
    transform = transforms.Compose([
        transforms.Resize((Config.image_size, Config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    while True:
        print("\n" + "▒"*30)
        print("   VLM 프로젝트 메뉴 (By 퐁치)")
        print("▒"*30)
        print("1. 모델 학습 (Train & Save)")
        print("2. 모델 평가 (Load & Eval)")
        print("3. 종료 (Exit)")
        print("-" * 30)
        
        choice = input("👉 메뉴를 선택하세요 (1/2/3): ").strip()

        if choice == '1':
            # 공통적으로 Vocab은 필요함
            vocab = load_vocab(transform)
            train_mode(transform, vocab)
            
            # 학습 끝나고 바로 평가할지 물어보기
            sub_choice = input("\n바로 평가(Evaluate)를 진행할까요? (y/n): ").lower()
            if sub_choice == 'y':
                eval_mode(transform, vocab)

        elif choice == '2':
            vocab = load_vocab(transform)
            eval_mode(transform, vocab)

        elif choice == '3':
            print("프로그램을 종료합니다. 고생하셨습니다! 👋")
            sys.exit()
        
        else:
            print("⚠️ 잘못된 입력입니다. 1, 2, 3 중에서 골라주세요.")

if __name__ == "__main__":
    main()