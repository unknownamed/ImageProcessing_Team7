# dataset.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset # [중요] 병합을 위한 클래스
from PIL import Image
from collections import Counter
import nltk
import sys
import subprocess

# 토큰화 데이터 다운로드
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

class Vocabulary:
    def __init__(self, freq_threshold=5):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        for sentence in sentence_list:
            for word in nltk.tokenize.word_tokenize(sentence.lower()):
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text):
        tokenized_text = nltk.tokenize.word_tokenize(text.lower())
        return [self.stoi[token] if token in self.stoi else self.stoi["<UNK>"] for token in tokenized_text]

class FlickrDataset(Dataset):
    def __init__(self, root_dir, captions_file, vocab=None, transform=None, freq_threshold=5, is_train=True, limit=None):
        self.root_dir = root_dir
        self.df = pd.read_csv(captions_file)
        
        if limit is not None:
            self.df = self.df.iloc[:limit]
            if is_train:
                # 데이터셋 이름(폴더명)을 출력해서 어디 데이터인지 구분
                ds_name = os.path.basename(root_dir)
                print(f"⚠️ [{ds_name}] 데이터 {limit}개 사용")

        self.transform = transform
        self.imgs = self.df.iloc[:, 0]
        self.captions = self.df.iloc[:, 1]
        
        # 병합 학습 시에는 외부에서 통합 Vocab을 주입받아 사용해야 함
        if vocab is not None:
            self.vocab = vocab
        elif is_train:
            self.vocab = Vocabulary(freq_threshold)
            self.vocab.build_vocabulary(self.captions.tolist())
        else:
            # 검증 모드인데 Vocab이 없으면 에러
             raise ValueError("Validation 모드에서는 Vocab을 필수적으로 전달해야 합니다.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_id = self.imgs[index]
        img_path = os.path.join(self.root_dir, str(img_id))
        
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            # 이미지가 없을 경우 흰색 더미 이미지 (에러 방지용)
            img = Image.new('RGB', (224, 224), color='white')

        if self.transform is not None:
            img = self.transform(img)

        numericalized_caption = [self.vocab.stoi["<SOS>"]]
        numericalized_caption += self.vocab.numericalize(caption)
        numericalized_caption.append(self.vocab.stoi["<EOS>"])

        return img, torch.tensor(numericalized_caption), str(img_id)

class MyCollate:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0].unsqueeze(0) for item in batch]
        imgs = torch.cat(imgs, dim=0)
        targets = [item[1] for item in batch]
        targets = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=self.pad_idx)
        img_ids = [item[2] for item in batch]
        return imgs, targets, img_ids

# --------------------------------------------------------
# [자동화 함수] Flickr8k 다운로드 및 준비 로직
# --------------------------------------------------------
def prepare_flickr8k():
    """
    Flickr8k 데이터가 없으면 다운로드하고, 경로와 CSV 파일 경로를 반환합니다.
    저장 위치: ./student_data/data/flickr8k (고정)
    """
    BASE_DIR = "./student_data/data/flickr8k"
    IMAGE_DIR = os.path.join(BASE_DIR, "Images")
    TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
    
    # 이미 준비 완료된 경우
    if os.path.exists(IMAGE_DIR) and os.path.exists(TRAIN_CSV):
        return IMAGE_DIR, TRAIN_CSV

    print(f"\n🚀 [Flickr8k 자동 다운로드] 경로: {BASE_DIR}")
    if not os.path.exists(BASE_DIR):
        os.makedirs(BASE_DIR)

    # 1. 이미지 다운로드 (Kaggle)
    if not os.path.exists(IMAGE_DIR):
        print("⬇️  Kaggle에서 데이터 받는 중...")
        try:
            import kaggle
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        
        # 다운로드 및 압축 해제
        cmd = f"kaggle datasets download -d adityajn105/flickr8k -p {BASE_DIR} --unzip"
        ret = os.system(cmd)
        if ret != 0:
            print("❌ 다운로드 실패! 'kaggle.json' 파일이 있는지 확인해주세요.")
            sys.exit(1)

    # 2. captions.txt -> CSV 변환
    if not os.path.exists(TRAIN_CSV):
        print("🔨 CSV 변환 중...")
        txt_path = os.path.join(BASE_DIR, "captions.txt")
        if not os.path.exists(txt_path):
             # 가끔 압축 풀릴 때 폴더 구조가 다를 수 있음 (예외처리)
             print("❌ captions.txt를 찾을 수 없습니다.")
             sys.exit(1)
             
        df = pd.read_csv(txt_path)
        df.columns = [c.strip() for c in df.columns] # 공백 제거
        # 전체를 다 학습용으로 씁니다 (어차피 검증은 교수님 데이터로 할 거니까)
        df.to_csv(TRAIN_CSV, index=False)
        print("✅ Flickr8k 준비 완료!")

    return IMAGE_DIR, TRAIN_CSV

# --------------------------------------------------------
# [핵심] 병합 로더 (Flickr8k + Custom Data)
# --------------------------------------------------------
def get_train_loader(config, transform):
    datasets = []
    all_captions = []

    # 1. Flickr8k 준비
    f8k_img_dir, f8k_csv = prepare_flickr8k()
    df_f8k = pd.read_csv(f8k_csv)
    # config.train_subset_size가 설정되어 있어도, Flickr8k는 데이터 증강용이므로 
    # 보통 다 쓰는 게 좋지만, 빠른 테스트를 위해 제한이 있다면 적용
    if config.train_subset_size:
        df_f8k = df_f8k.iloc[:config.train_subset_size]
    
    all_captions.extend(df_f8k.iloc[:, 1].tolist())
    print(f"📦 [병합] Flickr8k 데이터: {len(df_f8k)}장 로드됨")

    # 2. 교수님(Custom) 데이터 준비
    if os.path.exists(config.TRAIN_CSV_FILE):
        df_custom = pd.read_csv(config.TRAIN_CSV_FILE)
        # 커스텀 데이터도 테스트 중이면 제한 적용
        if config.train_subset_size:
            df_custom = df_custom.iloc[:config.train_subset_size]
            
        all_captions.extend(df_custom.iloc[:, 1].tolist())
        print(f"📦 [병합] Custom 데이터: {len(df_custom)}장 로드됨")
    else:
        print(f"⚠️ 경고: Custom 데이터 파일({config.TRAIN_CSV_FILE})이 없습니다. Flickr8k만 사용합니다.")

    # 3. 통합 단어장(Vocab) 생성
    print("📚 통합 단어장(Vocab) 구축 중...")
    vocab = Vocabulary(freq_threshold=5)
    vocab.build_vocabulary(all_captions)
    print(f"✅ 전체 단어 개수: {len(vocab)}")

    # 4. 데이터셋 객체 생성 및 병합
    # (1) Flickr8k Dataset
    ds_f8k = FlickrDataset(
        f8k_img_dir, 
        f8k_csv, 
        vocab=vocab, 
        transform=transform, 
        is_train=True, 
        limit=config.train_subset_size
    )
    datasets.append(ds_f8k)

    # (2) Custom Dataset
    if os.path.exists(config.TRAIN_CSV_FILE):
        ds_custom = FlickrDataset(
            config.TRAIN_IMAGE_DIR, 
            config.TRAIN_CSV_FILE, 
            vocab=vocab, 
            transform=transform, 
            is_train=True, 
            limit=config.train_subset_size
        )
        datasets.append(ds_custom)

    # (3) ConcatDataset으로 합치기
    final_dataset = ConcatDataset(datasets)
    print(f"🚀 최종 학습 데이터 크기: {len(final_dataset)} 샘플")

    pad_idx = vocab.stoi["<PAD>"]
    loader = DataLoader(
        final_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        collate_fn=MyCollate(pad_idx=pad_idx), 
        num_workers=0
    )
    
    return loader, vocab

def get_val_loader(config, transform, vocab):
    # 검증은 '교수님 데이터(Custom)'로만 수행 (우리의 목표니까!)
    # Flickr8k는 학습 도움닫기용일 뿐입니다.
    dataset = FlickrDataset(
        config.VAL_IMAGE_DIR, 
        config.VAL_CSV_FILE, 
        vocab=vocab, 
        transform=transform, 
        is_train=False
    )
    
    pad_idx = vocab.stoi["<PAD>"]
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=False, 
        collate_fn=MyCollate(pad_idx=pad_idx), 
        num_workers=0
    )
    
    return loader

def build_vocab_from_train(config, transform):
    # Vocab을 만들 때도 병합된 데이터 기준으로 만들어야 함
    # get_train_loader 내부에서 Vocab을 만드므로, 로더를 만들고 Vocab만 리턴
    _, vocab = get_train_loader(config, transform)
    return vocab