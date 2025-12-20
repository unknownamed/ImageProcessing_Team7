# dataset.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
from collections import Counter
import nltk
import sys
import subprocess
import shutil

# [중요] Kaggle 인증키 위치 설정
os.environ['KAGGLE_CONFIG_DIR'] = os.getcwd()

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
                ds_name = os.path.basename(root_dir)
                print(f"⚠️ [{ds_name}] 데이터 {limit}개 사용")

        self.transform = transform
        self.imgs = self.df.iloc[:, 0]
        self.captions = self.df.iloc[:, 1]
        
        if vocab is not None:
            self.vocab = vocab
        elif is_train:
            self.vocab = Vocabulary(freq_threshold)
            self.vocab.build_vocabulary(self.captions.tolist())
        else:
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
# [Helper] 스마트 경로 탐색 함수
# --------------------------------------------------------
def find_flickr30k_files(base_dir):
    """
    폴더를 뒤져서 results.csv와 이미지가 잔뜩 든 폴더를 찾아냅니다.
    """
    found_csv = None
    found_img_dir = None
    
    # os.walk로 모든 하위 폴더 탐색
    for root, dirs, files in os.walk(base_dir):
        # 1. CSV 찾기
        if "results.csv" in files:
            found_csv = os.path.join(root, "results.csv")
        
        # 2. 이미지 폴더 찾기 (jpg가 100장 이상 있는 곳을 이미지 폴더로 간주)
        jpg_count = len([f for f in files if f.lower().endswith(".jpg")])
        if jpg_count > 100:
            found_img_dir = root
            
        # 둘 다 찾았으면 중단
        if found_csv and found_img_dir:
            break
            
    return found_img_dir, found_csv

# --------------------------------------------------------
# [자동화 함수 1] Flickr8k 준비 (기존 유지)
# --------------------------------------------------------
def prepare_flickr8k():
    BASE_DIR = "./student_data/data/flickr8k"
    IMAGE_DIR = os.path.join(BASE_DIR, "Images")
    TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
    
    if os.path.exists(IMAGE_DIR) and os.path.exists(TRAIN_CSV):
        return IMAGE_DIR, TRAIN_CSV

    print(f"\n🚀 [Flickr8k 자동 다운로드] 경로: {BASE_DIR}")
    if not os.path.exists(BASE_DIR): os.makedirs(BASE_DIR)

    if not os.path.exists(IMAGE_DIR):
        print("⬇️  Kaggle에서 데이터 받는 중 (8k)...")
        if not os.path.exists('kaggle.json'):
            sys.exit("❌ 오류: 프로젝트 폴더에 'kaggle.json' 파일이 없습니다!")

        try: import kaggle
        except ImportError: subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        os.chmod('kaggle.json', 0o600)

        cmd = f"kaggle datasets download -d adityajn105/flickr8k -p {BASE_DIR} --unzip"
        if os.system(cmd) != 0: sys.exit("❌ 다운로드 실패!")

    if not os.path.exists(TRAIN_CSV):
        print("🔨 CSV 변환 중...")
        txt_path = os.path.join(BASE_DIR, "captions.txt")
        if not os.path.exists(txt_path): sys.exit("❌ captions.txt 없음")
        df = pd.read_csv(txt_path)
        df.columns = [c.strip() for c in df.columns]
        df.to_csv(TRAIN_CSV, index=False)
        print("✅ Flickr8k 준비 완료!")

    return IMAGE_DIR, TRAIN_CSV

# --------------------------------------------------------
# [자동화 함수 2] Flickr30k 준비 (스마트 탐색 적용)
# --------------------------------------------------------
def prepare_flickr30k():
    BASE_DIR = "./student_data/data/flickr30k"
    FINAL_TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
    
    print(f"\n🚀 [Flickr30k 준비] 기준 경로: {BASE_DIR}")
    
    # 1. 일단 폴더 뒤져서 파일이 있나 확인
    real_img_dir, raw_csv_path = find_flickr30k_files(BASE_DIR)
    
    # 2. 파일이 없으면 다운로드 시도
    if not real_img_dir or not raw_csv_path:
        print("🔍 파일이 감지되지 않아 다운로드를 시작합니다...")
        if not os.path.exists(BASE_DIR): os.makedirs(BASE_DIR)
        
        if not os.path.exists('kaggle.json'):
            sys.exit("❌ 오류: 프로젝트 폴더에 'kaggle.json' 파일이 없습니다!")
            
        try: import kaggle
        except ImportError: subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        os.chmod('kaggle.json', 0o600)
        
        # BASE_DIR에 바로 다운로드
        cmd = f"kaggle datasets download -d hsankesara/flickr-image-dataset -p {BASE_DIR} --unzip"
        if os.system(cmd) != 0: sys.exit("❌ 다운로드 실패!")
        
        # 다운로드 후 다시 찾기
        real_img_dir, raw_csv_path = find_flickr30k_files(BASE_DIR)
        
        if not real_img_dir or not raw_csv_path:
            sys.exit("❌ 오류: 다운로드 후에도 데이터 파일(results.csv 또는 이미지폴더)을 찾을 수 없습니다.")

    # 3. CSV 변환 (results.csv -> train.csv)
    # 이미 변환된 파일이 있고 경로도 찾았으면 바로 리턴
    if os.path.exists(FINAL_TRAIN_CSV) and os.path.exists(real_img_dir):
        return real_img_dir, FINAL_TRAIN_CSV
        
    print(f"🔨 CSV 변환 중 (원본: {os.path.basename(raw_csv_path)})...")
    try:
        df = pd.read_csv(raw_csv_path, sep='|', on_bad_lines='skip', engine='python')
    except:
        df = pd.read_csv(raw_csv_path, sep='|', error_bad_lines=False, engine='python')
        
    df.columns = [c.strip() for c in df.columns]
    df = df[['image_name', 'comment']].dropna()
    df.rename(columns={'image_name': 'image', 'comment': 'caption'}, inplace=True)
    df.to_csv(FINAL_TRAIN_CSV, index=False)
    
    print(f"✅ Flickr30k 준비 완료! (이미지 경로: {real_img_dir})")
    return real_img_dir, FINAL_TRAIN_CSV

# --------------------------------------------------------
# [핵심] 병합 로더
# --------------------------------------------------------
def get_train_loader(config, transform):
    datasets = []
    all_captions = []

    # 1. Base Dataset
    dataset_type = getattr(config, 'DATASET_TYPE', 'Flickr8k')
    
    if dataset_type == 'Flickr30k':
        base_img_dir, base_csv = prepare_flickr30k()
        print("📦 [Base] Flickr30k 선택됨")
    else:
        base_img_dir, base_csv = prepare_flickr8k()
        print("📦 [Base] Flickr8k 선택됨")

    df_base = pd.read_csv(base_csv)
    if config.train_subset_size:
        df_base = df_base.iloc[:config.train_subset_size]
    
    all_captions.extend(df_base.iloc[:, 1].tolist())
    print(f"   -> Base 데이터: {len(df_base)}장")

    # 2. Custom Dataset
    if os.path.exists(config.TRAIN_CSV_FILE):
        df_custom = pd.read_csv(config.TRAIN_CSV_FILE)
        if config.train_subset_size:
            df_custom = df_custom.iloc[:config.train_subset_size]
        all_captions.extend(df_custom.iloc[:, 1].tolist())
        print(f"📦 [Custom] 데이터: {len(df_custom)}장")
    else:
        print(f"⚠️ 경고: Custom 데이터({config.TRAIN_CSV_FILE})가 없습니다.")

    # 3. 통합 Vocab
    print("📚 통합 단어장(Vocab) 구축 중...")
    vocab = Vocabulary(freq_threshold=5)
    vocab.build_vocabulary(all_captions)
    print(f"✅ 전체 단어 개수: {len(vocab)}")

    # 4. 병합
    ds_base = FlickrDataset(
        base_img_dir, base_csv, vocab=vocab, transform=transform, 
        is_train=True, limit=config.train_subset_size
    )
    datasets.append(ds_base)

    if os.path.exists(config.TRAIN_CSV_FILE):
        ds_custom = FlickrDataset(
            config.TRAIN_IMAGE_DIR, config.TRAIN_CSV_FILE, vocab=vocab, transform=transform, 
            is_train=True, limit=config.train_subset_size
        )
        datasets.append(ds_custom)

    final_dataset = ConcatDataset(datasets)
    print(f"🚀 최종 학습 데이터 크기: {len(final_dataset)} 샘플")

    pad_idx = vocab.stoi["<PAD>"]
    loader = DataLoader(
        final_dataset, batch_size=config.batch_size, shuffle=True, 
        collate_fn=MyCollate(pad_idx=pad_idx), num_workers=0
    )
    
    return loader, vocab

def get_val_loader(config, transform, vocab):
    dataset = FlickrDataset(
        config.VAL_IMAGE_DIR, config.VAL_CSV_FILE, vocab=vocab, transform=transform, is_train=False
    )
    
    pad_idx = vocab.stoi["<PAD>"]
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, 
        collate_fn=MyCollate(pad_idx=pad_idx), num_workers=0
    )
    return loader

def build_vocab_from_train(config, transform):
    _, vocab = get_train_loader(config, transform)
    return vocab