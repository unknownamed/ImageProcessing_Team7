# dataset.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from collections import Counter
import nltk

# [위치 이동됨] 토큰화에 필요한 데이터 다운로드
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
                print(f"⚠️ 학습 데이터를 상위 {limit}개로 제한했습니다. (빠른 테스트용)")

        self.transform = transform
        self.imgs = self.df.iloc[:, 0]
        self.captions = self.df.iloc[:, 1]
        
        if is_train:
            self.vocab = Vocabulary(freq_threshold)
            self.vocab.build_vocabulary(self.captions.tolist())
        else:
            self.vocab = vocab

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
# [팩토리 함수] Main에서 사용하는 함수들
# --------------------------------------------------------

def get_train_loader(config, transform):
    dataset = FlickrDataset(
        config.TRAIN_IMAGE_DIR, 
        config.TRAIN_CSV_FILE, 
        transform=transform, 
        is_train=True, 
        limit=config.train_subset_size
    )
    
    pad_idx = dataset.vocab.stoi["<PAD>"]
    loader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        collate_fn=MyCollate(pad_idx=pad_idx), 
        num_workers=0
    )
    
    return loader, dataset.vocab

def get_val_loader(config, transform, vocab):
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
    temp_dataset = FlickrDataset(
        config.TRAIN_IMAGE_DIR, 
        config.TRAIN_CSV_FILE, 
        transform=transform, 
        is_train=True, 
        limit=config.train_subset_size
    )
    return temp_dataset.vocab