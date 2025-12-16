import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from collections import Counter
import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider
from tqdm import tqdm  # 진행상황 바 표시

# NLTK 필수 데이터 다운로드
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

# ==========================================
# 1. Configuration (설정)
# ==========================================
class Config:
    # [경로 설정] 본인 컴퓨터 환경에 맞게 수정 필요
    TRAIN_IMAGE_DIR = "./student_data/data/TRAIN/images"
    TRAIN_CSV_FILE = "./student_data/data/TRAIN/train.csv"
    
    VAL_IMAGE_DIR = "./student_data/data/VAL/images"
    VAL_CSV_FILE = "./student_data/data/VAL/val.csv"
    
    OUTPUT_DIR = "./saved_models"
    RESULT_DIR = "./results"
    
    # [하이퍼파라미터]
    embed_dim = 256
    attention_dim = 256
    decoder_dim = 512
    dropout = 0.5
    batch_size = 16
    num_epochs = 1       # 테스트용으로 1 Epoch만 수행
    learning_rate = 4e-4
    image_size = 224
    
    # [데이터 제한] 빠른 테스트를 위해 학습 데이터를 100개만 사용 (None으로 하면 전체 사용)
    train_subset_size = 100 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. Vocabulary & Dataset
# ==========================================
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
        
        # [데이터 자르기] limit이 설정되어 있으면 그 개수만큼만 사용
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
            # 이미지가 없을 경우 흰색 더미 이미지 생성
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

# ==========================================
# 3. Model Architecture (ResNet + LSTM + Attention)
# ==========================================
class EncoderCNN(nn.Module):
    def __init__(self, embed_dim):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet101(pretrained=True)
        # 마지막 FC layer와 Pooling layer 제거 -> Feature map 유지
        modules = list(resnet.children())[:-2] 
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14))
        self.fine_tune(False) # 초기엔 ResNet 고정

    def forward(self, images):
        out = self.resnet(images)  # (Batch, 2048, H, W)
        out = self.adaptive_pool(out) # (Batch, 2048, 14, 14)
        out = out.permute(0, 2, 3, 1) # (Batch, 14, 14, 2048)
        return out

    def fine_tune(self, fine_tune=True):
        for p in self.resnet.parameters():
            p.requires_grad = False
        for c in list(self.resnet.children())[-2:]:
            for p in c.parameters():
                p.requires_grad = fine_tune

class Attention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention, self).__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        att1 = self.encoder_att(encoder_out)
        att2 = self.decoder_att(decoder_hidden)
        att_score = self.full_att(self.relu(att1 + att2.unsqueeze(1)))
        alpha = self.softmax(att_score)
        attention_weighted_encoding = (encoder_out * alpha).sum(dim=1)
        return attention_weighted_encoding, alpha

class DecoderRNN(nn.Module):
    def __init__(self, embed_dim, attention_dim, decoder_dim, vocab_size, encoder_dim=2048, dropout=0.5):
        super(DecoderRNN, self).__init__()
        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim) 
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim)
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(decoder_dim, vocab_size)
        self.init_weights()

    def init_weights(self):
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def init_hidden_state(self, encoder_out):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward(self, encoder_out, encoded_captions):
        # 학습용 Forward (Teacher Forcing)
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        vocab_size = self.embedding.num_embeddings
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)
        seq_len = encoded_captions.size(1)
        num_pixels = encoder_out.size(1)

        embeddings = self.embedding(encoded_captions)
        h, c = self.init_hidden_state(encoder_out)

        predictions = torch.zeros(batch_size, seq_len, vocab_size).to(device)
        alphas = torch.zeros(batch_size, seq_len, num_pixels).to(device)

        for t in range(seq_len - 1):
            attention_weighted_encoding, alpha = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding
            
            lstm_input = torch.cat([embeddings[:, t, :], attention_weighted_encoding], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            output = self.fc(self.dropout(h))
            
            predictions[:, t, :] = output
            # [수정] 3차원(Batch, Pixel, 1) -> 2차원(Batch, Pixel)으로 변경
            alphas[:, t, :] = alpha.squeeze(2)

        return predictions, alphas

    def generate_caption(self, encoder_out, vocab, max_len=20):
        # 평가용 추론 (Greedy Search)
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)
        
        h, c = self.init_hidden_state(encoder_out)
        
        word_idx = torch.tensor([vocab.stoi["<SOS>"]]).to(device)
        captions = []
        
        for _ in range(max_len):
            attention_weighted_encoding, alpha = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding
            
            embedding = self.embedding(word_idx)
            lstm_input = torch.cat([embedding, attention_weighted_encoding], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            output = self.fc(self.dropout(h))
            
            _, predicted = output.max(1)
            
            if predicted.item() == vocab.stoi["<EOS>"]:
                break
            
            captions.append(predicted.item())
            word_idx = predicted
            
        return [vocab.itos[idx] for idx in captions]

# ==========================================
# 4. Metrics Calculation
# ==========================================
def compute_metrics(ref_dict, hyp_dict):
    print("\n[평가 시작] 평가지표 계산 중... (잠시만 기다려주세요)")
    
    # BLEU-4
    smoothie = SmoothingFunction().method4
    references = []
    hypotheses = []
    for f in hyp_dict:
        references.append([ref_dict[f].split()])
        hypotheses.append(hyp_dict[f].split())
    bleu4 = corpus_bleu(references, hypotheses, smoothing_function=smoothie)

    # METEOR
    scores = []
    for f in hyp_dict:
        ref_tokens = ref_dict[f].split()
        hyp_tokens = hyp_dict[f].split()
        scores.append(meteor_score([ref_tokens], hyp_tokens))
    meteor = sum(scores) / len(scores)

    # CIDEr-D
    cider = Cider()
    cider_refs = {i: [ref_dict[f]] for i, f in enumerate(hyp_dict)}
    cider_hyps = {i: [hyp_dict[f]] for i, f in enumerate(hyp_dict)}
    cider_d, _ = cider.compute_score(cider_refs, cider_hyps)

    return bleu4, meteor, cider_d

# ==========================================
# 5. Main Execution
# ==========================================
def main():
    # -------------------
    # A. 학습 준비
    # -------------------
    transform = transforms.Compose([
        transforms.Resize((Config.image_size, Config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    
    print(f"1. 학습 데이터 로딩 (최대 {Config.train_subset_size}장 사용)...")
    train_dataset = FlickrDataset(
        Config.TRAIN_IMAGE_DIR, 
        Config.TRAIN_CSV_FILE, 
        transform=transform, 
        is_train=True, 
        limit=Config.train_subset_size
    )
    
    pad_idx = train_dataset.vocab.stoi["<PAD>"]
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.batch_size, 
        shuffle=True, 
        collate_fn=MyCollate(pad_idx=pad_idx), 
        num_workers=0
    )
    
    # -------------------
    # B. 모델 학습
    # -------------------
    encoder = EncoderCNN(Config.embed_dim).to(device)
    decoder = DecoderRNN(Config.embed_dim, Config.attention_dim, Config.decoder_dim, len(train_dataset.vocab)).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    params = list(decoder.parameters()) + list(encoder.resnet.parameters())
    optimizer = optim.Adam(params, lr=Config.learning_rate)
    
    print(f"2. 학습 시작! (Epoch: {Config.num_epochs})")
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

    print("3. 학습 완료! 모델을 저장합니다.")
    
    if not os.path.exists(Config.OUTPUT_DIR):
        os.makedirs(Config.OUTPUT_DIR)
    torch.save(encoder.state_dict(), os.path.join(Config.OUTPUT_DIR, "encoder_final.pth"))
    torch.save(decoder.state_dict(), os.path.join(Config.OUTPUT_DIR, "decoder_final.pth"))
    print(f"✅ 모델 저장 완료: {Config.OUTPUT_DIR}")

    # -------------------
    # C. 평가 (Inference)
    # -------------------
    print("4. 검증 데이터 평가 및 캡션 생성 중...")
    val_dataset = FlickrDataset(
        Config.VAL_IMAGE_DIR, 
        Config.VAL_CSV_FILE, 
        vocab=train_dataset.vocab, 
        transform=transform, 
        is_train=False
    )
    # 평가도 100장 정도만 먼저 해보는 것을 추천 (시간 관계상)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=MyCollate(pad_idx=pad_idx), num_workers=0)

    encoder.eval()
    decoder.eval()
    
    hyp_dict = {}
    
    with torch.no_grad():
        for i, (img, _, img_id) in enumerate(tqdm(val_loader, desc="Generating")):
            img = img.to(device)
            img_filename = img_id[0]
            
            features = encoder(img)
            generated_words = decoder.generate_caption(features, train_dataset.vocab)
            generated_sentence = ' '.join(generated_words)
            
            hyp_dict[img_filename] = generated_sentence
            
            # 테스트 시간이 너무 길면 아래 주석을 풀어서 100장만 하고 끊으세요
            if i >= 100: break 

    # -------------------
    # D. 점수 계산
    # -------------------
    val_df = pd.read_csv(Config.VAL_CSV_FILE)
    ref_dict = dict(zip(val_df.iloc[:, 0], val_df.iloc[:, 1]))
    
    # 생성된 캡션에 해당하는 정답만 추리기
    final_ref = {k: ref_dict[k] for k in hyp_dict.keys() if k in ref_dict}
    final_hyp = {k: v for k, v in hyp_dict.items() if k in ref_dict}

    if not os.path.exists(Config.RESULT_DIR):
        os.makedirs(Config.RESULT_DIR)
    
    # 결과 CSV 저장
    results_df = pd.DataFrame(list(final_hyp.items()), columns=['filename', 'caption'])
    results_df.to_csv(os.path.join(Config.RESULT_DIR, "generated.csv"), index=False)

    bleu4, meteor, cider_d = compute_metrics(final_ref, final_hyp)
    
    print("\n" + "="*40)
    print(f" [최종 평가 결과] (Train Subset: {Config.train_subset_size}개)")
    print(f" BLEU-4  : {bleu4:.4f}")
    print(f" METEOR  : {meteor:.4f}")
    print(f" CIDEr-D : {cider_d:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()