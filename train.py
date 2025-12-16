import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence
from PIL import Image
from collections import Counter
import nltk

# NLTK 다운로드 (토큰화를 위해 필요)
nltk.download('punkt')
nltk.download('punkt_tab')

# ==========================================
# 1. Configuration (설정)
# ==========================================
class Config:
    IMAGE_DIR = "./student_data/data/TRAIN/images"
    CSV_FILE = "./student_data/data/TRAIN/train.csv"
    OUTPUT_DIR = "./saved_models"
    
    # 하이퍼파라미터
    embed_dim = 256
    attention_dim = 256
    decoder_dim = 512
    dropout = 0.5
    batch_size = 16   # 메모리 부족하면 줄이세요
    num_epochs = 5
    learning_rate = 4e-4
    
    # 이미지 처리
    image_size = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. Vocabulary Builder (단어장 만들기)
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
        
        return [
            self.stoi[token] if token in self.stoi else self.stoi["<UNK>"]
            for token in tokenized_text
        ]

# ==========================================
# 3. Custom Dataset (데이터 로더)
# ==========================================
class FlickrDataset(Dataset):
    def __init__(self, root_dir, captions_file, transform=None, freq_threshold=5):
        self.root_dir = root_dir
        self.df = pd.read_csv(captions_file)
        self.transform = transform
        
        # 이미지와 캡션 컬럼 찾기
        self.imgs = self.df.iloc[:, 0]
        self.captions = self.df.iloc[:, 1]
        
        # 단어장 구축
        self.vocab = Vocabulary(freq_threshold)
        self.vocab.build_vocabulary(self.captions.tolist())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        caption = self.captions[index]
        img_id = self.imgs[index]
        img = Image.open(os.path.join(self.root_dir, str(img_id))).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        numericalized_caption = [self.vocab.stoi["<SOS>"]]
        numericalized_caption += self.vocab.numericalize(caption)
        numericalized_caption.append(self.vocab.stoi["<EOS>"])

        return img, torch.tensor(numericalized_caption)

# 배치 처리를 위한 Collate 함수 (길이가 다른 문장을 패딩으로 맞춤)
class MyCollate:
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0].unsqueeze(0) for item in batch]
        imgs = torch.cat(imgs, dim=0)
        targets = [item[1] for item in batch]
        targets = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=self.pad_idx)
        return imgs, targets

# ==========================================
# 4. Model Architecture (CNN Encoder + Attention Decoder)
# ==========================================
class EncoderCNN(nn.Module):
    def __init__(self, embed_dim):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet101(pretrained=True) # ResNet-101 사용 (교수님 만족)
        
        # 마지막 분류층(fc)과 풀링층(avgpool) 제거 -> 특징 맵(Feature Map) 얻기 위함
        modules = list(resnet.children())[:-2] 
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14)) # 크기 고정
        self.fine_tune()

    def forward(self, images):
        out = self.resnet(images)  # (Batch, 2048, H, W)
        out = self.adaptive_pool(out) # (Batch, 2048, 14, 14)
        out = out.permute(0, 2, 3, 1) # (Batch, 14, 14, 2048)
        return out

    def fine_tune(self, fine_tune=True):
        # 초기엔 CNN 학습 끄고(Freeze), 나중에 켜는 전략 추천
        for p in self.resnet.parameters():
            p.requires_grad = False
        # 마지막 몇 개 레이어만 학습 (선택 사항)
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
        # LSTMCell: 입력으로 [이미지컨텍스트 + 단어임베딩]을 받음
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim) 
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim) # Gate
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
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        vocab_size = self.embedding.num_embeddings
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim) # (Batch, 196, 2048)
        num_pixels = encoder_out.size(1)
        seq_len = encoded_captions.size(1)

        embeddings = self.embedding(encoded_captions)
        h, c = self.init_hidden_state(encoder_out)

        predictions = torch.zeros(batch_size, seq_len, vocab_size).to(device)
        alphas = torch.zeros(batch_size, seq_len, num_pixels).to(device)

        # 타임스텝별로 루프를 돌며 단어 생성 (GPT 아님! 직접 구현한 LSTM)
        for t in range(seq_len - 1): # <EOS> 제외
            attention_weighted_encoding, alpha = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h)) # Gating scalar
            attention_weighted_encoding = gate * attention_weighted_encoding
            
            lstm_input = torch.cat([embeddings[:, t, :], attention_weighted_encoding], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            output = self.fc(self.dropout(h))
            
            predictions[:, t, :] = output
            alphas[:, t, :] = alpha

        return predictions, alphas

# ==========================================
# 5. Main Training Loop
# ==========================================
def train():
    # 데이터셋 설정
    transform = transforms.Compose([
        transforms.Resize((Config.image_size, Config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])
    
    dataset = FlickrDataset(
        root_dir=Config.IMAGE_DIR, 
        captions_file=Config.CSV_FILE, 
        transform=transform
    )
    
    pad_idx = dataset.vocab.stoi["<PAD>"]
    dataloader = DataLoader(
        dataset, 
        batch_size=Config.batch_size, 
        shuffle=True, 
        collate_fn=MyCollate(pad_idx=pad_idx),
        num_workers=2
    )
    
    # 모델 초기화
    encoder = EncoderCNN(Config.embed_dim).to(device)
    decoder = DecoderRNN(
        embed_dim=Config.embed_dim,
        attention_dim=Config.attention_dim,
        decoder_dim=Config.decoder_dim,
        vocab_size=len(dataset.vocab)
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    params = list(decoder.parameters()) + list(encoder.resnet.parameters())
    optimizer = optim.Adam(params, lr=Config.learning_rate)
    
    print(f"학습 시작! Vocab Size: {len(dataset.vocab)}")

    for epoch in range(Config.num_epochs):
        encoder.train()
        decoder.train()
        total_loss = 0
        
        for idx, (imgs, captions) in enumerate(dataloader):
            imgs = imgs.to(device)
            captions = captions.to(device)
            
            optimizer.zero_grad()
            
            # 1. 인코더: 이미지 특징 추출
            features = encoder(imgs)
            
            # 2. 디코더: 캡션 생성 (Teacher Forcing)
            outputs, _ = decoder(features, captions)
            
            # 3. Loss 계산 (Padding 제외하고 계산)
            # targets: <SOS> ~ <EOS>
            # outputs: <SOS> 가 들어갔을 때 나온 첫 예측 단어 ~
            targets = captions[:, 1:] # <SOS> 제거 (정답)
            outputs = outputs[:, :-1, :] # 길이를 맞춤 (예측)
            
            loss = criterion(outputs.reshape(-1, outputs.shape[2]), targets.reshape(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{Config.num_epochs}], Step [{idx}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        print(f"Epoch {epoch+1} Average Loss: {total_loss/len(dataloader):.4f}")
        
        # 모델 저장
        if not os.path.exists(Config.OUTPUT_DIR):
            os.makedirs(Config.OUTPUT_DIR)
        torch.save(encoder.state_dict(), os.path.join(Config.OUTPUT_DIR, f"encoder-{epoch+1}.pth"))
        torch.save(decoder.state_dict(), os.path.join(Config.OUTPUT_DIR, f"decoder-{epoch+1}.pth"))

if __name__ == "__main__":
    train()