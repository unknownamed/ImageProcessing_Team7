# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import timm

class EncoderEVA(nn.Module):
    """
    EVA-02 모델 기반의 이미지 인코더.
    사전 학습된 가중치를 활용하여 이미지에서 특징 맵(Feature Map)을 추출합니다.
    """
    def __init__(self, model_name='eva02_base_patch16_clip_224.merged2b'):
        super(EncoderEVA, self).__init__()
        
        # 사전 학습 모델 로드 (Classification Head 제거)
        self.eva = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.embed_dim = self.eva.num_features
        
        # 전이 학습을 위한 초기 가중치 동결
        self.fine_tune(False)

    def forward(self, images):
        """
        Args:
            images (torch.Tensor): [Batch, 3, 224, 224] 크기의 입력 이미지
            
        Returns:
            spatial_features (torch.Tensor): [Batch, Num_Patches, Embed_Dim] 형태의 특징 맵
            (CLS 토큰을 제외한 패치 토큰들만 반환)
        """
        features = self.eva.forward_features(images)
        spatial_features = features[:, 1:, :] # CLS 토큰 제거
        return spatial_features

    def fine_tune(self, fine_tune=True):
        """
        인코더의 전체 레이어에 대한 그래디언트 업데이트 여부를 설정합니다.
        """
        for p in self.eva.parameters():
            p.requires_grad = fine_tune

class EncoderCNN(nn.Module):
    """
    ResNet-101 기반의 이미지 인코더 (Baseline).
    마지막 2개의 레이어를 제외한 특징 추출기를 사용합니다.
    """
    def __init__(self, embed_dim=None):
        super(EncoderCNN, self).__init__()
        self.embed_dim = 2048
        resnet = models.resnet101(pretrained=True)
        modules = list(resnet.children())[:-2] 
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14))
        self.fine_tune(False)

    def forward(self, images):
        out = self.resnet(images) 
        out = self.adaptive_pool(out) 
        out = out.permute(0, 2, 3, 1) # [Batch, H, W, Dim]으로 변환
        return out

    def fine_tune(self, fine_tune=True):
        for p in self.resnet.parameters():
            p.requires_grad = False
        # 마지막 2개 블록만 미세 조정 허용
        for c in list(self.resnet.children())[-2:]:
            for p in c.parameters():
                p.requires_grad = fine_tune

class Attention(nn.Module):
    """
    Bahdanau Attention (Soft Attention) 메커니즘.
    디코더의 현재 상태와 인코더의 출력 간의 연관성을 계산하여 문맥 벡터(Context Vector)를 생성합니다.
    """
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention, self).__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        """
        Args:
            encoder_out: [Batch, Num_Pixels, Encoder_Dim]
            decoder_hidden: [Batch, Decoder_Dim]
            
        Returns:
            attention_weighted_encoding: Attention 가중치가 적용된 인코더 출력의 합
            alpha: 각 픽셀(패치)에 대한 Attention 가중치
        """
        att1 = self.encoder_att(encoder_out)
        att2 = self.decoder_att(decoder_hidden)
        att_score = self.full_att(self.relu(att1 + att2.unsqueeze(1)))
        alpha = self.softmax(att_score)
        attention_weighted_encoding = (encoder_out * alpha).sum(dim=1)
        return attention_weighted_encoding, alpha

class DecoderRNN(nn.Module):
    """
    LSTM 기반의 캡션 생성 디코더.
    Attention 메커니즘을 사용하여 이미지의 특정 부분에 집중하며 단어를 순차적으로 생성합니다.
    """
    def __init__(self, embed_dim, attention_dim, decoder_dim, vocab_size, encoder_dim=2048, dropout=0.5):
        super(DecoderRNN, self).__init__()
        self.attention = Attention(encoder_dim, decoder_dim, attention_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim) 
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.f_beta = nn.Linear(decoder_dim, encoder_dim) # Sigmoid Gate용
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(decoder_dim, vocab_size)
        self.init_weights()

    def init_weights(self):
        """임베딩 및 FC 레이어 가중치 초기화"""
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def init_hidden_state(self, encoder_out):
        """인코더 출력을 평균내어 LSTM의 초기 Hidden/Cell State 생성"""
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward(self, encoder_out, encoded_captions):
        """
        Teacher Forcing 방식으로 학습 시 사용되는 순전파 함수.
        """
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        vocab_size = self.embedding.num_embeddings
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)
        seq_len = encoded_captions.size(1)
        num_pixels = encoder_out.size(1)

        embeddings = self.embedding(encoded_captions)
        h, c = self.init_hidden_state(encoder_out)
        device = encoder_out.device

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
            alphas[:, t, :] = alpha.squeeze(2)

        return predictions, alphas

    def generate_caption(self, encoder_out, vocab, max_len=20):
        """
        추론(Inference) 시 호출되는 함수. Beam Search를 통해 캡션을 생성합니다.
        
        Returns:
            decoded_words (list): 생성된 단어들의 리스트
            alphas (list): 각 생성 단계에서의 Attention 가중치 리스트
        """
        caption_indices, alphas = self.beam_search(encoder_out, vocab, beam_size=3, max_len=max_len)
        
        decoded_words = [vocab.itos[idx] for idx in caption_indices 
                        if idx not in [vocab.stoi["<SOS>"], vocab.stoi["<EOS>"], vocab.stoi["<PAD>"]]]
        
        return decoded_words, alphas

    def beam_search(self, features, vocab, beam_size=3, max_len=20):
        """
        Beam Search 알고리즘을 사용하여 최적의 캡션 시퀀스를 탐색합니다.
        """
        k = beam_size
        vocab_size = len(vocab)
        device = features.device
    
        # 1. 초기 상태 설정
        encoder_dim = features.size(-1)
        features_flat = features.view(1, -1, encoder_dim)
        
        h, c = self.init_hidden_state(features_flat)
    
        # Beam Size(k)만큼 텐서 확장
        h = h.expand(k, -1).contiguous()
        c = c.expand(k, -1).contiguous()
        encoder_out = features_flat.expand(k, -1, -1).contiguous()
    
        # 시작 토큰 설정
        prev_words = torch.LongTensor([[vocab.stoi['<SOS>']]] * k).to(device)
    
        # 점수 및 시퀀스 초기화
        top_k_scores = torch.zeros(k, 1).to(device)
        seqs = prev_words
        seqs_alpha = [[] for _ in range(k)]
    
        complete_seqs = []
        complete_seqs_scores = []
        complete_seqs_alpha = []
    
        step = 1
    
        while step < max_len:
            embeddings = self.embedding(prev_words).squeeze(1)
        
            # Attention 및 LSTM 단계 수행
            attention_weighted_encoding, alpha = self.attention(encoder_out, h)
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding
        
            h, c = self.lstm(torch.cat([embeddings, attention_weighted_encoding], dim=1), (h, c))
        
            # 다음 단어 예측 (Log Softmax)
            preds = self.fc(self.dropout(h))
            scores = F.log_softmax(preds, dim=1)
            scores = top_k_scores + scores
        
            # 상위 k개 후보 선정
            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)
            
            prev_beam_indices = top_k_words // vocab_size
            next_word_indices = top_k_words % vocab_size
        
            # 시퀀스 및 Attention 히스토리 업데이트
            seqs = torch.cat([seqs[prev_beam_indices], next_word_indices.unsqueeze(1)], dim=1)
            
            new_seqs_alpha = []
            for i, beam_idx in enumerate(prev_beam_indices):
                new_seqs_alpha.append(seqs_alpha[beam_idx] + [alpha[beam_idx].cpu()])
            seqs_alpha = new_seqs_alpha
            
            # <EOS> 토큰 확인 (완성된 문장 처리)
            incomplete_indices = []
            for i, word in enumerate(next_word_indices):
                if word.item() == vocab.stoi['<EOS>']:
                    complete_seqs.append(seqs[i].tolist())
                    complete_seqs_scores.append(top_k_scores[i].item())
                    complete_seqs_alpha.append(seqs_alpha[i])
                else:
                    incomplete_indices.append(i)
                
            if len(incomplete_indices) == 0: 
                break
        
            # 미완성 시퀀스에 대한 상태 업데이트
            seqs = seqs[incomplete_indices]
            h = h[prev_beam_indices[incomplete_indices]]
            c = c[prev_beam_indices[incomplete_indices]]
            encoder_out = encoder_out[prev_beam_indices[incomplete_indices]]
            top_k_scores = top_k_scores[incomplete_indices].unsqueeze(1)
            prev_words = next_word_indices[incomplete_indices].unsqueeze(1)
            seqs_alpha = [seqs_alpha[i] for i in incomplete_indices]
        
            step += 1

        # 결과 반환 (완성된 문장이 없으면 현재 최고 점수 문장 반환)
        if len(complete_seqs) == 0:
            return seqs[0].tolist(), seqs_alpha[0]
        
        idx = complete_seqs_scores.index(max(complete_seqs_scores))
        return complete_seqs[idx], complete_seqs_alpha[idx]

def build_model(config, vocab_size):
    """
    설정(config)에 따라 인코더와 디코더 모델을 생성하고 반환합니다.
    """
    # Encoder 선택 (기본값: EVA02)
    encoder = EncoderEVA()
    
    decoder = DecoderRNN(
        embed_dim=config.embed_dim, 
        attention_dim=config.attention_dim, 
        decoder_dim=config.decoder_dim, 
        vocab_size=vocab_size,
        dropout=config.dropout,
        encoder_dim=encoder.embed_dim
    )
    return encoder, decoder