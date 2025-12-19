# model.py
import torch
import torch.nn as nn
import torchvision.models as models
#EVA 모델을 위한 import
import timm
# [수정 사항] Beam Search 로직에서 로그 소프트맥스 계산을 위해 F 추가
import torch.nn.functional as F

class EncoderEVA(nn.Module):
    def __init__(self, model_name='eva02_base_patch16_clip_224.merged2b'):
        super(EncoderEVA, self).__init__()

        # 1. timm 라이브러리로 모델 로드
        # pretrained=True: 학습된 가중치 다운로드
        # num_classes=0: 분류용 꼬리(Head)를 자르고 특징 추출기만 남김
        self.eva = timm.create_model(model_name, pretrained=True, num_classes=0)

        # 2. 모델의 출력 차원(Feature Dimension) 자동 저장
        # build_model 함수에서 이 값을 읽어서 Decoder에게 알려줍니다.
        # (예: Base 모델은 768, Large 모델은 1024)
        self.embed_dim = self.eva.num_features

        # 3. 초기화 시 가중치 동결 (학습 안 되게 막음)
        self.fine_tune(False)

    def forward(self, images):
        # EVA02 모델을 통과시켜 특징 추출
        # 결과 형태: [Batch, 1(CLS_Token) + Num_Patches, Embed_Dim]
        features = self.eva.forward_features(images)

        # 캡셔닝 모델의 Attention은 이미지의 '공간 정보(Patch)'를 봐야 합니다.
        # 맨 앞에 있는 CLS 토큰(전체 요약)은 떼어내고, 나머지 패치 토큰들만 반환합니다.
        spatial_features = features[:, 1:, :]

        return spatial_features

    def fine_tune(self, fine_tune=True):
        for p in self.eva.parameters():
            p.requires_grad = fine_tune

class EncoderCNN(nn.Module):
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
        out = out.permute(0, 2, 3, 1) 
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

    # 기존 generate_caption 텍스트 보존 및 성능 향상을 위해 내부에서 beam_search 호출로 변경
    def generate_caption(self, encoder_out, vocab, max_len=20):
        """
        기존 구조를 유지 -> beam_search 결과를 반환하도록 수정
        """
        # [수정 사항] main.py와의 호환성(2개 반환값)을 위해 (words, alphas) 구조로 변경
        caption_indices, alphas = self.beam_search(encoder_out, vocab, beam_size=3, max_len=max_len)
        
        decoded_words = [vocab.itos[idx] for idx in caption_indices 
                        if idx not in [vocab.stoi["<SOS>"], vocab.stoi["<EOS>"], vocab.stoi["<PAD>"]]]
        
        return decoded_words, alphas # [수정 사항] 시각화 함수에 전달할 alphas를 함께 반환

    # [수정 사항] DecoderRNN 클래스 메서드 추가 (기본 텍스트 및 로직 보존)
    def beam_search(self, features, vocab, beam_size=3, max_len=20):
        """
        Greedy Search의 한계를 극복하기 위해 Beam Search 도입
        기존 대비 성능: 문법적 완성도가 높아지고 지역 최적해(Local Optimum) 방지
        """
        k = beam_size
        vocab_size = len(vocab)
        device = features.device # [수정 사항] 장치 정보 명시적 추출
    
        # 1. 초기 상태 설정
        # features: (1, 14, 14, 2048) -> (1, 196, 2048)로 변환
        encoder_dim = features.size(-1)
        features_flat = features.view(1, -1, encoder_dim)
        
        h, c = self.init_hidden_state(features_flat)
    
        # k개만큼 복제 및 메모리 연속성 확보(contiguous)
        h = h.expand(k, -1).contiguous()
        c = c.expand(k, -1).contiguous()
        encoder_out = features_flat.expand(k, -1, -1).contiguous()
    
        # (k, 1) 크기의 시작 단어 토큰 생성
        prev_words = torch.LongTensor([[vocab.stoi['<SOS>']]] * k).to(device)
    
        # 각 beam의 로그 확률 합 저장
        top_k_scores = torch.zeros(k, 1).to(device)
        
        # [수정 사항] 생성된 단어 인덱스를 저장할 텐서 (k, 1)
        seqs = prev_words
        
        # [수정 사항] 시각화를 위해 각 빔의 어텐션 가중치(alpha)를 추적할 리스트 추가
        seqs_alpha = [[] for _ in range(k)]
    
        # 완성된 시퀀스 저장 리스트
        complete_seqs = []
        complete_seqs_scores = []
        complete_seqs_alpha = [] # [수정 사항] 완성된 시퀀스의 어텐션 저장용
    
        step = 1
    
        while step < max_len:
            # 현재 단어 임베딩
            embeddings = self.embedding(prev_words).squeeze(1) # (k, embed_dim)
        
            # Attention 적용
            attention_weighted_encoding, alpha = self.attention(encoder_out, h)
        
            gate = self.sigmoid(self.f_beta(h))
            attention_weighted_encoding = gate * attention_weighted_encoding
        
            # [수정 사항] 정의되지 않았던 self.decode_step 대신 클래스의 self.lstm 호출
            h, c = self.lstm(torch.cat([embeddings, attention_weighted_encoding], dim=1), (h, c))
        
            # 다음 단어 예측 점수
            preds = self.fc(self.dropout(h)) # (k, vocab_size)
            scores = F.log_softmax(preds, dim=1)
        
            # 현재까지의 점수와 합산
            scores = top_k_scores + scores # (k, vocab_size)
        
            # 모든 후보 중 상위 k개 추출
            if step == 1:
                top_k_scores, top_k_words = scores[0].topk(k, 0, True, True)
            else:
                top_k_scores, top_k_words = scores.view(-1).topk(k, 0, True, True)
            
            # 단어 인덱스와 어떤 beam에서 왔는지 계산
            prev_beam_indices = top_k_words // vocab_size
            next_word_indices = top_k_words % vocab_size
        
            # 시퀀스 업데이트
            seqs = torch.cat([seqs[prev_beam_indices], next_word_indices.unsqueeze(1)], dim=1)
            
            # [수정 사항] 각 빔의 어텐션 가중치 히스토리 업데이트
            new_seqs_alpha = []
            for i, beam_idx in enumerate(prev_beam_indices):
                new_seqs_alpha.append(seqs_alpha[beam_idx] + [alpha[beam_idx].cpu()])
            seqs_alpha = new_seqs_alpha
            
            # 완성된 문장(<EOS>) 확인
            incomplete_indices = []
            for i, word in enumerate(next_word_indices):
                if word.item() == vocab.stoi['<EOS>']:
                    complete_seqs.append(seqs[i].tolist())
                    complete_seqs_scores.append(top_k_scores[i].item())
                    complete_seqs_alpha.append(seqs_alpha[i]) # [수정 사항] 어텐션 데이터 함께 저장
                else:
                    incomplete_indices.append(i)
                
            if len(incomplete_indices) == 0: break
        
            # 미완성 beam들로 다음 스텝 준비
            seqs = seqs[incomplete_indices]
            h = h[prev_beam_indices[incomplete_indices]]
            c = c[prev_beam_indices[incomplete_indices]]
            encoder_out = encoder_out[prev_beam_indices[incomplete_indices]]
            top_k_scores = top_k_scores[incomplete_indices].unsqueeze(1)
            prev_words = next_word_indices[incomplete_indices].unsqueeze(1)
            seqs_alpha = [seqs_alpha[i] for i in incomplete_indices] # [수정 사항] 어텐션 데이터 업데이트
        
            step += 1

        # 완성된 문장이 없으면 현재 살아남은 가장 높은 확률의 문장 반환
        if len(complete_seqs) == 0:
            return seqs[0].tolist(), seqs_alpha[0]
        
        # 가장 로그 확률 합이 높은 인덱스 선택
        idx = complete_seqs_scores.index(max(complete_seqs_scores))
        return complete_seqs[idx], complete_seqs_alpha[idx]

# --------------------------------------------------------
# [팩토리 함수] Main에서 사용하는 함수
# --------------------------------------------------------
def build_model(config, vocab_size):
    #encoder = EncoderCNN()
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