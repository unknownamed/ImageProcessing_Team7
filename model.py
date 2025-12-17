# model.py
import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, embed_dim):
        super(EncoderCNN, self).__init__()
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

    def generate_caption(self, encoder_out, vocab, max_len=20):
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)
        device = encoder_out.device
        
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

# --------------------------------------------------------
# [팩토리 함수] Main에서 사용하는 함수
# --------------------------------------------------------
def build_model(config, vocab_size):
    encoder = EncoderCNN(config.embed_dim)
    decoder = DecoderRNN(
        embed_dim=config.embed_dim, 
        attention_dim=config.attention_dim, 
        decoder_dim=config.decoder_dim, 
        vocab_size=vocab_size,
        dropout=config.dropout
    )
    return encoder, decoder