# config.py

class Config:
    # [데이터셋 설정] 사용하고자 하는 데이터셋 종류 (Flickr8k, Flickr30k 등)
    DATASET_TYPE = "Flickr30k" 
    
    # [경로 설정] 데이터 및 결과물 저장 경로
    TRAIN_IMAGE_DIR = "./student_data/data/TRAIN/images"
    TRAIN_CSV_FILE = "./student_data/data/TRAIN/train.csv"
    
    VAL_IMAGE_DIR = "./student_data/data/VAL/images"
    VAL_CSV_FILE = "./student_data/data/VAL/val.csv"
    
    OUTPUT_DIR = "./saved_models"
    RESULT_DIR = "./results"
    
    # [하이퍼파라미터 설정] 모델 구조 및 학습 관련 파라미터
    embed_dim = 256        # 임베딩 차원
    attention_dim = 256    # 어텐션 차원
    decoder_dim = 512      # 디코더 LSTM 히든 사이즈
    dropout = 0.5          # 드롭아웃 비율
    
    batch_size = 32
    num_epochs = 15
    learning_rate = 4e-4
    image_size = 224       # 입력 이미지 크기 (ResNet/ViT 입력 규격)
    
    # [디버깅 옵션] 학습 데이터 서브셋 크기 (None: 전체 데이터 사용)
    train_subset_size = None