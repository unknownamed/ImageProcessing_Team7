# config.py

class Config:
    # [데이터셋 설정]
    DATASET_TYPE = "Flickr30k" 
    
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
    batch_size = 32
    num_epochs = 15       # 테스트용으로 1 Epoch만 수행
    learning_rate = 4e-4
    image_size = 224
    
    # [데이터 제한] 빠른 테스트를 위해 학습 데이터를 100개만 사용 (None으로 하면 전체 사용)
    train_subset_size = None