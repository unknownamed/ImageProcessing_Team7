import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    VisionEncoderDecoderModel, 
    ViTImageProcessor, 
    AutoTokenizer
)
from tqdm import tqdm

# Configuration
# Note: I preserved the 'stduent' typo from your request, assuming that is the actual folder name.
IMAGE_DIR = "./student_data/data/TRAIN/images"
CSV_FILE = "./student_data/data/TRAIN/train.csv"
MODEL_NAME = "nlpconnect/vit-gpt2-image-captioning" # A strong pre-trained baseline
OUTPUT_DIR = "./saved_caption_model"
BATCH_SIZE = 4  # Adjust based on your GPU memory
EPOCHS = 3
LEARNING_RATE = 5e-5
MAX_LENGTH = 32 # Max length of the caption

# 1. Custom Dataset Class
class ImageCaptioningDataset(Dataset):
    def __init__(self, csv_file, root_dir, processor, tokenizer, max_length=32):
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Assumption: CSV has columns like 'image_id' (or 'file_name') and 'caption'
        # Let's try to automatically detect or set them. 
        # Please ensure your CSV headers match these or change them below.
        self.image_col = self.df.columns[0] # Assuming first column is image name
        self.caption_col = self.df.columns[1] # Assuming second column is caption

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Get image path
        img_name = self.df.iloc[idx][self.image_col]
        img_path = os.path.join(self.root_dir, str(img_name))
        
        # Get caption
        caption = self.df.iloc[idx][self.caption_col]
        
        # Load and process image
        try:
            image = Image.open(img_path).convert("RGB")
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy tensor or handle error appropriately
            return self.__getitem__((idx + 1) % len(self))

        # Tokenize caption
        encoding = self.tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Labels are the input_ids, but we replace padding token id with -100 
        # so the loss function ignores them.
        labels = encoding.input_ids
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values.squeeze(),
            "labels": labels.squeeze()
        }

def train():
    # Check for GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU. GPU not detected.")
        print("If you have an NVIDIA GPU, please install PyTorch with CUDA support.")

    # 2. Load Pre-trained Model, Processor, and Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    feature_extractor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)
    
    # GPT2 specific configuration
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.decoder_start_token_id = tokenizer.bos_token_id

    model.to(device)

    # 3. Prepare Data
    dataset = ImageCaptioningDataset(
        csv_file=CSV_FILE,
        root_dir=IMAGE_DIR,
        processor=feature_extractor,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )
    
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 4. Optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    # 5. Training Loop
    model.train()
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        total_loss = 0
        progress_bar = tqdm(dataloader, desc="Training")
        
        for batch in progress_bar:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            # Backward pass
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / len(dataloader)
        print(f"Average Loss for Epoch {epoch + 1}: {avg_loss:.4f}")

    # 6. Save the Model
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    feature_extractor.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    train()
