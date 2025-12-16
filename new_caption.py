from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image
import torch

# Load the saved model
model_path = "./saved_caption_model"
model = VisionEncoderDecoderModel.from_pretrained(model_path)
feature_extractor = ViTImageProcessor.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def predict_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    
    pixel_values = feature_extractor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    # Generate caption
    generated_ids = model.generate(
        pixel_values, 
        max_length=30, 
        num_beams=4 # Beam search for better quality
    )
    
    caption = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return caption

# Test
# Replace with an actual image path from your data or a new image
test_image = "./stduent_data/data/train/images/sample_image.jpg" 
# print("Generated Caption:", predict_caption(test_image))
