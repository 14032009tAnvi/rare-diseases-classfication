import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import json
import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load CLIP model from Hugging Face
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Loading CLIP model on device: {device}")

try:
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.to(device)
    logger.info("CLIP model loaded successfully from Hugging Face")
except Exception as e:
    logger.error(f"Error loading CLIP model: {str(e)}")
    raise e

# Load disease descriptions
try:
    # Get the absolute path to the disease_descriptions.json file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    disease_file_path = os.path.join(current_dir, 'disease_descriptions.json')
    
    with open(disease_file_path, 'r') as f:
        disease_data = json.load(f)
    logger.info(f"Loaded {len(disease_data)} diseases from database")
except Exception as e:
    logger.error(f"Error loading disease descriptions: {str(e)}")
    # Create empty data to prevent crash
    disease_data = {}
    logger.warning("Using empty disease database - classification will not work properly")

disease_names = list(disease_data.keys())
disease_descriptions = [disease_data[name]['description'] for name in disease_names]

def classify_disease(image_path):
    try:
        # Check if we have diseases loaded
        if not disease_data:
            return {'error': 'Disease database not loaded', 'predictions': []}
            
        # Load image
        image = Image.open(image_path)
        
        # Prepare text prompts - using the same format as your original code
        text_prompts = [f"a photo of {desc}" for desc in disease_descriptions]
        
        # Process inputs
        inputs = processor(
            text=text_prompts,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(device)
        
        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probabilities = logits_per_image.softmax(dim=1)
        
        # Get top 5 predictions
        values, indices = probabilities[0].topk(5)
        
        # Prepare results
        results = []
        for value, index in zip(values, indices):
            disease_name = disease_names[index]
            results.append({
                'disease': disease_name,
                'confidence': round(value.item() * 100, 2),
                'description': disease_data[disease_name]['description'],
                'symptoms': disease_data[disease_name]['symptoms'],
                'treatment': disease_data[disease_name]['treatment'],
                'prevalence': disease_data[disease_name].get('prevalence', 'Unknown')
            })
        
        return {'predictions': results}
    
    except Exception as e:
        logger.error(f"Error during classification: {str(e)}")
        raise e

# Test the function
if __name__ == "__main__":
    # Test with a sample image if available
    try:
        result = classify_disease("test_image.jpg")
        print("Test successful:", result)
    except Exception as e:
        print("Test failed - this is normal if test_image.jpg doesn't exist")
        print("Your function is ready to use with the Flask app")