"""
HuggingFace vision model wrapper for image understanding
"""
import requests
import json
import base64
from typing import Optional
import time

from .config import Config


class VisionProcessor:
    """HuggingFace Inference API vision model wrapper"""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or Config.HF_VISION_MODEL
        self.api_url = f"https://api-inference.huggingface.co/models/{self.model_name}"
        self.headers = Config.get_hf_headers()
        self.max_retries = 3
        self.retry_delay = 2
    
    def _make_request(self, image_base64: str) -> Optional[str]:
        """Make API request with retry logic"""
        payload = {"inputs": image_base64}
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Handle different response formats
                    if isinstance(result, list) and len(result) > 0:
                        if isinstance(result[0], dict):
                            if 'generated_text' in result[0]:
                                return result[0]['generated_text']
                            elif 'caption' in result[0]:
                                return result[0]['caption']
                        elif isinstance(result[0], str):
                            return result[0]
                    
                    # Fallback: try to extract string from result
                    if isinstance(result, str):
                        return result
                    
                    print(f"Unexpected vision API response format: {result}")
                    return None
                
                elif response.status_code == 429:
                    print(f"Rate limited, retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                    continue
                
                elif response.status_code == 503:
                    print(f"Model loading, retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                    continue
                
                else:
                    print(f"Vision API request failed with status {response.status_code}: {response.text}")
                    return None
                    
            except requests.exceptions.RequestException as e:
                print(f"Vision API request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None
        
        return None
    
    def generate_caption(self, image_base64: str) -> str:
        """Generate caption/description for an image"""
        if not image_base64:
            return "No image provided"
        
        caption = self._make_request(image_base64)
        
        if caption:
            # Clean up the caption
            caption = caption.strip()
            # Remove common prefixes
            if caption.lower().startswith('a picture of '):
                caption = caption[12:]
            elif caption.lower().startswith('an image of '):
                caption = caption[12:]
            elif caption.lower().startswith('the image shows '):
                caption = caption[15:]
            
            return caption
        else:
            return "Unable to generate image description"
    
    def analyze_image(self, image_base64: str, question: str = "") -> str:
        """Analyze an image with optional question"""
        if not image_base64:
            return "No image provided"
        
        # For now, we'll use the caption generation
        # In a more advanced implementation, you could use VQA models
        caption = self.generate_caption(image_base64)
        
        if question:
            return f"Image description: {caption}\nRegarding your question: {question}"
        else:
            return caption
    
    def test_connection(self) -> bool:
        """Test if the vision API is working with a simple test image"""
        # Create a simple 1x1 pixel PNG image for testing
        test_image_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
        
        caption = self.generate_caption(test_image_base64)
        return caption is not None and len(caption) > 0
