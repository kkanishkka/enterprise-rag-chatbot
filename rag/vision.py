"""
Local BLIP-based vision processor for image captioning.
No Hugging Face inference endpoint needed.
Handles import errors gracefully to avoid breaking text-only queries.
"""
import base64
import io
from typing import Optional

from PIL import Image

from .config import Config
from transformers import BlipProcessor, BlipForConditionalGeneration


class VisionProcessor:
    """Local BLIP image captioning wrapper with lazy loading"""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or Config.HF_VISION_MODEL
        self.processor = None
        self.model = None
        self._initialized = False
        self._init_error = None

        # Try to initialize, but don't crash if it fails
        try:
            self._initialize()
        except Exception as e:
            self._init_error = str(e)
            print(f"[VisionProcessor] Warning: Failed to initialize vision model: {e}")
            print("[VisionProcessor] Image queries will fall back to text-only mode.")

    def _initialize(self):
        """Lazy initialization of BLIP model - called on first use"""
        if self._initialized:
            return

        try:
            
            self.processor = BlipProcessor.from_pretrained(self.model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(self.model_name)
            self._initialized = True
            print(f"[VisionProcessor] Successfully loaded model: {self.model_name}")
        except Exception as e:
            raise RuntimeError(f"Failed to load BLIP model: {e}")

    def _decode_image_base64(self, image_base64: str) -> Optional[Image.Image]:
        """
        Decode base64 image string into PIL image.
        Supports both plain base64 and data URLs.
        """
        try:
            if not image_base64:
                return None

            if "," in image_base64 and image_base64.strip().startswith("data:"):
                image_base64 = image_base64.split(",", 1)[1]

            image_bytes = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            return image
        except Exception as e:
            print(f"[Vision] Failed to decode image: {e}")
            return None

    def generate_caption(self, image_base64: str) -> str:
        """Generate caption/description for an image"""
        # Check if initialization failed
        if not self._initialized and self._init_error:
            return "Unable to generate image description - vision model not available"

        # Try to initialize if not already done
        if not self._initialized:
            try:
                self._initialize()
            except Exception as e:
                print(f"[Vision] Lazy initialization failed: {e}")
                return "Unable to generate image description"

        if not image_base64:
            return "No image provided"

        image = self._decode_image_base64(image_base64)
        if image is None:
            return "Unable to generate image description"

        try:
            import torch
            inputs = self.processor(images=image, return_tensors="pt")
            with torch.no_grad():
                output = self.model.generate(**inputs, max_new_tokens=50)

            caption = self.processor.decode(output[0], skip_special_tokens=True).strip()
            lower = caption.lower()
            if lower.startswith("a picture of "):
                caption = caption[13:]
            elif lower.startswith("an image of "):
                caption = caption[12:]
            elif lower.startswith("the image shows "):
                caption = caption[16:]
            elif lower.startswith("this image shows "):
                caption = caption[17:]

            return caption.strip() if caption else "Unable to generate image description"

        except Exception as e:
            print(f"[Vision] Caption generation failed: {e}")
            return "Unable to generate image description"

    def analyze_image(self, image_base64: str, question: str = "") -> str:
        """Analyze an image with optional question"""
        if not image_base64:
            return "No image provided"

        caption = self.generate_caption(image_base64)

        if question:
            return f"Image description: {caption}\nUser question: {question}"
        return caption

    def test_connection(self) -> bool:
        """Basic health check"""
        if not self._initialized and self._init_error is None:
            try:
                self._initialize()
            except:
                pass
        return self._initialized and self.processor is not None and self.model is not None
