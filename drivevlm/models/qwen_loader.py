from typing import Any, Dict

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from drivevlm.config import PipelineConfig


class QwenVLModel:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        quantization_config = None
        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
        }
        if config.quantize_4bit:
            try:
                from transformers import BitsAndBytesConfig

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                load_kwargs["quantization_config"] = quantization_config
                load_kwargs["device_map"] = "auto"
            except Exception:
                pass

        self.processor = AutoProcessor.from_pretrained(config.model_id, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            config.model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            **load_kwargs,
        )

        if not config.quantize_4bit:
            device = self._resolve_device()
            self.model.to(device)

    def _resolve_device(self) -> torch.device:
        if self.config.device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if self.config.device == "cpu":
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def generate(self, image: Image.Image = None, images: list = None, prompt: str = "") -> str:
        """
        Generate text from image(s) and prompt
        
        Args:
            image: Single PIL Image (for backward compatibility)
            images: List of PIL Images (for video sequences)
            prompt: Text prompt
        """
        if images is not None:
            # Multiple images (video sequence)
            content = [{"type": "text", "text": prompt}]
            for img in images:
                content.append({"type": "image", "image": img})
            
            messages = [{"role": "user", "content": content}]
            input_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[input_text], images=images, return_tensors="pt").to(self.model.device)
            
        elif image is not None:
            # Single image (backward compatibility)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image},
                    ],
                }
            ]
            input_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[input_text], images=[image], return_tensors="pt").to(self.model.device)
        else:
            raise ValueError("Either 'image' or 'images' must be provided")

        generate_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": True,
            "temperature": 0.2,
            "top_p": 0.9,
            "eos_token_id": self.processor.tokenizer.eos_token_id,
        }

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **generate_kwargs)
        text = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return text


