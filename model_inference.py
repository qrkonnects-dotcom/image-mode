# model_inference.py
import os
import cv2
import base64
import numpy as np
from io import BytesIO
from PIL import Image
from flask import Flask, request, jsonify
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import torch

app = Flask(__name__)

# Load ControlNet + Stable Diffusion
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-seg", torch_dtype=torch.float16
)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", controlnet=controlnet, torch_dtype=torch.float16
)
pipe.to("cuda" if torch.cuda.is_available() else "cpu")

@app.route("/generate", methods=["POST"])
def generate():
    try:
        data = request.json
        abaya_b64 = data.get("abaya_image")
        background_prompt = data.get("background", "studio photoshoot with soft lights")

        # Decode input image
        abaya_bytes = base64.b64decode(abaya_b64)
        abaya_img = Image.open(BytesIO(abaya_bytes)).convert("RGB")

        # Prompt to generate hijab model wearing same abaya
        prompt = f"Beautiful Muslim woman wearing hijab, full-body, wearing this abaya, ecommerce product photo, {background_prompt}, professional photography"

        result = pipe(prompt, image=abaya_img, num_inference_steps=30).images[0]

        # Convert result to base64
        buffered = BytesIO()
        result.save(buffered, format="JPEG")
        final_img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        return jsonify({"status": "success", "image": final_img_b64})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
