# src/utils.py
import os
from PIL import Image
import numpy as np

def preprocess_image(path, target_size=(224,224)):
    img = Image.open(path).convert("RGB").resize(target_size)
    arr = np.array(img)/255.0
    return np.expand_dims(arr, axis=0)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
