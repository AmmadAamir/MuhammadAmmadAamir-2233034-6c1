from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import os
import io
import base64
from agentic_ai import get_flower_details, get_ai_response
from ml_training import predict_sentiment
import pickle
try:
    import h5py
    H5PY_AVAILABLE = True
except ImportError:
    H5PY_AVAILABLE = False
    print("⚠️ h5py not installed — .h5 model export will be skipped")

app = Flask(__name__)

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
CLASS_NAMES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']
# GROQ logic moved to agentic_ai.py
MODEL_PATH = "flower_model_resnet18.pth"

FLOWER_EMOJIS = {
    'daisy': '🌼',
    'dandelion': '🌻',
    'rose': '🌹',
    'sunflower': '🌻',
    'tulip': '🌷'
}

# ─────────────────────────────────────────
# DEEP LEARNING MODEL LOAD
# ─────────────────────────────────────────
device = torch.device('cpu')

dl_model = models.resnet18(weights=None)
dl_model.fc = nn.Linear(dl_model.fc.in_features, 5)

H5_PATH = "flower_model_resnet18.h5"

if os.path.exists(MODEL_PATH):
    dl_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    dl_model.eval()
    print("✅ DL Model loaded from .pth!")

    # ── Save / Verify .h5 file ──
    if H5PY_AVAILABLE:
        if not os.path.exists(H5_PATH):
            with h5py.File(H5_PATH, 'w') as hf:
                for name, param in dl_model.state_dict().items():
                    hf.create_dataset(name, data=param.numpy())
            print(f"💾 DL Model weights also saved to {H5_PATH}")
        else:
            print(f"⚡ .h5 file already exists: {H5_PATH}")
else:
    print(f"❌ Model file not found: {MODEL_PATH}")

infer_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ─────────────────────────────────────────
# ML MODELS — train on startup with dummy or skip
# We use a simple in-memory approach
# ─────────────────────────────────────────
rf_model = None
knn_model = None

def extract_features_from_image(img_cv):
    img_resized = cv2.resize(img_cv, (128, 128))
    avg_color = np.average(np.average(img_resized, axis=0), axis=0)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges) / (128 * 128)
    contrast = gray.std()
    return np.array([avg_color[0], avg_color[1], avg_color[2], edge_density, contrast]).reshape(1, -1)

def load_ml_models():
    global rf_model, knn_model
    combined_path = "ml_models.pkl"   # Single combined .pkl file
    csv_path = "flower_ml_features.csv"

    # Try loading from combined ml_models.pkl
    if os.path.exists(combined_path):
        with open(combined_path, 'rb') as f:
            models_dict = pickle.load(f)
        rf_model = models_dict['random_forest']
        knn_model = models_dict['knn']
        print("✅ ML Models loaded from ml_models.pkl!")
        return

    # Fallback: train from CSV and save to ml_models.pkl
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        X = df[['Blue', 'Green', 'Red', 'Edge_Density', 'Contrast']].values
        y = df['Label'].values

        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X, y)

        knn_model = KNeighborsClassifier(n_neighbors=3)
        knn_model.fit(X, y)

        with open(combined_path, 'wb') as f:
            pickle.dump({'random_forest': rf_model, 'knn': knn_model}, f)

        print("✅ ML Models trained and saved to ml_models.pkl!")
    else:
        print("⚠️ ml_models.pkl and CSV not found — ML predictions will be skipped")

load_ml_models()


# get_flower_details is now imported from agentic_ai.py

# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    img_bytes = file.read()

    # PIL image for DL
    pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

    # OpenCV image for ML
    np_arr = np.frombuffer(img_bytes, np.uint8)
    cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = {}

    # ── 1. Deep Learning ──
    try:
        img_t = infer_transform(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = dl_model(img_t)
            prob = F.softmax(out, dim=1)
            conf, pred = torch.max(prob, 1)
        dl_flower = CLASS_NAMES[pred[0]]
        dl_conf = conf[0].item() * 100
        all_probs = {CLASS_NAMES[i]: round(prob[0][i].item() * 100, 1) for i in range(5)}
        results['deep_learning'] = {
            'flower': dl_flower,
            'emoji': FLOWER_EMOJIS[dl_flower],
            'confidence': round(dl_conf, 2),
            'all_probs': all_probs
        }
    except Exception as e:
        results['deep_learning'] = {'error': str(e)}

    # ── 2. Machine Learning ──
    try:
        if rf_model and knn_model and cv_img is not None:
            feat = extract_features_from_image(cv_img)
            rf_result = rf_model.predict(feat)[0]
            knn_result = knn_model.predict(feat)[0]
            results['machine_learning'] = {
                'random_forest': rf_result,
                'rf_emoji': FLOWER_EMOJIS[rf_result],
                'knn': knn_result,
                'knn_emoji': FLOWER_EMOJIS[knn_result]
            }
        else:
            results['machine_learning'] = {'error': 'ML models not loaded'}
    except Exception as e:
        results['machine_learning'] = {'error': str(e)}

    # ── 3. Agentic AI ──
    try:
        flower_for_ai = results.get('deep_learning', {}).get('flower', 'rose')
        ai_details = get_flower_details(flower_for_ai)
        results['agentic_ai'] = {
            'flower': flower_for_ai,
            'details': ai_details
        }
    except Exception as e:
        results['agentic_ai'] = {'error': str(e)}

    return jsonify(results)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    message = data.get('message', '')
    model = data.get('model', 'openrouter')
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    response = get_ai_response(message, model_type=model)
    return jsonify({'response': response})



@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    prediction = predict_sentiment(text)
    return jsonify({'prediction': prediction})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
