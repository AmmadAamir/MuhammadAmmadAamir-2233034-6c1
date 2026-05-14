import sys
import subprocess
import os

# --- SELF-INSTALLER FALLBACK ---
def install_and_import(package, import_name=None):
    if import_name is None:
        import_name = package
    try:
        __import__(import_name)
    except ImportError:
        print(f"📦 Installing missing library: {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Ensure required libraries are present
install_and_import("transformers")
install_and_import("pandas")
install_and_import("torch")
install_and_import("matplotlib")
install_and_import("seaborn")
install_and_import("scikit-learn", "sklearn")
install_and_import("imbalanced-learn", "imblearn")

import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_cosine_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from collections import Counter

# Global variables for inference
inference_model = None
inference_tokenizer = None
MODEL_SAVE_PATH = "results/bart_song_lyrics_model_99.pt"
MODEL_PKL_PATH = "bart_model.pkl"   # Fast-load pickle cache
MODEL_NAME = "facebook/bart-base"

# Handle visualization import gracefully
try:
    from torchviz import make_dot
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False
    print("⚠️ torchviz not installed or graphviz not found. Architecture plotting will be skipped.")

# =========================================
# 1. DATA PROCESSING HELPERS
# =========================================

def load_data_from_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows from CSV.")
    
    # Map labels to recommended/not recommended/neutral
    # Positive -> recommended, Negative -> not recommended, Neutral -> neutral
    df = df[df['Label'].isin(['Positive', 'Negative', 'Neutral'])].copy()
    df['Label'] = df['Label'].map({
        'Positive': 'recommended', 
        'Negative': 'not recommended',
        'Neutral': 'neutral'
    })
    
    texts = df['Text'].astype(str).tolist()
    labels = df['Label'].tolist()
    
    return texts, labels

def normalize_prediction(text):
    text = text.strip().lower()
    if "not" in text:
        return "not recommended"
    elif "neutral" in text:
        return "neutral"
    else:
        return "recommended"

class SongLyricsDataset(Dataset):
    def __init__(self, encodings, targets):
        self.encodings = encodings
        self.targets = targets
    def __len__(self):
        return self.targets['input_ids'].shape[0]
    def __getitem__(self, idx):
        item = {key: self.encodings[key][idx] for key in self.encodings.keys()}
        item['labels'] = self.targets['input_ids'][idx]
        return item

# =========================================
# 2. INFERENCE FUNCTION
# =========================================

def predict_sentiment(text):
    global inference_model, inference_tokenizer
    try:
        if inference_model is None:
            # ── Fast path: load from .pkl cache ──
            if os.path.exists(MODEL_PKL_PATH):
                print("⚡ Loading BART model from .pkl cache...")
                import pickle
                with open(MODEL_PKL_PATH, 'rb') as f:
                    cache = pickle.load(f)
                inference_tokenizer = cache['tokenizer']
                inference_model = cache['model']
                print("✅ BART model loaded from .pkl!")
            else:
                # ── Slow path: download from HuggingFace ──
                print("🔄 Loading BART model from HuggingFace...")
                inference_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                inference_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
                if os.path.exists(MODEL_SAVE_PATH):
                    inference_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=torch.device('cpu')))
                    print("✅ Trained weights loaded.")
                else:
                    print("⚠️ Using base model (not yet trained).")
                # Save to .pkl for fast future loads
                import pickle
                os.makedirs("results", exist_ok=True)
                with open(MODEL_PKL_PATH, 'wb') as f:
                    pickle.dump({'model': inference_model, 'tokenizer': inference_tokenizer}, f)
                print(f"💾 BART model cached to {MODEL_PKL_PATH}")
            inference_model.eval()

        inputs = inference_tokenizer([f"classify: {text}"], truncation=True, padding=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            outputs = inference_model.generate(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], max_length=10)
        raw_pred = inference_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return normalize_prediction(raw_pred)
    except Exception as e:
        return f"Error: {str(e)}"

# =========================================
# 3. TRAINING PIPELINE
# =========================================

def train_model(csv_path='ml_dataset/product_reviews.csv', num_epochs=5):
    texts, labels = load_data_from_csv(csv_path)
    train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
    
    oversampler = RandomOverSampler(random_state=42)
    train_texts_resampled, train_labels_resampled = oversampler.fit_resample(np.array(train_texts).reshape(-1, 1), train_labels)
    train_texts_resampled = train_texts_resampled.flatten()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    def preprocess(t, l):
        inputs = tokenizer([f"classify: {x}" for x in t], truncation=True, padding=True, max_length=512, return_tensors="pt")
        targets = tokenizer(l, truncation=True, padding=True, max_length=10, return_tensors="pt")
        return inputs, targets

    train_enc, train_tar = preprocess(train_texts_resampled, train_labels_resampled)
    test_enc, test_tar = preprocess(test_texts, test_labels)
    
    train_dataset = SongLyricsDataset(train_enc, train_tar)
    test_dataset = SongLyricsDataset(test_enc, test_tar)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * num_epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    os.makedirs("results", exist_ok=True)
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=batch['labels'].to(device))
            outputs.loss.backward()
            optimizer.step()
            scheduler.step()
        
        print(f"Epoch {epoch+1} complete.")
        if epoch == num_epochs - 1:
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✅ Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model(num_epochs=5)
