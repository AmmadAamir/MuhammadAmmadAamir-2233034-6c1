import sys
import subprocess
import os

# --- SELF-INSTALLER FALLBACK ---
# This ensures that even if the user runs this outside the venv, 
# it will try to install missing libraries.
def install_and_import(package):
    try:
        __import__(package)
    except ImportError:
        print(f"📦 Installing missing library: {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Ensure required libraries are present
install_and_import("requests")
install_and_import("groq")

# Now import them
import requests
from groq import Groq

# --- API KEYS ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# --- CLIENTS ---
try:
    groq_client = Groq(api_key=GROQ_API_KEY)
except Exception:
    groq_client = None

def get_ai_response(prompt, model_type="openrouter"):
    """
    General function to get AI response from OpenRouter or Groq.
    """
    if model_type == "openrouter":
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                },
                json={
                    "model": "google/gemini-2.0-flash-001",
                    "messages": [{"role": "user", "content": prompt}]
                }
            )
            data = response.json()
            if 'choices' in data:
                return data['choices'][0]['message']['content']
            else:
                return f"OpenRouter API Error: {data}"
        except Exception as e:
            return f"OpenRouter Connection Error: {str(e)}"
            
    elif model_type == "groq" and groq_client:
        try:
            completion = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
            return completion.choices[0].message.content
        except Exception as e:
            return f"Groq Error: {str(e)}"
    else:
        return "AI Client not initialized or model type unknown."

def get_flower_details(flower_name):
    """
    Specialized function for flower details.
    """
    prompt = f"Act as a botanical expert. Provide short details (Region, Features, Health Tip) for the flower: {flower_name}"
    return get_ai_response(prompt, model_type="openrouter")

# --- COMPLETE CHATBOT (CLI) ---
def start_chatbot():
    print("\n" + "="*50)
    print("🌸 FLOWERMIND AI CHATBOT (CLI MODE) 🌸")
    print("Type 'exit' or 'quit' to stop.")
    print("="*50 + "\n")
    
    # Ensure terminal can handle UTF-8 if possible (for Urdu support)
    if sys.stdout.encoding != 'utf-8':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye! 🌸")
            break
            
        print("\nThinking...")
        response = get_ai_response(user_input, model_type="openrouter")
        print(f"\nAI: {response}\n" + "-"*30 + "\n")

if __name__ == "__main__":
    start_chatbot()
