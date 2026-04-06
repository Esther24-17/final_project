from flask import Flask, render_template, request, jsonify
import torch
from google import genai
from google.genai import types

# Initialize Gemini Client with the explicitly provided API key
try:
    gemini_client = genai.Client(api_key="AIzaSyBrMwxyKeM71bnu86vTf2VZhROY23LQEEg")
except Exception as e:
    gemini_client = None
    print(f"Warning: Gemini client initialization failed. Error: {e}")
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import base64
from io import BytesIO

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = 'static/upload'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# -----------------------------
# MODEL SETUP
# -----------------------------
num_classes = 6  # CHANGE THIS if needed
class_names = ['adult_female', 'adult_male', 'alpha_male', 'fawn', 'sub_adult_female', 'sub_adult_male']   # CHANGE THIS

# Load ResNet18 model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Load trained weights
model.load_state_dict(torch.load("deer_group_age_model.pth", map_location=torch.device('cpu')))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Prediction function
def predict_age(img_path):
    img = Image.open(img_path).convert('RGB')
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        predicted_idx = torch.argmax(probabilities).item()
        confidence = round(probabilities[predicted_idx].item() * 100, 2)

    return class_names[predicted_idx], confidence

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    img_path = None

    if request.method == 'POST':

        # Option 1: Upload file
        file = request.files.get('file')
        if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(img_path)
            prediction, confidence = predict_age(img_path)

        # Option 2: Camera captured image
        camera_data = request.form.get('camera_image')
        if camera_data:
            header, encoded = camera_data.split(",", 1)
            img_data = base64.b64decode(encoded)
            img = Image.open(BytesIO(img_data)).convert("RGB")
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], "captured_image.png")
            img.save(img_path)
            prediction, confidence = predict_age(img_path)

    return render_template('index.html', prediction=prediction, confidence=confidence, img_path=img_path)

@app.route('/chat', methods=['POST'])
def chat():
    if not gemini_client:
        return jsonify({"error": "Gemini API key not configured on server."}), 500
        
    data = request.get_json()
    message = data.get('message', '')
    prediction = data.get('prediction', 'unknown')
    
    if not message:
        return jsonify({"error": "No message provided."}), 400
        
    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=message,
            config=types.GenerateContentConfig(
                system_instruction=f"You are an expert wildlife assistant. The user is asking about a deer that was predicted to be in the '{prediction}' age group. Keep your answer concise, friendly, and informative."
            ),
        )
        return jsonify({"reply": response.text})
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)