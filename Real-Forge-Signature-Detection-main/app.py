# ==============================================
# app.py – Signature Forgery Detection (VGG16)
# ==============================================

from __future__ import division, print_function
import os
import numpy as np
from flask import Flask, redirect, url_for, request, render_template
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from train_model_local import build_model  

# ==============================================
# ✅ Flask app setup
# ==============================================
app = Flask(__name__)

# Load the trained VGG16 transfer learning model
print("✅ Rebuilding model architecture (VGG16)...")

model = build_model()
model.load_weights("forge_real_signature_model_best.h5")  # load weights only
print("✅ Loaded weights successfully!")

# ==============================================
# ✅ Prediction Function
# ==============================================
def model_predict(img_path, model):
    print(f"\n🔹 Predicting for: {img_path}")
    
    # Resize image same as used in training (224x224)
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    # Model prediction
    preds = model.predict(x)
    print("🔹 Raw prediction output:", preds)

    # Convert to class index
    predicted_class = np.argmax(preds, axis=1)[0]
    print("🔹 Predicted class index:", predicted_class)

    # Interpret prediction
    if predicted_class == 0:
        result = "🟥 THE SIGNATURE IS FORGED"
    else:
        result = "🟩 THE SIGNATURE IS GENUINE"

    print("✅ Final Prediction:", result)
    return result

# ==============================================
# ==============================================
# ✅ Routes
# ==============================================

# 🟦 1. Intro / Home Page
@app.route('/')
def intro():
    """Intro page — shows college info & next button"""
    return render_template('intro.html')


# 🟩 2. Main Upload & Prediction Page
@app.route('/main', methods=['GET'])
def main_page():
    """Main image upload and prediction page"""
    return render_template('index.html')


# 🟨 3. Prediction Function
@app.route('/predict', methods=['GET', 'POST'])
def upload():
    """Handles image upload and prediction"""
    if request.method == 'POST':
        f = request.files['file']

        if not f:
            return "⚠️ No file uploaded!"

        basepath = os.path.dirname(__file__)
        upload_folder = os.path.join(basepath, 'uploads')
        os.makedirs(upload_folder, exist_ok=True)

        file_path = os.path.join(upload_folder, secure_filename(f.filename))
        f.save(file_path)

        result = model_predict(file_path, model)
        return result

    return "Invalid request"

# 🟪 4. Help Page (Optional)
@app.route('/help')
def help_page():
    return render_template('help.html')


# ==============================================
# ✅ Run the Flask app
# ==============================================
if __name__ == '__main__':
    app.run(port=5001, debug=True)
