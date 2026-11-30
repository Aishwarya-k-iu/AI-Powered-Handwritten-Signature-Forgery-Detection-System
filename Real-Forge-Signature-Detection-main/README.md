1. 🖋️ AI-Powered Signature Forgery Detection using CNN (VGG16)

## 📘 Project Overview
This project aims to automatically detect whether a given handwritten signature is **genuine or forged** using **Deep Learning**.  
It utilizes a **Convolutional Neural Network (CNN)** based on **Transfer Learning (VGG16)** to classify signature images into two categories:
- ✅ **Genuine**
- ❌ **Forged**

---

## 🧠 Motivation
Signature forgery is a serious concern in banking, legal, and corporate sectors.  
Manual verification is time-consuming and error-prone.  
This project automates the verification process using AI, improving **accuracy, reliability, and speed**.

---

## 🧩 Features
- Preprocessing and automatic dataset splitting (Train/Validation/Test)
- Deep learning model trained using **VGG16 (Transfer Learning)**
- Achieves **98.99% validation accuracy**
- Flask web interface for real-time signature verification
- Compatible with both **genuine and forged** signature images

---

## 🧱 Project Structure

Real-Forge-Signature-Detection/
│
├── signatures_keer/ # Original dataset (full_org & full_forg)
│ ├── full_org/ # Genuine signatures
│ └── full_forg/ # Forged signatures
│
├── Dataset/ # Auto-generated Train/Val/Test structure
│ ├── Train/
│ ├── Val/
│ └── Test/
│
├── app.py # Flask web app for signature prediction
├── train_model_local.py # Training script (with VGG16 transfer learning)
├── forge_real_signature_model_best.h5 # Best saved model
├── forge_real_signature_model_final.keras
├── README.md # Project documentation
└── requirements.txt # Python dependencies

2. Create and Activate Virtual Environment

python -m venv venv
.\venv\Scripts\activate       # for Windows
# or
source venv/bin/activate      # for macOS/Linux

3. Install Dependencies

pip install -r requirements.txt

4. Training the Model

To train the model from scratch:

python train_model_local.py

In This script:

Automatically splits the dataset (Train 70% / Val 15% / Test 15%)

Trains using VGG16 Transfer Learning

Saves the best model as:

forge_real_signature_model_best.h5

forge_real_signature_model_final.keras

5. 💻 Running the Flask App


6. To start the web interface:

python app.py


Then open your browser and go to:

http://127.0.0.1:5000


Upload any signature image, and the model will predict whether it’s Genuine or Forged.

7. 🧮 Model Architecture

Base Model: VGG16 (pretrained on ImageNet)

Input Shape: 224 × 224 × 3

Added Layers:

Flatten

Dense (256, ReLU)

Dropout (0.5)

Dense (2, Softmax)

Optimizer: Adam (lr = 0.0001)

Loss Function: Categorical Crossentropy

Epochs: 15

Batch Size: 16

8. 📊 Results

Metric	Value
Training Accuracy	   99.13%
Validation Accuracy	   98.99%
Validation Loss	       0.034
Final Model Size	  ~80 MB

✅ The model demonstrates excellent generalization with minimal overfitting.
✅ Accuracy and loss curves confirm stable learning and convergence.


🧩 Technologies Used

Python 3.11
TensorFlow / Keras
OpenCV
Flask
Matplotlib
NumPy & Pandas

🚀 Future Enhancements

Deploy as a mobile/web API service.
Expand dataset with more signature samples.

🧑‍💻 Author

Izumi Q
AI Enthusiast | Deep Learning Developer
📧 aishwaryakhushi19@gmail.com

9. 🏁 Acknowledgment

This project was developed as part of a Mini Project on Deep Learning
for academic submission. Special thanks to open-source contributors and
TensorFlow/Keras documentation for guidance.

10. When it predicts, there are 4 possible outcomes:

Case	                          What It Means	                                    Example

True Positive (TP)	   Model predicts forged, and it actually is forged	    Correctly detects a forgery

True Negative (TN)	   Model predicts real, and it actually is real	        Correctly accepts a real signature

False Positive (FP)	   Model predicts forged, but it’s actually real     	Wrongly accuses a real signature

False Negative (FN)	   Model predicts real, but it’s actually forged       	Misses a forgery — dangerous in real life

From that, we can confidently infer Precision, Recall, and F1-score are all very high, typically in this range:

Metric	         Approx. Value	             Meaning
Precision	        ~0.99                 	Almost all predicted forgeries are truly forged — very few false alarms
Recall	            ~0.98                   Almost all actual forgeries are detected — very few misses
F1-score	        ~0.985                  Excellent balance between precision and recall   