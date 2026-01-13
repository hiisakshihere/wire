from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import os

# Initialize Flask
app = Flask(__name__, static_folder='static', template_folder='templates')

# Load model
MODEL_PATH = os.path.join('models', 'wirewise_model.h5')
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if file exists in the request
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Save image temporarily
        upload_folder = os.path.join('static', 'images')
        os.makedirs(upload_folder, exist_ok=True)
        file_path = os.path.join(upload_folder, file.filename)
        file.save(file_path)

        # 🧩 Load and preprocess image (auto-resize)
        img = Image.open(file_path).convert("RGB")
        img = img.resize((224, 224))  # Fixed model input size
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # 🧠 Make prediction
        prediction = model.predict(img_array)
        confidence = float(prediction[0][0])

        # Convert to readable form
        if confidence > 0.5:
            predicted_class = "⚠️ Damaged device"
            confidence_percent = round(confidence * 100, 2)
            action = "Replace or repair the wire immediately to avoid hazards."
        else:
            predicted_class = "✅ Not Damaged device"
            confidence_percent = round((1 - confidence) * 100, 2)
            action = "Wire looks fine. Continue using it but perform routine safety checks."

        # 🧾 Return JSON response
        return jsonify({
            'prediction': predicted_class,
            'confidence': f"{confidence_percent}%",
            'action': action
        })

    except Exception as e:
        print("❌ Error while predicting:", e)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)

