import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from flask import Flask, request, jsonify, render_template
from PIL import Image
import numpy as np
import joblib
import io
import base64

app = Flask(__name__)

IMG_SIZE     = (64, 64)
MODEL_PATH   = 'model/logistic_model.pkl'
SCALER_PATH  = 'model/scaler.pkl'
COLS_PATH    = 'model/csv_feature_cols.pkl'

model        = None
scaler       = None
csv_feat_cols = None   # number of CSV features expected (filled with zeros at inference)

def load_model():
    global model, scaler, csv_feat_cols
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model         = joblib.load(MODEL_PATH)
        scaler        = joblib.load(SCALER_PATH)
        csv_feat_cols = joblib.load(COLS_PATH) if os.path.exists(COLS_PATH) else []
        return True
    return False

def is_valid_mri(img_bytes):
    """
    Basic sanity checks to reject non-MRI images.
    Brain MRI scans are typically:
      - Mostly dark (low mean pixel value)
      - Grayscale-dominant (R≈G≈B channels)
      - High contrast between background and tissue
    Returns (is_valid: bool, reason: str)
    """
    img_rgb  = Image.open(io.BytesIO(img_bytes)).convert('RGB').resize((128, 128))
    arr      = np.array(img_rgb, dtype=np.float32)

    r, g, b  = arr[:,:,0], arr[:,:,1], arr[:,:,2]

    # Check 1: must be grayscale-like (R≈G≈B)
    rg_diff  = np.mean(np.abs(r - g))
    rb_diff  = np.mean(np.abs(r - b))
    gb_diff  = np.mean(np.abs(g - b))
    color_diff = (rg_diff + rb_diff + gb_diff) / 3.0
    if color_diff > 20:
        return False, "Image appears to be a color photo, not a grayscale MRI scan."

    # Check 2: MRI scans have mostly dark background (mean < 100)
    gray = np.mean(arr)
    if gray > 160:
        return False, "Image is too bright to be a brain MRI scan."

    # Check 3: must have some variance (not blank)
    if np.std(arr) < 5:
        return False, "Image has no meaningful content."

    return True, "ok"

def preprocess_image(img_bytes):
    """Return combined feature vector: image pixels + zero-padded CSV features."""
    img    = Image.open(io.BytesIO(img_bytes)).convert('L').resize(IMG_SIZE)
    pixels = np.array(img).flatten() / 255.0

    # CSV features unknown at inference → fill with zeros (same length as training)
    n_csv     = len(csv_feat_cols) if csv_feat_cols else 0
    csv_zeros = np.zeros(n_csv)

    combined = np.hstack([pixels, csv_zeros]).reshape(1, -1)
    return combined

@app.route('/')
def index():
    model_ready = os.path.exists(MODEL_PATH)
    return render_template('index.html', model_ready=model_ready)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        if not load_model():
            return jsonify({'error': 'Model not trained yet. Please run train.py first.'}), 400

    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    try:
        img_bytes = file.read()

        # Validate image before running model
        valid, reason = is_valid_mri(img_bytes)
        if not valid:
            return jsonify({
                'error': None,
                'invalid': True,
                'message': reason,
                'image_preview': 'data:image/jpeg;base64,' + base64.b64encode(img_bytes).decode('utf-8'),
            })

        features        = preprocess_image(img_bytes)
        features_scaled = scaler.transform(features)

        prediction  = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        confidence  = float(max(probability)) * 100

        # Low confidence → don't trust the result
        if confidence < 60:
            return jsonify({
                'error': None,
                'invalid': True,
                'message': f'Image does not resemble a brain MRI scan (confidence too low: {confidence:.1f}%).',
                'image_preview': 'data:image/jpeg;base64,' + base64.b64encode(img_bytes).decode('utf-8'),
            })

        result = {
            'prediction':           int(prediction),
            'label':                'Tumor Detected' if prediction == 1 else 'No Tumor Detected',
            'confidence':           confidence,
            'tumor_probability':    float(probability[1]) * 100,
            'no_tumor_probability': float(probability[0]) * 100,
            'invalid':              False,
            'image_preview':        'data:image/jpeg;base64,' + base64.b64encode(img_bytes).decode('utf-8'),
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
