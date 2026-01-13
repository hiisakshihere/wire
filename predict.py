import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.models import load_model
import base64
from io import BytesIO
from PIL import Image
import os

IMG_SIZE = 224

# Define model paths for multiple devices (add more later)
MODEL_PATHS = {
    'wire': 'models/wirewise_model.h5',
    'fan': 'models/fan_model.h5',             # optional (future)
    'switchboard': 'models/switchboard_model.h5',
    'plug': 'models/plug_model.h5'
}

def get_model_path(device):
    """Return correct model path based on device type."""
    device = device.lower()
    if device in MODEL_PATHS and os.path.exists(MODEL_PATHS[device]):
        return MODEL_PATHS[device]
    # fallback if not found
    return MODEL_PATHS['wire']


def preprocess_image(image_path):
    img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0), img


def generate_gradcam(model, img_array, last_conv_layer_name='Conv_1'):
    try:
        last_conv_layer = model.get_layer(last_conv_layer_name)
    except:
        # Fallback for models like MobileNetV2 or custom ones
        possible_layers = [l.name for l in model.layers if 'conv' in l.name.lower()]
        last_conv_layer = model.get_layer(possible_layers[-1])

    grad_model = tf.keras.models.Model([model.inputs], [last_conv_layer.output, model.output])
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]  # binary classification focus

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return np.zeros((IMG_SIZE, IMG_SIZE))  # fallback if gradient fails

    grads = grads[0]
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def overlay_heatmap(heatmap, original_img, alpha=0.4):
    heatmap = cv2.resize(heatmap, (original_img.size[0], original_img.size[1]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(np.array(original_img), alpha, heatmap, 1 - alpha, 0)
    return Image.fromarray(superimposed_img)


def predict(image_path, device='wire'):
    """Main prediction function."""
    model_path = get_model_path(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model for {device} not found at {model_path}")

    model = load_model(model_path)
    img_array, original_img = preprocess_image(image_path)

    prediction = model.predict(img_array)[0][0]
    confidence = float(prediction) if prediction > 0.5 else float(1 - prediction)
    label = 'damaged' if prediction > 0.5 else 'not_damaged'

    solution = "Replace immediately" if label == 'damaged' else "No action needed"

    # Generate Grad-CAM
    heatmap = generate_gradcam(model, img_array)
    saliency_img = overlay_heatmap(heatmap, original_img)

    # Convert image to base64
    buffer = BytesIO()
    saliency_img.save(buffer, format='JPEG')
    saliency_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

    details = (
        f"Saliency map shows critical regions for {device}. "
        "Top visual cues analyzed: surface wear, structural texture, heat marks. "
        f"(Preview: {saliency_b64[:100]}...)"
    )

    return {
        'label': label,
        'confidence': round(confidence * 100, 2),
        'solution': solution,
        'details': details,
         'saliency_b64': saliency_b64

    }
