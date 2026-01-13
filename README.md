# WireWise: Wire Damage Detection Web App

WireWise is a web application that uses machine learning to classify wire images as damaged or not, providing confidence scores and recommended actions.

## Features
- Binary classification: 'damaged' or 'not_damaged'.
- Saliency map for explanations.
- Responsive frontend with drag-and-drop upload.

## Setup and Run

### 1. Prepare Dataset
- Place images in `data/train/damaged/`, `data/train/not_damaged/`, `data/val/damaged/`, `data/val/not_damaged/`.
- **Data Labeling Guidance**: Use tools like LabelImg for bounding boxes if extending to detection. For binary, ensure images are clear wire photos. Label 'damaged' for cuts, burns, etc.; 'not_damaged' for intact wires. Aim for balanced classes (e.g., 1000 images each).

### 2. Train the Model
```bash
python training.py