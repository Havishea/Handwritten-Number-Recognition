# Handwritten Number Recognition

A simple CNN (built with TensorFlow/Keras) that trains on the MNIST dataset and predicts handwritten digits from images in the `digits/` folder.

## Setup

```bash
git clone <your-repo-url>
cd "Handwritten Number Recognition"
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

The MNIST dataset downloads automatically on first run. A pretrained model (`handwritten.keras`) is included, so the script loads it and evaluates test accuracy immediately. To retrain from scratch, uncomment the training block in `main.py`.

The script then runs inference on each image in `digits/`, printing the predicted digit and confidence, and displaying the preprocessed image.

## Project structure

- `main.py` — training (optional) and inference script
- `handwritten.keras` — pretrained model weights
- `digits/` — sample handwritten digit images for testing
- `requirements.txt` — Python dependencies
