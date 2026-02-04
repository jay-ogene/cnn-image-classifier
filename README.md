# CNN Image Classifier

Production-ready image classification using modern CNN architectures (ResNet, MobileNet, EfficientNet) with transfer learning.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- 🏗️ Multiple architecture support (ResNet, MobileNet, EfficientNet, VGG)
- 🔄 Transfer learning from ImageNet pretrained weights
- 📊 Training visualization and metrics tracking
- 🚀 Easy deployment with ONNX export
- 📱 Mobile-optimized models available
- 🎛️ Hyperparameter tuning utilities

## Installation

```bash
git clone https://github.com/jay-ogene/cnn-image-classifier.git
cd cnn-image-classifier
pip install -r requirements.txt
```

## Quick Start

### Training a Classifier

```python
from src.classifier import ImageClassifier
from src.trainer import ClassifierTrainer

# Initialize model
classifier = ImageClassifier(
    architecture='resnet50',
    num_classes=10,
    pretrained=True
)

# Train
trainer = ClassifierTrainer(
    model=classifier,
    train_dir='data/train',
    val_dir='data/val',
    epochs=50,
    batch_size=32
)
trainer.train()
```

### Inference

```python
classifier = ImageClassifier.load('models/best_model.pth')

# Single image
result = classifier.predict('image.jpg')
print(f"Class: {result['class']}, Confidence: {result['confidence']:.2f}")

# Batch inference
results = classifier.predict_batch(['img1.jpg', 'img2.jpg', 'img3.jpg'])
```

## Project Structure

```
cnn-image-classifier/
├── src/
│   ├── classifier.py     # Main classifier class
│   ├── trainer.py        # Training pipeline
│   ├── models.py         # Architecture definitions
│   ├── dataset.py        # Data loading utilities
│   └── utils.py          # Helper functions
├── models/               # Saved models
├── data/                 # Dataset directory
├── notebooks/            # Jupyter notebooks
└── requirements.txt
```

## Supported Architectures

| Architecture | Params | Top-1 Acc | Speed | Use Case |
|-------------|--------|-----------|-------|----------|
| ResNet-18 | 11.7M | 69.8% | Fast | Baseline |
| ResNet-50 | 25.6M | 76.1% | Medium | Balanced |
| MobileNetV3 | 5.4M | 74.0% | Very Fast | Mobile |
| EfficientNet-B0 | 5.3M | 77.1% | Fast | Efficient |
| EfficientNet-B4 | 19.3M | 82.9% | Slow | High Accuracy |

## Data Organization

```
data/
├── train/
│   ├── class_1/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── class_2/
└── val/
    ├── class_1/
    └── class_2/
```

## Training Features

- **Data Augmentation:** Random crops, flips, color jitter
- **Learning Rate Scheduling:** Cosine annealing, step decay
- **Early Stopping:** Prevent overfitting
- **Mixed Precision:** Faster training with FP16
- **Gradient Clipping:** Stable training
- **TensorBoard Logging:** Real-time metrics

## Technologies

- **Framework:** PyTorch, torchvision
- **Models:** timm (PyTorch Image Models)
- **Visualization:** Matplotlib, TensorBoard
- **Deployment:** ONNX, TorchScript

## Author

**Jude Ogene** - Computer Vision & Deep Learning Engineer

- LinkedIn: [ogene-jude-ng](https://www.linkedin.com/in/ogene-jude-ng/)
- GitHub: [jay-ogene](https://github.com/jay-ogene)

## License

MIT License - see [LICENSE](LICENSE) for details.
