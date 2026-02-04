"""
CNN Image Classifier
Author: Jude Ogene
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Union, List, Dict, Optional, Tuple
import json


class ImageClassifier:
    """Image classification using CNN architectures."""
    
    ARCHITECTURES = {
        'resnet18': models.resnet18,
        'resnet34': models.resnet34,
        'resnet50': models.resnet50,
        'resnet101': models.resnet101,
        'mobilenet_v2': models.mobilenet_v2,
        'mobilenet_v3_small': models.mobilenet_v3_small,
        'mobilenet_v3_large': models.mobilenet_v3_large,
        'efficientnet_b0': models.efficientnet_b0,
        'efficientnet_b1': models.efficientnet_b1,
        'efficientnet_b4': models.efficientnet_b4,
        'vgg16': models.vgg16,
        'densenet121': models.densenet121,
    }
    
    def __init__(
        self,
        architecture: str = 'resnet50',
        num_classes: int = 1000,
        pretrained: bool = True,
        device: str = 'auto',
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize the classifier.
        
        Args:
            architecture: CNN architecture name
            num_classes: Number of output classes
            pretrained: Use ImageNet pretrained weights
            device: Compute device
            class_names: List of class names
        """
        self.architecture = architecture
        self.num_classes = num_classes
        self.device = self._get_device(device)
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        
        # Build model
        self.model = self._build_model(architecture, num_classes, pretrained)
        self.model.to(self.device)
        self.model.eval()
        
        # Default transforms
        self.transform = self._get_default_transforms()
    
    def _get_device(self, device: str) -> str:
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device
    
    def _build_model(
        self,
        architecture: str,
        num_classes: int,
        pretrained: bool
    ) -> nn.Module:
        """Build the CNN model."""
        if architecture not in self.ARCHITECTURES:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        weights = 'IMAGENET1K_V1' if pretrained else None
        model = self.ARCHITECTURES[architecture](weights=weights)
        
        # Replace final layer for custom classes
        if num_classes != 1000:
            model = self._replace_classifier(model, architecture, num_classes)
        
        return model
    
    def _replace_classifier(
        self,
        model: nn.Module,
        architecture: str,
        num_classes: int
    ) -> nn.Module:
        """Replace the final classification layer."""
        if architecture.startswith('resnet'):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        elif architecture.startswith('mobilenet'):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        elif architecture.startswith('efficientnet'):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        elif architecture.startswith('vgg'):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
        elif architecture.startswith('densenet'):
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
        
        return model
    
    def _get_default_transforms(self) -> transforms.Compose:
        """Get default image transforms."""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        top_k: int = 5
    ) -> Dict:
        """
        Predict class for a single image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with predictions
        """
        # Load and preprocess image
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
        
        # Get top-k predictions
        probs, indices = torch.topk(probabilities, top_k)
        probs = probs.cpu().numpy()[0]
        indices = indices.cpu().numpy()[0]
        
        predictions = []
        for prob, idx in zip(probs, indices):
            predictions.append({
                'class_id': int(idx),
                'class_name': self.class_names[idx],
                'confidence': float(prob)
            })
        
        return {
            'class': predictions[0]['class_name'],
            'class_id': predictions[0]['class_id'],
            'confidence': predictions[0]['confidence'],
            'top_k': predictions
        }
    
    def predict_batch(
        self,
        images: List[Union[str, np.ndarray, Image.Image]],
        top_k: int = 5,
        batch_size: int = 32
    ) -> List[Dict]:
        """
        Predict classes for multiple images.
        
        Args:
            images: List of images
            top_k: Number of top predictions
            batch_size: Batch size for inference
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Prepare batch tensor
            tensors = []
            for img in batch:
                if isinstance(img, str):
                    img = Image.open(img).convert('RGB')
                elif isinstance(img, np.ndarray):
                    img = Image.fromarray(img)
                tensors.append(self.transform(img))
            
            input_tensor = torch.stack(tensors).to(self.device)
            
            # Inference
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
            
            # Process results
            for j in range(len(batch)):
                probs, indices = torch.topk(probabilities[j], top_k)
                probs = probs.cpu().numpy()
                indices = indices.cpu().numpy()
                
                predictions = []
                for prob, idx in zip(probs, indices):
                    predictions.append({
                        'class_id': int(idx),
                        'class_name': self.class_names[idx],
                        'confidence': float(prob)
                    })
                
                results.append({
                    'class': predictions[0]['class_name'],
                    'class_id': predictions[0]['class_id'],
                    'confidence': predictions[0]['confidence'],
                    'top_k': predictions
                })
        
        return results
    
    def extract_features(
        self,
        image: Union[str, np.ndarray, Image.Image],
        layer: str = 'avgpool'
    ) -> np.ndarray:
        """
        Extract feature embeddings from an image.
        
        Args:
            image: Input image
            layer: Layer to extract features from
            
        Returns:
            Feature vector
        """
        # Load image
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Hook to capture features
        features = {}
        def hook(module, input, output):
            features['output'] = output
        
        # Register hook
        if self.architecture.startswith('resnet'):
            handle = self.model.avgpool.register_forward_hook(hook)
        elif self.architecture.startswith('efficientnet'):
            handle = self.model.avgpool.register_forward_hook(hook)
        else:
            handle = self.model.avgpool.register_forward_hook(hook)
        
        # Forward pass
        with torch.no_grad():
            self.model(input_tensor)
        
        handle.remove()
        
        return features['output'].cpu().numpy().flatten()
    
    def save(self, path: str, include_config: bool = True):
        """
        Save model to file.
        
        Args:
            path: Save path
            include_config: Save configuration alongside weights
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'architecture': self.architecture,
            'num_classes': self.num_classes,
            'class_names': self.class_names
        }, path)
        
        if include_config:
            config_path = path.with_suffix('.json')
            with open(config_path, 'w') as f:
                json.dump({
                    'architecture': self.architecture,
                    'num_classes': self.num_classes,
                    'class_names': self.class_names
                }, f, indent=2)
    
    @classmethod
    def load(cls, path: str, device: str = 'auto') -> 'ImageClassifier':
        """
        Load model from file.
        
        Args:
            path: Model path
            device: Compute device
            
        Returns:
            Loaded classifier
        """
        checkpoint = torch.load(path, map_location='cpu')
        
        classifier = cls(
            architecture=checkpoint['architecture'],
            num_classes=checkpoint['num_classes'],
            pretrained=False,
            device=device,
            class_names=checkpoint['class_names']
        )
        
        classifier.model.load_state_dict(checkpoint['model_state_dict'])
        classifier.model.eval()
        
        return classifier
    
    def export_onnx(
        self,
        path: str,
        input_size: Tuple[int, int] = (224, 224),
        opset_version: int = 11
    ):
        """
        Export model to ONNX format.
        
        Args:
            path: Output path
            input_size: Input image size
            opset_version: ONNX opset version
        """
        dummy_input = torch.randn(1, 3, *input_size).to(self.device)
        
        torch.onnx.export(
            self.model,
            dummy_input,
            path,
            opset_version=opset_version,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
    
    def train_mode(self):
        """Set model to training mode."""
        self.model.train()
    
    def eval_mode(self):
        """Set model to evaluation mode."""
        self.model.eval()


class EnsembleClassifier:
    """Ensemble of multiple classifiers for improved accuracy."""
    
    def __init__(
        self,
        classifiers: List[ImageClassifier],
        weights: Optional[List[float]] = None
    ):
        """
        Initialize ensemble.
        
        Args:
            classifiers: List of classifiers
            weights: Voting weights (uniform if None)
        """
        self.classifiers = classifiers
        self.weights = weights or [1.0] * len(classifiers)
        self.weights = np.array(self.weights) / sum(self.weights)
    
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        top_k: int = 5
    ) -> Dict:
        """Ensemble prediction."""
        all_probs = []
        
        for classifier in self.classifiers:
            result = classifier.predict(image, top_k=classifier.num_classes)
            probs = np.zeros(classifier.num_classes)
            for pred in result['top_k']:
                probs[pred['class_id']] = pred['confidence']
            all_probs.append(probs)
        
        # Weighted average
        ensemble_probs = np.average(all_probs, axis=0, weights=self.weights)
        
        # Get top-k
        top_indices = np.argsort(ensemble_probs)[::-1][:top_k]
        
        predictions = []
        for idx in top_indices:
            predictions.append({
                'class_id': int(idx),
                'class_name': self.classifiers[0].class_names[idx],
                'confidence': float(ensemble_probs[idx])
            })
        
        return {
            'class': predictions[0]['class_name'],
            'class_id': predictions[0]['class_id'],
            'confidence': predictions[0]['confidence'],
            'top_k': predictions
        }


if __name__ == '__main__':
    # Example usage
    classifier = ImageClassifier(
        architecture='resnet50',
        num_classes=10,
        pretrained=True
    )
    
    # Make prediction
    result = classifier.predict('sample.jpg')
    print(f"Predicted: {result['class']} ({result['confidence']:.2%})")
