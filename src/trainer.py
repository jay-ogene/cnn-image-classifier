"""
Image Classifier Training Pipeline
Author: Jude Ogene
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Callable
from tqdm import tqdm
import json
from datetime import datetime


class ClassifierTrainer:
    """Training pipeline for image classifiers."""
    
    def __init__(
        self,
        model: nn.Module,
        train_dir: str,
        val_dir: Optional[str] = None,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        device: str = 'auto',
        num_workers: int = 4,
        output_dir: str = 'runs'
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_dir: Training data directory
            val_dir: Validation data directory
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Initial learning rate
            device: Compute device
            num_workers: Data loading workers
            output_dir: Output directory for checkpoints
        """
        self.model = model.model if hasattr(model, 'model') else model
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = self._get_device(device)
        self.num_workers = num_workers
        self.output_dir = Path(output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Move model to device
        self.model.to(self.device)
        
        # Setup data loaders
        self.train_loader, self.val_loader, self.class_names = self._setup_data(
            train_dir, val_dir
        )
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        self.best_val_acc = 0.0
    
    def _get_device(self, device: str) -> str:
        if device == 'auto':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        return device
    
    def _setup_data(
        self,
        train_dir: str,
        val_dir: Optional[str]
    ) -> tuple:
        """Setup data loaders with augmentation."""
        
        # Training transforms with augmentation
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Validation transforms (no augmentation)
        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Create datasets
        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        class_names = train_dataset.classes
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
        
        val_loader = None
        if val_dir:
            val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True
            )
        
        return train_loader, val_loader, class_names
    
    def train(
        self,
        early_stopping_patience: int = 10,
        save_best: bool = True,
        mixed_precision: bool = False
    ) -> Dict:
        """
        Train the model.
        
        Args:
            early_stopping_patience: Epochs without improvement before stopping
            save_best: Save best model checkpoint
            mixed_precision: Use automatic mixed precision
            
        Returns:
            Training history
        """
        print(f"Training on {self.device}")
        print(f"Classes: {self.class_names}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        scaler = torch.cuda.amp.GradScaler() if mixed_precision else None
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(scaler)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
            
            # Validation phase
            if self.val_loader:
                val_loss, val_acc = self._validate_epoch()
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
                
                # Check for improvement
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    patience_counter = 0
                    if save_best:
                        self._save_checkpoint('best_model.pth')
                else:
                    patience_counter += 1
                
                print(f"Epoch {epoch+1}/{self.epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
                
                # Early stopping
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                print(f"Epoch {epoch+1}/{self.epochs} - "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            
            # Update learning rate
            self.scheduler.step()
        
        # Save final model
        self._save_checkpoint('final_model.pth')
        self._save_history()
        
        return self.history
    
    def _train_epoch(self, scaler: Optional[torch.cuda.amp.GradScaler]) -> tuple:
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': running_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def _validate_epoch(self) -> tuple:
        """Validate for one epoch."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc='Validation'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.output_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'class_names': self.class_names,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }, path)
        print(f"Saved checkpoint: {path}")
    
    def _save_history(self):
        """Save training history."""
        path = self.output_dir / 'history.json'
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)


class DataAugmentation:
    """Data augmentation configurations."""
    
    @staticmethod
    def get_train_transforms(
        input_size: int = 224,
        auto_augment: bool = False
    ) -> transforms.Compose:
        """Get training transforms."""
        transform_list = [
            transforms.RandomResizedCrop(input_size),
            transforms.RandomHorizontalFlip(),
        ]
        
        if auto_augment:
            transform_list.append(transforms.AutoAugment())
        else:
            transform_list.extend([
                transforms.RandomRotation(15),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            ])
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        return transforms.Compose(transform_list)
    
    @staticmethod
    def get_val_transforms(input_size: int = 224) -> transforms.Compose:
        """Get validation transforms."""
        return transforms.Compose([
            transforms.Resize(int(input_size * 1.14)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


if __name__ == '__main__':
    from classifier import ImageClassifier
    
    # Example training
    classifier = ImageClassifier(
        architecture='resnet50',
        num_classes=10,
        pretrained=True
    )
    
    trainer = ClassifierTrainer(
        model=classifier,
        train_dir='data/train',
        val_dir='data/val',
        epochs=50,
        batch_size=32
    )
    
    history = trainer.train()
