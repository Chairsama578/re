"""
MLP Model Definition for Chromosome Classification

Multi-Layer Perceptron for classifying chromosomes using combined PCA + blob features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ChromosomeMLP(nn.Module):
    """
    Multi-Layer Perceptron for chromosome classification.
    
    Architecture:
    - Input: Combined features (PCA + blob features)
    - Hidden layers: Configurable dimensions
    - Output: 23 classes (softmax)
    - Regularization: Dropout, BatchNorm (optional)
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int = 23,
        hidden_dims: List[int] = None,
        dropout_rate: float = 0.3,
        use_batch_norm: bool = False,
        activation: str = 'leaky_relu'
    ):
        """
        Initialize MLP model.
        
        Args:
            input_dim: Input feature dimension (PCA + blob features)
            num_classes: Number of output classes (default: 23)
            hidden_dims: List of hidden layer dimensions (default: [128, 64])
            dropout_rate: Dropout rate (default: 0.3)
            use_batch_norm: Whether to use batch normalization (default: False)
            activation: Activation function ('relu', 'leaky_relu', 'tanh')
        """
        super(ChromosomeMLP, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 64]
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # Batch normalization (optional)
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'leaky_relu':
                layers.append(nn.LeakyReLU(negative_slope=0.01))
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            
            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.layers = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features [batch_size, input_dim]
        
        Returns:
            Logits [batch_size, num_classes]
        """
        return self.layers(x)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class probabilities.
        
        Args:
            x: Input features [batch_size, input_dim]
        
        Returns:
            Probabilities [batch_size, num_classes]
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class labels.
        
        Args:
            x: Input features [batch_size, input_dim]
        
        Returns:
            Predicted class indices [batch_size]
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

