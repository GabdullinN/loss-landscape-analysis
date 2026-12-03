# Supplementary functions for embedding distribution analysis

# This library is distributed under Apache 2.0 license

# (c) Kryptonite, 2024-2026


import torch
import torch.nn.functional as F
import numpy as np

def compute_class_means(E, y, n_classes=None, normalize = True):
    """
    Computes class-mean embeddings.
    
    Args:
        :E (torch.Tensor) - Embeddings of shape (N, n_dim).
        :y (torch.Tensor) - Labels of shape (N,), dtype long.
        :n_classes (int, optional) - Total number of classes, default max(y)+1.
        :normalize - whether to normalize output means, default True.
        
    Returns:
        :M (torch.Tensor): Class means of shape (n_classes, n_dim).
    """
    if n_classes is None:
        n_classes = int(y.max().item()) + 1
        
    # Create a one-hot matrix for labels: (N, n_classes)
    y_onehot = F.one_hot(y.type(torch.LongTensor), num_classes=n_classes).float().to(E.device)
    
    # Sum of embeddings per class
    class_sums = y_onehot.T @ E  # (n_classes, n_dim)
    
    # Count of samples per class
    class_counts = y_onehot.sum(dim=0)  # (n_classes,)
    class_counts = torch.clamp(class_counts, min=1e-8)
    
    # Compute means
    M = class_sums / class_counts.unsqueeze(1)  # (n_classes, n_dim)
    if normalize:
        M = F.normalize(M, p=2, dim=1)
    
    return M


def compute_all_embeddings(model, loader, n_feat, device='cpu'):
    """
    Computes ll emeddings using dataloader.
    
    Args:
        :model - pytorch neural network model object
        :loader - pytorch dataloader object
        :n_feat (int) - embedding dimension (number of model features
        :device (optional, str) - computational device, default = 'cpu'
        
    Returns:
        torch.Tensors of all embeddings [N, n_feat] and labels [N], where N is dataset size
    """
    
    batch_size = loader.batch_size
    
    # using len(loader.dataset) does not account for drop last
    test_embs = torch.zeros([len(loader)*batch_size,n_feat])
    test_labels = torch.zeros(len(loader)*batch_size)
    
    cur_i = 0
    for i, batch in enumerate(loader):
        x = batch[0].to(device) 
        labels = batch[1]

        pred = model(x)
        test_embs[cur_i*batch_size:(cur_i+1)*batch_size,...] = pred.detach().cpu()
        test_labels[cur_i*batch_size:(cur_i+1)*batch_size,...] = labels.detach().cpu()

        cur_i += 1
        
    return test_embs, test_labels