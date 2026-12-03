# PyTorch implementation of the main metrics used to analyze embedding distributions

# This library is distributed under Apache 2.0 license

# (c) Kryptonite, 2024-2026

# Simplex Equiangular Tight Frame (ETF) is a mean vector configuration from Neural Collapse research area


import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os


def orthogonal_procrustes(source, target, res_norm = True):
    """
    Computes the optimal orthogonal rotation to align 'source' to 'target'.
    
    Args:
        :source (torch.Tensor) - Shape (N, n_dim), the matrix to be rotated.
        :target (torch.Tensor) - Shape (N, n_dim), the reference matrix.
        :res_norm (bool, optiona) - whether to normalize residual, default True
        
    Returns:
        :R (torch.Tensor) - The optimal rotation matrix of shape (n_dim, n_dim).
        :mean_cos (torch.Tensor) - Mean cosine distance between the aligned source and target matrices.
        :residual (torch.Tensor) - The Frobenius norm of the difference between the aligned source and target matrices.
    """

    assert source.shape == target.shape, f'target shape {target.shape} should be the same as source shape {source.shape}'
        
    # Ensure inputs are normalized float tensors
    source = F.normalize(source, p=2, dim=1).float()
    target = F.normalize(target, p=2, dim=1).float()
    
    # Compute the cross-covariance matrix M
    M = source.T @ target
    
    # Perform SVD on M
    U, S, Vh = torch.linalg.svd(M)
    
    # Compute the optimal rotation R 
    R = U @ Vh
    
    # Correct for reflection to ensure det(R) = +1
    if torch.det(R) < 0:
        # Flip the sign of the last column of U (or Vh)
        Vh[-1, :] *= -1
        R = U @ Vh
        
    # Align the source matrix
    aligned = source @ R
    
    # Calculate the residual (Frobenius distance)
    residual = torch.norm(aligned - target, p='fro')
    if res_norm:
        residual = (residual / torch.norm(target, p='fro'))
        
    mean_cos = (aligned * target).sum(axis=1)
    mean_cos = mean_cos.mean()
    
    return R, mean_cos.item(), residual.item()


def compute_mcd(E, y, M=None, normalize_inputs=True):
    """
    Computes Eucledian and Cosine Mean Centroid Distance (MCD).
    
    Args:
        :E (torch.Tensor) - Embeddings of shape (N, n_dim).
        :y (torch.Tensor) - Labels of shape (N,).
        :M (torch.Tensor, optional) - Class-mean matrix of shape (n_classes, n_dim). Calculated from E if not provided
        :normalize_inputs (bool) - whether to normalize input embeddings, default True
    
    Returns:
        :mcd_euc (torch.Tensor) - Scalar tensor representing Eucledian MCD (Chord Length when normalize_inputs = True).
        :mcd_cos (torch.Tensor) - Scalar tensor representing Cosine MCD 
    """
    n_classes = int(y.max().item()) + 1
    
    # Prepare embeddings
    E_used = F.normalize(E, p=2, dim=1) if normalize_inputs else E
    
    if M is None:
        # Compute class means
        M = compute_class_means(E_used, y, n_classes=n_classes, normalize = normalize_inputs)
    M_per_sample = M[y.type(torch.LongTensor)]
    
    # Compute MCD: Euclidean (Chord) Length
    mcd_euc = torch.norm(E_used - M_per_sample, p=2, dim=1).mean()
    
    # Compute MCD: Cosine Distance
    # This always requires E and M to be normalized
    E_norm = F.normalize(E_used, p=2, dim=1)
    M_norm = F.normalize(M, p=2, dim=1)
    M_norm_per_sample = M_norm[y.type(torch.LongTensor)]
    
    # Cosine distance = 1 - cosine_similarity
    cos_sim = (E_norm * M_norm_per_sample).sum(dim=1)
    mcd_cos = (1.0 - cos_sim).mean()
    
    return mcd_euc.item(), mcd_cos.item()


def compute_ics(M, target = None, target_name = 'ETF', normalize = True):
    """
    Computes Inter Class Separation (ICS) - deviation of class means M from target class means.
    When target_name is 'ETF', ICS is equivalent to NC2 from Neural Collapse research works.
    
    Args:
        :M (torch.Tensor) - Class-mean matrix of shape (n_classes, n_dim). Rows should be normalized.
        :target - matrix of shape (n_classes, n_dim) to compare with, default None (uses ETF as target).
        :target_name - use one of predifined targets, options ['ETF', None], default 'ETF'. Ignored when target is specified.
        :normalize - whether to normalize the result, default True.
        
    Returns:
        :ics (torch.Tensor) - Scalar tensor representing ICS.
    """
    if target is not None:
        assert M.shape == target.shape, f'target shape {target.shape} should be the same as M shape {M.shape}'
    
    if target is not None and target_name:
        # TODO make this a warning!
        print('Custom target matrix is provided while target name is ETF; Using the custom target.')
    
    n_classes = M.shape[0]
    
    # Compute the Gram matrix of Mean class vectors (n_classes, n_classes)
    # Assuming M rows are L2-normalized, this is the cosine similarity matrix.
    M_norm = F.normalize(M, p=2, dim=1)
    Gram = M_norm @ M_norm.T
    
    if target is None and target_name == 'ETF':
        # Construct the ideal Simplex ETF Gram matrix
        # Diagonal = 1, Off-diagonal = -1/(n_classes-1)
        target_matrix = torch.full((n_classes, n_classes), -1.0 / (n_classes - 1), device=M.device)
        target_matrix.fill_diagonal_(1.0)
        
    if target is not None:
        # compute the Gram matrix of the target
        target_norm = F.normalize(target, p=2, dim=1)
        target_matrix = target_norm @ target_norm.T

    # normalized version
    if normalize:
        Gram = Gram / torch.norm(Gram, p='fro')
        target_matrix = target_matrix / torch.norm(target_matrix, p='fro')
        
    # Compute ICS as the Frobenius norm of the difference
    ics = torch.norm(Gram - target_matrix, p='fro')
    
    return ics.item()


def compute_inductive_margins(E_train, y_train, E_test, y_test, M_train=None, to_viz=False, 
                              to_save=True, exp_name='margins_default', viz_dir='viz_results', res_dir='analysis_results'):
    """
        Computes inductive margins using train class means applied to test embeddings.
    
    Args:
        :E_train (torch.Tensor) - Train dataset embeddings of shape (N_train, n_dim).
        :y_train (torch.Tensor) - Train dataset labels of shape (N_train,).
        :E_test (torch.Tensor) - Test dataset embeddings of shape (N_test, n_dim).
        :y_test (torch.Tensor) - Test dataset labels of shape (N_test,).
        :M_train (torch.Tensor) - Train class-mean matrix of shape (n_classes, n_dim). Calculated from E_train if not provided
        :to_show (bool, optional) - whether to show inductive margine histogram, default=True)
        :to_save (bool, optional) - where to save the results to disk
        :exp_name (str, optional) - experiment name used in save file names, default 'margins_default'
        :viz_dir (str, optional) - name of the directory used to save histograms, default viz_results
        :res_dir (str, optional) - name of the directory used to save numerical results, default analysis_results

    Returns:
        :margins (np.array) - array of margins for every test sample of shape (N_test,)
        :mean_margins (float) - mean of all margins, measures cluster separation.
        :mean_positive_margins (float) - mean of all positive margins, related to generalization accuracy.
    """
    
    n_classes = int(y_train.max().item()) + 1

    # Train class means
    M = M_train if M_train is not None else compute_class_means(E_train, y_train, normalize = True)

    # Similarities of each test sample to every train class mean
    E_used = F.normalize(E_test, p=2, dim=1).to(E_test.device)
    sims = E_used @ M.T # (N_test, n_classes)
    
    # convert to numpy for plotting
    sims = sims.detach().cpu().numpy()
    sims = np.asarray(sims)
    classes = np.arange(n_classes)

    # Position of the true label in the `classes` array
    # (handles classes that aren't contiguous 0..C-1)
    label_to_col = {int(c): i for i, c in enumerate(classes)}
    y_col = np.array([label_to_col[int(y)] for y in y_test], dtype=np.int64)

    correct = sims[np.arange(len(y_test)), y_col]
    sims_wrong = sims.copy()
    sims_wrong[np.arange(len(y_test)), y_col] = -np.inf
    max_wrong = sims_wrong.max(axis=1)
    
    margins = correct - max_wrong
    mean_margins = margins.mean()
    mean_positive_margins = (margins > 0).mean()
    
    # save the results
    if to_save:
        # saving the values
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)
        with open(os.path.join(res_dir,'inductive_margins_{}.log'.format(exp_name)), 'a') as log_file:
            log_file.write(f'mean margins: {mean_margins}, mean of positive margins {mean_positive_margins}\n')
    
    # making the histogram 
    if to_viz or to_save:
        plt.figure(figsize=(8, 4))
        plt.hist(margins, bins=100)
        plt.axvline(0, color='r', linestyle='--', label='decision boundary')
        plt.xlabel("inductive margin")
        plt.ylabel("count")
        plt.title(f"Inductive margins (mean positive = {mean_positive_margins:.3f}, total mean = {mean_margins:.3f})")
        plt.legend()
        
        # saving the histogram    
        if to_save:
            if not os.path.exists(viz_dir):
                os.makedirs(viz_dir)
            plt.savefig(os.path.join(viz_dir, 'inductive_margins_' + exp_name + '.png'))
        
        # showing the histogram or closing it
        if to_viz:
            plt.show() 
        else:
            plt.close()

    return margins, mean_margins, mean_positive_margins