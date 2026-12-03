# 1. Embedding Distribution Analysis Metrics

This readme describes the embedding distribution analysis functions which LLA provides. All these functions can be imported directly from src_lla. The usage examples can be found in distribution_analysis_example.py and notebook with the same name. 

**1.1 Orthogonal Procrustes (orthogonal_procrustes)**

Procrustes analysis allows to identify the optimal rotation which aligns two distributions. It can be used to assess how different two mean vector arrangements are by accessing mean cosine similarity and residual after optimal rotation. High cossim and low residual can be treated as evidence of good match between the distributions. It is highly recommended to use the normalized version of residual, which is calculated using the Frobenius norm of one of the matrices.

```
Args:
    :source (torch.Tensor) - Shape (N, n_dim), the matrix to be rotated.
    :target (torch.Tensor) - Shape (N, n_dim), the reference matrix.
    :res_norm (bool, optiona) - whether to normalize the residual, default True
    
Returns:
    :R (torch.Tensor) - The optimal rotation matrix of shape (n_dim, n_dim).
    :mean_cos (torch.Tensor) - Mean cosine distance between the aligned source and target matrices.
    :residual (torch.Tensor) - The Frobenius norm of the difference between the aligned source and target matrices.
```

**1.2. Mean Centroid Distance (compute_mcd)**

Mean Centroid Distance (MCD) is a measure of average class cluster size. Small MCD, which corresponds to compact clusters, is generally preferred. Eucledian and Cosine versions of MCD are calculated by compute_mcd. When normalize_inputs=True, Eucledian distance becomes Chord distance on a hypersphere surface, which is bound to [0,2] range. It is advised to use normalized embeddings to obtain comparable results. Cosine MCD is always computed using normalized embeddings. 

```
Args:
    :E (torch.Tensor) - Embeddings of shape (N, n_dim).
    :y (torch.Tensor) - Labels of shape (N,).
    :M (torch.Tensor, optional) - Class-mean matrix of shape (n_classes, n_dim). Calculated from E if not provided
    :normalize_inputs (bool) - whether to normalize input embeddings, default True

Returns:
    :mcd_euc (torch.Tensor) - Scalar tensor representing Eucledian MCD (Chord Length when normalize_inputs = True).
    :mcd_cos (torch.Tensor) - Scalar tensor representing Cosine MCD 
```

**1.3. Inter Class Separation (compute_ics)**

Inter Class Separation (ICS) measures Frobenius distance between Gram matrices of means of two distributions. It assesses how one mean embedding vector distribution is similar to another, and if class separation in one distribution is known (or predefined), ICS becomes a measure of average mean class vector distance. LLA supports Equiangular Tight Frame (ETF) as the default target, which when used makes ICS the same as NC2 (Second Neural Collapse Metric). However, it can be used to measure mean distance between any two configurations, e.g. train and test dataset mean embedding vector arrangements, it which case it can be treated as a measure of generalization gap.

```
Args:
    :M (torch.Tensor) - Class-mean matrix of shape [n_classes, n_dim]. Rows should be normalized.
    :target - matrix of shape [n_classes, n_dim] to compare with, default None (uses ETF as target).
    :target_name - use one of predifined targets, options ['ETF', None], default 'ETF'. Ignored when target is not None
    :normalize - whether to normalize the result, default True.
    
Returns:
    :ics (torch.Tensor) - Scalar tensor representing ICS.
```

**1.4. The Distribution of Inductive Margins (compute_inductive_margins)**

Inductive Margins show how well class means and decision boundaries learned on train dataset can be trasfered to test dataset. LLA outputs the histogram of all margins, mean of all margins and mean of positive margins. The histogram can be characterized by the position of its mean as being left-shifted, right-shifted, or symmetrical. Left-shifted histogram is a consequence of overlapping clusters, and right-shifted histogram corresponds to well-separated clusters. Symmetrical histogram emerges when cluster boundaries are sufficiently close for labeling function to become inconclusive (there is always two or more similar candidate clusters). Therefore, right-shifted histogram with positive mean of all margins is preferred. Mean of positive margins is a generalization measure, which is also desired to be high. Mean of positive margins is also Nearest Class Mean classifier accuracy when using train means on test data.  

```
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
```

# 2. Embedding Evaluation Functions

LLA provides several functions which can be used to calculate datasets embeddings and their means. User is not required to use them to execute the functions listed in Section 1, these are provided as example way of conducting necessary computations.

**2.1 Class mean computation (compute_class_means)**

This function computes class means using tensors of all embeddings and labels. It is highly advised to use normalized embeddings and to use output normalization (unless Eucledian distance metrics are calculated).

```    
    Args:
        :E (torch.Tensor) - Embeddings of shape (N, n_dim).
        :y (torch.Tensor) - Labels of shape (N,), dtype long.
        :n_classes (int, optional) - Total number of classes, default max(y)+1.
        :normalize - whether to normalize output means, default True.
        
    Returns:
        :M (torch.Tensor): Class means of shape (n_classes, n_dim).
```

**2.2 Computing dataset embeddings (compute_all_embeddings)**

This function computes all dataset embeddings by iterating a PyTorch dataloader and running model inference. Embedding dimensions (model penultimate layer number of features) are needed to preallocate space for all embeddings to reduce time required for processing large datasets. Please note that executing this functions can be time and memory consuming, since it requires one forward pass for every dataset element (every dataloader batch). 

```
    Args:
        :model - pytorch neural network model object
        :loader - pytorch dataloader object
        :n_feat (int) - embedding dimension (number of model features)
        :device (optional, str) - computational device, default = 'cpu'
        
    Returns:
        tople of torch.Tensors of all embeddings [N, n_feat] and labels [N], where N is dataset size
```