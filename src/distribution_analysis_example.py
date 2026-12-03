# This script shows how to calculate distribution analysis metrics wihtout using other LLA capabitilies

# This library is distributed under Apache 2.0 license

# (c) Kryptonite, 2024-2026

import copy
import argparse
import os
import random
import warnings
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
from torchvision.transforms import ToTensor
import numpy as np

# analysis functions
from src_lla import compute_all_embeddings, compute_class_means, orthogonal_procrustes, compute_mcd, compute_ics, compute_inductive_margins

# classification accuracy - for reference only
def calc_acc(model, train_loader, device='cpu'):

    cor = 0
    for i, batch in enumerate(train_loader):
        
        x = batch[0].to(device)
        labels = batch[1].to(device)
        
        preds = model(x, return_features=False) # output logits
        pred_labels = torch.argmax(preds, dim=1)
        cor += pred_labels[pred_labels == labels].shape[0]
        
    acc = cor/(len(train_loader)*train_loader.batch_size)
        
    return acc

# Headless version to compute penultimate layer embeddings
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1   = nn.Linear(16*5*5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

    def forward(self, x, return_features=True):
        
        x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))
        x = F.max_pool2d(F.relu(self.conv2(x)), (2, 2))
        x = x.view(-1, self.num_flat_features(x))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        if return_features:
            return x
        x = self.fc3(x)
        return x

    def num_flat_features(self, x):
        '''
        Get the number of features in a batch of tensors `x`.
        '''
        size = x.size()[1:]
        return np.prod(size)  


def main(args):
    
    if args.cuda:
        print('Checking if cuda is available...')
        device = "cuda" if torch.cuda.is_available() else "cpu"
        #if device == 'cpu':
        #    print('Warning! --cuda was specified but cuda is not available!')
    else:
        device = 'cpu'
    print("Project running on device: ", device)
    
    exp_name = args.name
    data_path = args.data
    viz_dir = args.viz_dir
    res_dir = args.res_dir
    weight_path = args.weights
    normalize_inputs = not args.nonorm_inputs
    normalize_outputs = not args.nonorm_outputs
    seed = args.seed
    batch_size = args.batch_size
    to_save = True
    
    if data_path == '-1': # use default
        data_path = '../data'
    
    if weight_path == 'None':
        weight_path = None
        
    if weight_path == '-1': # use default
        weight_path = 'example_weights/lenet_example.pth'

    if not os.path.exists(viz_dir):
        os.makedirs(viz_dir)
        
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    
    if seed is not None:
        random.seed(seed)
        #if numpy is not None:
        #    numpy.random.seed(seed)
        torch.random.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    
    mnist_train = datasets.MNIST(root=data_path, train=True, download=True,transform=ToTensor())
    train_loader = torch.utils.data.DataLoader(mnist_train, batch_size=batch_size, shuffle=True)

    mnist_test = datasets.MNIST(root=data_path, train=False, download=True,transform=ToTensor())
    test_loader = torch.utils.data.DataLoader(mnist_test, batch_size=batch_size, shuffle=False)
    
    # for the sake of generality this is implemented here without loaders - distribution analysis functions do not necessarily require lla/esd wrappers
    model = LeNet()
    if weight_path is not None:
        model.load_state_dict(torch.load(weight_path,map_location=device)) # load example pre-trained weights
    model.to(device)
    
    # train and test accuracy - for reference only
    train_acc = calc_acc(model, train_loader, device=device)
    test_acc = calc_acc(model, test_loader, device=device)
    print('')
    print('Accuracy is calculated solely for reference purposes')
    print(f'Model train accuracy is {train_acc:.3f} and test accuracy is {test_acc:.3f}')

    t0 = time.time()
    
    # Compute all train and test embeddings
    E_train, y_train = compute_all_embeddings(model, train_loader, n_feat=84, device=device)
    E_test, y_test = compute_all_embeddings(model, test_loader, n_feat=84, device=device)
    print('')
    print('Computed train and test embeddings')
    
    # compute train and test mean class embeddings 
    M_train = compute_class_means(E_train, y_train, normalize = normalize_outputs)
    M_test = compute_class_means(E_test, y_test, normalize = normalize_outputs)
    print('Computed train and test mean class embedding matrices')
    
    # Orthogonal Procrustes analysis of train and test distributions 
    # mean_cos range is [-1,1], residual is [0,2]
    _, mean_cos, residual = orthogonal_procrustes(M_train, M_test, res_norm = normalize_outputs)
    print('')
    print('Orthogonal Procrustes analysis of train and test distributions')
    print(f'Mean cosine similarity after alignment: {mean_cos:.3f}')
    print(f'Normalized residual after alignment: {residual:.3f}')
    
    # Train and test MCD, Chord Length range is [0,2], Cosine [-1,1]
    mcd_e_train, mcd_c_train = compute_mcd(E_train, y_train, M=M_train, normalize_inputs=normalize_inputs)
    mcd_e_test, mcd_c_test = compute_mcd(E_test, y_test, M=M_test, normalize_inputs=normalize_inputs)
    print('')
    print(f'Train MCD: Eucledian Chord {mcd_e_train:.3f}, Cosine {mcd_c_train:.3f}')
    print(f'Test MCD: Eucledian Chord {mcd_e_test:.3f}, Cosine {mcd_c_test:.3f}')
    
    # Train and test MCD, range [0,2]
    ics_etf_train = compute_ics(M_train, target_name = 'ETF', normalize = normalize_outputs)
    ics_etf_test = compute_ics(M_test, target_name = 'ETF', normalize = normalize_outputs)
    mutual_ics = compute_ics(M_train, target = M_test, target_name = None, normalize = normalize_outputs)
    print('')
    print(f'ICS between train means and ETF: {ics_etf_train:.3f}')
    print(f'ICS between test means and ETF: {ics_etf_test:.3f}')
    print(f'ICS between train and test means: {mutual_ics:.3f}')
    
    margins, mean_margins, mean_positive_margins = compute_inductive_margins(E_train, y_train, E_test, y_test, M_train=M_train, to_viz=False, 
                                  to_save=to_save, exp_name=exp_name, viz_dir=viz_dir, res_dir=res_dir)
    
    print('')
    print(f'Mean of inductive margines is {mean_margins:3f} and mean of positive margines is {mean_positive_margins:3f}')
    
    if to_save:
        with open(os.path.join(res_dir,'distribution_analysis_{}.log'.format(exp_name)), 'a') as log_file:
            log_file.write(f'Train MCD: Eucledian Chord {mcd_e_train:.3f}, Cosine {mcd_c_train:.3f}\n')
            log_file.write(f'Test MCD: Eucledian Chord {mcd_e_test:.3f}, Cosine {mcd_c_test:.3f}\n')               
            log_file.write(f'ICS between train means and ETF: {ics_etf_train:.3f}\n')
            log_file.write(f'ICS between test means and ETF: {ics_etf_test:.3f}\n')
            log_file.write(f'ICS between train and test means: {mutual_ics:.3f}\n')
            log_file.write(f'Mean cosine similarity after Procrustes alignment: {mean_cos:.3f}\n')
            log_file.write(f'Normalized residual after alignment: {residual:.3f}\n')
            
            print('')
            print('Finished!')
            print(f'Numeric results are saved in {res_dir} and histograms are saved in {viz_dir} using experiment name {exp_name}')

    t1 = time.time() - t0
    print(f'Evaluation took {t1:.2f} seconds')
            
    
if __name__ == '__main__':
    
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, required=False, default='-1', help="path to data, default = -1 (use default from loader)")
    p.add_argument('--weights', type=str, required=False, default='-1', help="path to model weights, default = -1 (use default from loader)")
    p.add_argument('-batch', '--batch_size', type=int, required=False, default=1000, help="batch size for dataloaders (int), default = 1000")
    p.add_argument('--seed', type=int, required=False, default=None, help="seed value for random values (int), default = None")
    p.add_argument('-vd', '--viz_dir', type=str, required=False, default='viz_results', help="dir to save landscape images, default = viz_results")
    p.add_argument('-rd', '--res_dir', type=str, required=False, default='analysis_results', help="dir to save hessian criteria, default = analysis_results")
    p.add_argument('-ni', '--nonorm_inputs',
                   required=False,
                   default=False,
                   action='store_true',
                   help='whether to use unnormalized inputs, default = False')
    p.add_argument('-no', '--nonorm_outputs',
                   required=False,
                   default=False,
                   action='store_true',
                   help='whether to use unnormalized outputs, default = False')
    p.add_argument('--cuda',
                   required=False,
                   default=False,
                   action='store_true',
                   help='use cuda (gpu), default: no (cpu)')
    p.add_argument('--name',
                   help='experiment name used in output image names',
                   required=False,
                   default='example',
                   type=str)

    
    # Parse and validate script arguments.
    args = p.parse_args()
    
    main(args)
