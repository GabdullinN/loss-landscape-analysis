# Hessian spectral analysis and visualization functions

# This library is distributed under Apache 2.0 license

# (c) Kryptonite, 2024-2026

import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import pickle

from src_lla.hessian import hessian_calc

# TODO: take this from config or allow user input with flag
default_viz_dir = 'viz_results'
default_res_dir = 'analysis_results'


def mp_hesd_check(Ct):
    """
    Checks hesd type based on Ct value, see https://arxiv.org/abs/2504.17618 for details
    
    :Ct - value of Ct criterion
    returns True for MP-HESD and False for MN-HESD
    
    """
    
    threshold = -0.6
    
    if Ct >= threshold:
        return True
    else:
        return False


def hessian_criteria(eigenvalues,weights,n):
    
    """
    calculates Hessian criteria re Khn based on Gaussian quadrature
    of spectral decomposition, where n is a power

    :eigenvalues - eigenvalues of spectral decomposition
    :weights - weights of spectral decomposition    
    :n - power for eigenvalues*weights product, float; recommended 0<n<1
    returns re and Khn values (float)
    """

    if n < 0:
        warnings.warn('Using negative power for Khn calculation will lead to incrorrect results!')

    re = []
    Khn = []
    Ct = []
    
    for i in range(len(eigenvalues)):
        eigs = np.array(eigenvalues[i])
        
        cur_Ct = np.min(eigs)/np.max(eigs)
        Ct.append(cur_Ct)
        re.append(np.abs(cur_Ct))
        
        eig_ws = np.real(np.array(weights[i]))
        eig_pos = np.sum(np.power(eigs[eigs>0]*eig_ws[eigs>0],n))
        eig_neg = np.sum(np.power(np.abs(eigs[eigs<0]*eig_ws[eigs<0]),n))
    
        Khn.append(np.abs(eig_neg/eig_pos))

    re = np.mean(np.array(re), axis=0)
    Khn = np.mean(np.array(Khn), axis=0)
    Ct = np.mean(np.array(Ct), axis=0)
    
    return re, Khn, Ct


def gaussian_conv(x, s2):
    return np.exp(-x**2 / (2.0 * s2)) / np.sqrt(2 * np.pi * s2)


def density_plot(eigenvalues, weights, num_bins=10000, s2=1e-5, ext=0.001):
    """
    evaluates parameters of density plot in histogram form 

    :eigenvalues - eigenvalues of spectral decomposition
    :weights - weights of spectral decomposition
    :num_bins - number of eigenvalue bins in histogram
    :s2 - squared sigma used for gaussian convolution
    :ext - horizontal plot offset
    returns density and segments for plotting
    """

    eigenvalues = np.array(eigenvalues)
    weights = np.array(weights)

    y_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + ext
    y_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - ext
    segments = np.linspace(y_min, y_max, num=num_bins)
    s2 = s2 * max(1, (y_max - y_min))

    num_runs = eigenvalues.shape[0]
    bin_density = np.zeros((num_runs, num_bins))

    # calculating bin density values
    for i in range(num_runs):
        for j in range(num_bins):
            x = segments[j]
            bin_val = gaussian_conv(x - eigenvalues[i, :], s2)
            bin_density[i, j] = np.sum(bin_val * weights[i, :])
    density = np.mean(bin_density, axis=0)
    density = density / (np.sum(density) * (segments[1] - segments[0])) # normalized
    return density, segments


def esd_plot(eigenvalues, weights,to_save=False,to_viz=True,exp_name='esd_example',viz_dir=default_viz_dir,to_return=False):

    """
    plots and saves esd in histogram form 

    :eigenvalues - eigenvalues of spectral decomposition
    :weights - weights of spectral decomposition
    :to_save - whether to save the results in viz_dir
    :to_viz - whether to show to plots (in notebook)
    :viz_dir - path to directory for output files
    :exp_name - tag of experiment used in names of output files
    :to_return whether to return density, segments (mainly for debugging)
    returns density, segments or none
    """
    
    density, segments = density_plot(eigenvalues, weights)
    plt.semilogy(segments, density + 1.0e-7)
    plt.ylabel('Density (Log Scale)', fontsize=16, labelpad=10)
    plt.xlabel('Eigenvalues', fontsize=16, labelpad=10)
    plt.axis([np.min(eigenvalues) - 1, np.max(eigenvalues) + 1, None, None])
    plt.tight_layout()
    
    if to_save:    
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir)
        
        plt.savefig(os.path.join(viz_dir, exp_name + '_esd.png'))
        if not to_viz:
            plt.close()
    
    if to_viz:
        plt.show()
    else:
        plt.close()
        
    if to_return: # this option is for debug purposes only
        return density, segments


def eval_save_esd(hessian,n_iter=100,n_v=1,max_v=10,mask_idx=None,to_save=False,to_viz=True,exp_name='esd_example',
                  viz_dir=default_viz_dir,res_dir=default_res_dir,calc_crit=False,n_kh=0.5):

    """
    calculates and plots hessian esd

    :hessian - hessian class object
    :n_iter - max number of iterations for esd approximation
    :n_v - number of esd evaluation runs
    :max_v - max number of saved orthogonal vectors for esd approximation (increases required memory!!!)
    :mask_idx - list of layer indexes to keep for hessian calcualtions
    :to_save - whether to save the results in viz_dir
    :to_viz - whether to show to plots (in notebook)
    :viz_dir - path to directory for output files
    :exp_name - tag of experiment used in names of output files
    returns tuple re, Khn, Ct or None, None, None
    """
    
    eigs, weights = hessian.esd_calc(n_iter=n_iter,n_v=n_v,max_v=max_v,mask_idx=mask_idx)
    esd_plot(eigs, weights, to_save=to_save,to_viz=to_viz,viz_dir=viz_dir,exp_name=exp_name)

    if calc_crit:
        re, Khn, Ct = hessian_criteria(eigs,weights,n_kh)

        if to_save:
            if not os.path.exists(res_dir):
                os.makedirs(res_dir)
            with open(os.path.join(res_dir,'hessian_criteria_{}.log'.format(exp_name)), 'a') as log_file:
                    log_file.write(f're: {re:.4f}, Kh{n_kh:.4f}: {Khn:.4f}, Ct: {Ct:.4f}\n')
        
        return re, Khn, Ct

    return None, None, None


def viz_esd(model,metric,eigs=False,top_n=2,eigs_n_iter=100,eigs_tol=1e-3,trace=False,trace_n_iter=100,trace_tol=1e-3,
            esd=True,esd_n_iter=100,n_v=1,max_v=10,mask_idx=None,to_save=False, 
            to_viz=True,exp_name='esd_example',viz_dir=default_viz_dir,res_dir=default_res_dir,calc_crit=False,n_kh=0.5,check_hesd_type=False):

    """
    a funtions that collects different operations with hessian: eigs and esd

    :model - neural network torch model object
    :metric - loss evaluator Metric object
    :eigs - wheater to calculated hessian eigenvalues and eigenvectors or not
    :esd - whether to calculated hessian esd or not
    :calc_crit - whether to calculate hessian criteria re and Khn
    :n_kh - power for Khn criterion
    :top_n - number of top eigenvalues to compute
    :eigs_n_iter - number of iterations in eigs calculation
    :tol - tolerance to compare eigenvalues on consecutive iterations
    :esd_n_iter - max number of iterations for esd approximation
    :n_v - number of esd evaluation runs
    :max_v - max number of saved orthogonal vectors for esd approximation (increases required memory!!!)
    :mask_idx - list of layer indexes to keep for hessian calcualtions
    :to_save - whether to save the results (into viz_dir for plots and res_dir for criteria)
    :to_viz - whether to show to plots (in notebook)
    :viz_dir - path to directory to save output plots
    :res_dir - path to directory to save output results
    :exp_name - tag of experiment used in names of output files
    returns a dist of results 
    """

    if calc_crit and not esd:
        raise AttributeError('Hessian criteria calculation is requested but esd calculation is disabled! Please call viz_esd with esd=True.')
        
    if check_hesd_type and not calc_crit:
        raise AttributeError('HESD type check is requested but Hessian criteria calculation is disabled! Please call viz_esd with calc_crit=True.')

    results = {} # to be filled with eigenvalues, eigenvectors, trace, re, Khn, Ct, HESD_type
    hessian = hessian_calc(model,metric)

    ### check if mask_idx is not list, or negative values in mask_idx, or values greater than the number of model layers are present
    if mask_idx is not None and (type(mask_idx) is not list or len([el for el in mask_idx if el<0])>0 or len([el for el in mask_idx if el>len(hessian.params)])>0):
        print('Warning! Invalid indexes encountered in mask index list, only positive numbers less than max model layer number are allowed!')
        print('Setting mask_idx to None')
        mask_idx = None
    
    if esd:
        re, Khn, Ct = eval_save_esd(hessian,n_iter=esd_n_iter,n_v=n_v,max_v=max_v,mask_idx=mask_idx,to_save=to_save,
                            to_viz=to_viz,viz_dir=viz_dir,res_dir=res_dir,exp_name=exp_name,calc_crit=calc_crit,n_kh=n_kh)

        if calc_crit: 
            results['re'] = re
            results['Khn'] = Khn
            results['Ct'] = Ct
            if check_hesd_type:
                results['HESD_type'] = mp_hesd_check(Ct)

    if eigs:
        eigenvalues, eigenvectors = hessian.eigs_calc(top_n=top_n,n_iter=eigs_n_iter,tol=eigs_tol,mask_idx=mask_idx)
        results['eigenvalues'] = eigenvalues
        results['eigenvectors'] = eigenvectors
        
    if trace:
        results['trace'] = hessian.tr_calc(n_iter=trace_n_iter,tol=trace_tol,mask_idx=mask_idx)
        
    hessian.reset()
    
    if to_save:
            
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)
        
        if 'eigenvalues' in results:
            with open(os.path.join(res_dir,'eigenvalues_{}.log'.format(exp_name)), 'a') as log_file:
                log_file.write(f"{results['eigenvalues']}\n")
        if 'eigenvectors' in results:
            with open(os.path.join(res_dir,'eigenvectors_{}.pickle'.format(exp_name)), 'wb') as save_file:
                pickle.dump(results['eigenvectors'], save_file, protocol=pickle.HIGHEST_PROTOCOL)
        if 'trace' in results:
            with open(os.path.join(res_dir,'trace_{}.log'.format(exp_name)), 'a') as log_file:
                log_file.write(f"{results['trace']:.4f}\n")
    
    return results

