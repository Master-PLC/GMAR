import argparse
import json
import logging
import os
import pickle
import random
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import torch
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import Dataset


class Scheduler(object):
    def __init__(self, optimizer, scheduler_type=None, lr_decay=0.5, min_lr=1e-6, step_size=10, mode=0):
        self.optimizer = optimizer
        self.scheduler_type = scheduler_type
        self.last_lr = optimizer.param_groups[0]['lr']
        if scheduler_type is None or scheduler_type == 'none':
            self.scheduler = None
        elif scheduler_type == 'reduce':
            _mode = 'min' if mode == 0 else 'max'
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=_mode, factor=lr_decay, patience=step_size, min_lr=min_lr)
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=step_size, eta_min=min_lr)
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=lr_decay)
        else:
            raise NotImplementedError

    def step(self, val_loss=None):
        if self.scheduler_type is None or self.scheduler_type == 'none':
            return
        elif self.scheduler_type == 'reduce':
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()
        self.lr_info()

    def lr_info(self):
        last_lr = self.scheduler._last_lr[0]
        if last_lr != self.last_lr:
            print(f'Updating learning rate ({self.last_lr} --> {last_lr}).')
            self.last_lr = last_lr


def update_dict(dic, key, value):
    if key not in dic:
        dic[key] = [value]
    elif key in dic:
        dic[key].append(value)
    return dic


def update_dict_multikeys(dic, keys, values):
    for i, key in enumerate(keys):
        dic = update_dict(dic, key, values[i])
    return dic


def seed_all(seed_value):
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    random.seed(seed_value)  # Python
    np.random.seed(seed_value)  # cpu vars
    torch.manual_seed(seed_value) # cpu vars

    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)  # gpu vars
        torch.backends.cudnn.deterministic = True  #needed
        torch.backends.cudnn.benchmark = False


def save_pkl(path, data):
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def load_pkl(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data


def get_shared_parameters(model, n_task=1):
    if n_task == 1:
        return list(model.parameters())
    if hasattr(model, 'shared_parameters'):
        return model.shared_parameters()
    parameters = []
    for name, param in model.named_parameters():
        if 'shared' in name:
            parameters.append(param)
        else:
            if 'specific' not in name and 'OutputBlock' not in name:
                parameters.append(param)
    return parameters


def get_task_specific_parameters(model, n_task=1):
    if n_task == 1:
        return None
    if hasattr(model, 'task_specific_parameters'):
        return model.task_specific_parameters()
    parameters = []
    for name, param in model.named_parameters():
        if 'specific' in name:
            parameters.append(param)
        else:
            if 'OutputBlock' in name:
                parameters.append(param)
    return parameters


def to_numpy(x):
    return x.detach().cpu().numpy()


class EvalAction(argparse.Action):
    def __init__(self, option_strings, dest, nargs=None, **kwargs):
        self._nargs = nargs
        super().__init__(option_strings, dest, nargs=nargs, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        try:
            values = eval(values)
        except:
            try:
                values = eval(values.lower().capitalize())
            except:
                pass
        setattr(namespace, self.dest, values)


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, path, patience=15, verbose=True, delta=0, maximize=False):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
            verbose (bool): If True, prints a message for each validation loss improvement.
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.stop_flag = False
        self.delta = delta
        self.path = path
        self.state_dict = None
        self.best_metric = None
        self.maximize = maximize

    def __call__(self, score, model, metric):
        if self.maximize == 0:
            score = -score

        if self.best_score is None:
            self.save_checkpoint(score, model)
            self.best_score = score
            self.best_metric = metric

        elif score <= self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            self.stop_flag = True if self.counter >= self.patience else False

        elif score > self.best_score + self.delta:
            self.save_checkpoint(score, model)
            self.best_score = score
            self.best_metric = metric
            self.counter = 0
        else:
            assert False

    def save_checkpoint(self, score, model):
        '''
        Saves model when validation loss decrease.
        '''
        if self.verbose:
            if self.maximize:
                last_score = self.best_score if self.best_score is not None else -np.inf
                logging.info(f'Validation score increased ({last_score:.6f} --> {score:.6f}).  Saving model ...')
            else:
                last_score = -self.best_score if self.best_score is not None else np.inf
                logging.info(f'Validation score decreased ({last_score:.6f} --> {-score:.6f}).  Saving model ...')
        torch.save(model, f"{self.path}/model.pt")
        self.state_dict = deepcopy(model.state_dict())


def split_yscaler(scaler, split_dim):
    if isinstance(scaler, MinMaxScaler):
        min_ = scaler.min_
        scale_ = scaler.scale_

        yscaler = MinMaxScaler()
        yscaler.min_ = min_[split_dim:]
        yscaler.scale_ = scale_[split_dim:]

    elif isinstance(scaler, StandardScaler):
        means = scaler.mean_
        stds = scaler.scale_

        yscaler = StandardScaler()
        yscaler.mean_ = means[split_dim:]
        yscaler.scale_ = stds[split_dim:]

    return yscaler
