import argparse
import inspect
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import explained_variance_score, mean_absolute_error, mean_squared_error, median_absolute_error, \
    r2_score
from sklearn.preprocessing import MinMaxScaler

import torch
import torch.nn.functional as F
from AOR import AOR
from GMP import GMPSolver
from utils import EarlyStopping, EvalAction, Scheduler, get_shared_parameters, get_task_specific_parameters, save_pkl, \
    seed_all, split_yscaler, to_numpy, update_dict_multikeys


class MetaSoftSensor:
    def __init__(self, args, model=None, output_path=None, num_task=1, data_scaler=None):
        self.model = model
        # logging.info(f"Model:\n{self.model}")

        self.args = args
        self.output_path = output_path
        self.num_task = num_task

        self.metric_train = {}
        self.metric_eval = {}
        self.metric_test = {}

        self.only_pred = args.only_pred
        self.metric_to_optimize = args.metric_to_optimize
        self.eval_raw = args.eval_raw
        self.data_scaler = data_scaler

    def train(self, x, y, x_valid, y_valid, x_test, y_test, tol=1e-4, **kwargs):
        assert len(x.shape) > 2  # batch, time, dim
        assert len(y.shape) == 2  # batch, dim
        x = x.reshape(len(x), -1)
        x_valid = x_valid.reshape(len(x_valid), -1)
        x_test = x_test.reshape(len(x_test), -1)

        self.model.fit(x, y)
        self.valid(x_valid, y_valid)
        self.test(x_test, y_test)
        self.write()

    def predict(self, x):
        pred = self.model.predict(x)
        return pred

    def valid(self, x, y):
        pred = self.predict(x)
        y = y.reshape(pred.shape)
        if self.eval_raw:
            pred = self.data_scaler.inverse_transform(pred)
            y = self.data_scaler.inverse_transform(y)

        mse = mean_squared_error(y, pred, multioutput='raw_values')
        mae = mean_absolute_error(y, pred, multioutput='raw_values')
        rmse = np.sqrt(mse)
        r2 = r2_score(y, pred, multioutput='raw_values')
        evs = explained_variance_score(y, pred, multioutput='raw_values')
        mdae = median_absolute_error(y, pred, multioutput='raw_values')

        metric_eval_keys = ['mse', 'mae', 'rmse', 'r2', 'evs', 'mdae']
        metric_eval_values = [mse.mean().item(), mae.mean().item(), rmse.mean().item(), r2.mean().item(), evs.mean().item(), mdae.mean().item()]
        task_keys, task_values = [], []
        if self.num_task > 1:
            for i in range(self.num_task):
                task_keys += [k + f"{i}" for k in metric_eval_keys]
                task_values += [mse[i].item(), mae[i].item(), rmse[i].item(), r2[i].item(), evs[i].item(), mdae[i].item()]
        update_dict_multikeys(self.metric_eval, metric_eval_keys + task_keys, metric_eval_values + task_values)
        self.metric_optimize = self.metric_eval[self.metric_to_optimize][-1]

    def test(self, x, y):
        pred = self.predict(x)
        y = y.reshape(pred.shape)
        if self.eval_raw:
            pred = self.data_scaler.inverse_transform(pred)
            y = self.data_scaler.inverse_transform(y)

        if self.only_pred:
            save_pkl(self.output_path+'/test_pred.pkl', pred)
            return

        mse = mean_squared_error(y, pred, multioutput='raw_values')
        mae = mean_absolute_error(y, pred, multioutput='raw_values')
        rmse = np.sqrt(mse)
        r2 = r2_score(y, pred, multioutput='raw_values')
        evs = explained_variance_score(y, pred, multioutput='raw_values')
        mdae = median_absolute_error(y, pred, multioutput='raw_values')

        metric_test_keys = ['mse', 'mae', 'rmse', 'r2', 'evs', 'mdae']
        metric_test_values = [mse.mean().item(), mae.mean().item(), rmse.mean().item(), r2.mean().item(), evs.mean().item(), mdae.mean().item()]
        task_keys, task_values = [], []
        if self.num_task > 1:
            for i in range(self.num_task):
                task_keys += [k + f"{i}" for k in metric_test_keys]
                task_values += [mse[i].item(), mae[i].item(), rmse[i].item(), r2[i].item(), evs[i].item(), mdae[i].item()]
        self.metric_test = dict(zip(metric_test_keys + task_keys, metric_test_values + task_values))
        logging.info(f"Test mse: {self.metric_test['mse']}, mae: {self.metric_test['mae']}, r2: {self.metric_test['r2']}")

    def write(self):
        with open(self.output_path+'/train.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(self.metric_train, f, encoding='utf-8', allow_unicode=True)
        with open(self.output_path+'/eval.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(self.metric_eval, f, encoding='utf-8', allow_unicode=True)
        with open(self.output_path+'/test.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(self.metric_test, f, encoding='utf-8', allow_unicode=True)
        with open(self.output_path+'/config.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(vars(self.args), f, encoding='utf-8', allow_unicode=True)


class SoftSensor(MetaSoftSensor):
    def __init__(self, args, model=None, device='cpu', output_path=None, optimizer=torch.optim.Adam, lr=0.001, l2_reg=0.0, batch_size=1024, num_epoch=100, num_task=1, data_scaler=None, **kwargs):
        super().__init__(args, model=model, output_path=output_path, num_task=num_task, data_scaler=data_scaler)

        self.args = args
        self.optimizer = optimizer
        self.lr = lr
        self.l2_reg = l2_reg
        self.batch_size = batch_size
        self.num_epoch = num_epoch
        self.device = device

        self.patience = args.patience
        self.maximize_metric = args.maximize_metric

        self.solver_type = args.solver
        self.test_best = args.test_best

        self.scheduler_type = args.scheduler
        self.lr_decay = args.lr_decay
        self.min_lr = args.min_lr
        self.step_size = args.step_size

        self.model.to(self.device)

    def train(self, x, y, x_valid, y_valid, x_test, y_test, tol=1e-6, **kwargs):

        solver = GMPSolver(self.args, n_task=self.num_task, device=self.device)
        optimizer = self.optimizer(self.model.parameters(), lr=self.lr, weight_decay=self.l2_reg)
        scheduler = Scheduler(optimizer, scheduler_type=self.scheduler_type, lr_decay=self.lr_decay, min_lr=self.min_lr, step_size=self.step_size, mode=self.maximize_metric)
        earlystop = EarlyStopping(self.output_path, patience=self.patience, delta=tol, maximize=self.maximize_metric)

        time_now = time.time()
        iter_count = 0

        num_batch = len(x) // self.batch_size
        index = np.arange(len(x))
        for epoch in range(self.num_epoch):
            epoch_time = time.time()
            self.model.train()

            np.random.shuffle(index)
            epoch_loss = 0
            epoch_losses = []
            for idx in range(num_batch):
                iter_count += 1

                _index = index[self.batch_size*idx : self.batch_size*(idx+1)]
                _x = torch.tensor(x[_index], device=self.device)
                _y = torch.tensor(y[_index], device=self.device)
                _pred, _ = self.model.forward(_x)

                optimizer.zero_grad()
                _losses = self.cal_loss(_pred, _y)
                epoch_losses.append(to_numpy(_losses))

                param_dict = {
                    "losses": _losses, "shared_parameters": get_shared_parameters(self.model, self.num_task),
                    "task_specific_parameters": get_task_specific_parameters(self.model, self.num_task),
                    "last_shared_parameters": None, "representation": None
                }
                solver_param = {k: v for k, v in param_dict.items() if k in inspect.signature(solver.backward).parameters}
                _loss, _weights = solver.backward(**solver_param)
                optimizer.step()

                epoch_loss += to_numpy(_loss)

                if (idx + 1) % 100 == 0:
                    logging.info(f"\titers: {idx+1}, epoch: {epoch+1} | loss: {_loss.item():.7f}")
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.num_epoch - epoch) * num_batch - idx)
                    logging.info('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

            logging.info(f"Epoch: {epoch+1}, cost time: {time.time() - epoch_time}")

            epoch_losses = np.mean(epoch_losses, axis=0)
            epoch_loss /= num_batch
            logging.info(f'Epoch: {epoch+1}, Loss: {epoch_loss}')

            metric_train_keys = ['loss']
            metric_train_values = [epoch_loss.item()]
            task_keys, task_values = [], []
            if self.num_task > 1:
                task_keys = [f'loss{i}' for i in range(self.num_task)] + [f'w{i}' for i in range(self.num_task)]
                task_values = epoch_losses.tolist() + _weights
            update_dict_multikeys(self.metric_train, metric_train_keys + task_keys, metric_train_values + task_values)

            self.model.eval()
            self.valid(x_valid, y_valid)
            scheduler.step(self.metric_optimize)
            earlystop(self.metric_optimize, self.model, {item: self.metric_eval[item][-1] for item in self.metric_eval})
            if earlystop.stop_flag is True:
                break

        if self.test_best:
            self.model.load_state_dict(earlystop.state_dict)
        self.model.eval()
        self.test(x_test, y_test)
        self.write()
        with open(self.output_path+'/eval_best.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(earlystop.best_metric, f, encoding='utf-8', allow_unicode=True)
        return epoch_loss

    def cal_loss(self, pred, y):
        return F.mse_loss(pred, y, reduction='none').mean(0)

    def predict(self, x):
        pred = []
        batch_size = self.args.batch_size
        num_batch = len(x) // batch_size
        index = np.arange(len(x))
        idx = -1
        for idx in range(num_batch):
            _index = index[batch_size*idx : batch_size*(idx+1)]
            _x = torch.tensor(x[_index], device=self.device)
            _pred, _ = self.model.forward(_x)
            _pred = to_numpy(_pred)
            pred.append(_pred)
        _x = torch.tensor(x[batch_size*(idx+1):], device=self.device)
        _pred, _ = self.model.forward(_x)
        _pred = to_numpy(_pred)
        pred.append(_pred)
        pred = np.concatenate(pred, axis=0)

        return pred

    def infer(self, x_test, y_test):
        self.model.load_state_dict(f"{self.output_path}/model.pt")
        self.model.eval()
        self.test(x_test, y_test)

        with open(self.output_path+'/test.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(self.metric_test, f, encoding='utf-8', allow_unicode=True)
        with open(self.output_path+'/config.yaml', 'w', encoding='utf-8', ) as f:
            yaml.dump(vars(self.args), f, encoding='utf-8', allow_unicode=True)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='PyTorch for GMAR implementation')
    parser.add_argument('--data', type=str, default='SRU')
    parser.add_argument('--data_path', type=str, default='SRU_data.txt')
    parser.add_argument('--root_path', type=str, default='output')
    parser.add_argument('--sub_dir', type=str, default='')
    parser.add_argument('--task', type=str, default='moe')
    parser.add_argument('--model', type=str, default='aor')
    parser.add_argument('--only_pred', default=False, action=EvalAction)
    parser.add_argument('--eval_raw', default=False, action=EvalAction)
    parser.add_argument('--infer', default=False, action=EvalAction)
    parser.add_argument('--test_best', default=True, action=EvalAction)
    parser.add_argument('--rerun', default=False, action='store_true')

    parser.add_argument('--shift', type=int, default=12)
    parser.add_argument('--window', type=int, default=12, help='window size')
    parser.add_argument('--n_head', type=int, default=4, help='number of heads')
    parser.add_argument('--hidden_dim', type=int, default=128, help='default=128')
    parser.add_argument('--lambda_r', type=float, default=1.0)
    parser.add_argument('--round', type=int, default=2)

    parser.add_argument('--clip', type=float, default=10., help='gradient clipping')
    parser.add_argument('--num_epoch', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0, help='(0 = no dropout)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--l2_reg', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--maximize_metric', type=int, default=0)
    parser.add_argument('--metric_to_optimize', type=str, default='mse')

    parser.add_argument('--scheduler', type=str, default=None)
    parser.add_argument('--lr_decay', type=float, default=0.5)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--step_size', type=int, default=10)

    # for GMP solver
    parser.add_argument('--solver', type=str, default='gmp')
    parser.add_argument('--loss_scale', default=None, action=EvalAction)
    parser.add_argument("--grad_reduction", default="mean", type=str)

    # for AOR
    parser.add_argument("--n_exp", default=4, type=int)
    parser.add_argument("--n_exp_shared", default=4, type=int)
    parser.add_argument("--layerE", default=3, type=int)
    parser.add_argument("--layerT", default=1, type=int)
    parser.add_argument("--exp_type", default="mlp", type=str)
    parser.add_argument("--gate_type", default="softmax", type=str)

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S',)
    seed_all(args.seed)

    data_filepath = f"data/{args.data}/{args.data_path}"
    if args.data == 'EPP':
        raise NotImplementedError("EPP dataset is not available now!")

    elif args.data == 'SRU':
        dataset = pd.read_csv(data_filepath, header=None, skiprows=3, sep='  ', engine='python')
        dataset.columns = ['u1', 'u2', 'u3', 'u4', 'u5', 'y1', 'y2']

        x_dim = 5
        y_dim = 2
        shift = args.shift

        if shift > 0:
            x, y = dataset.iloc[:, :x_dim], dataset.iloc[:, x_dim:]
            y_shifted = y.shift(shift)
            x = pd.concat([x, y_shifted], axis=1)
            dataset = pd.concat([x, y], axis=1)
            dataset = dataset.iloc[shift:]
            x_dim = x_dim + y_dim

        dataset = dataset.to_numpy().astype(np.float32)

        data_train, data_valid, data_test = dataset[:int(len(dataset)*0.6)], dataset[int(len(dataset)*0.6) : int(len(dataset)*0.8)], dataset[int(len(dataset)*0.8):]
        data_scaler = MinMaxScaler()
        data_scaler.fit(data_train)
        data_train = np.lib.stride_tricks.sliding_window_view(data_scaler.transform(data_train), window_shape=(args.window), axis=0).transpose((0, 2, 1))
        data_valid = np.lib.stride_tricks.sliding_window_view(data_scaler.transform(data_valid), window_shape=(args.window), axis=0).transpose((0, 2, 1))
        data_test  = np.lib.stride_tricks.sliding_window_view(data_scaler.transform(data_test), window_shape=(args.window), axis=0).transpose((0, 2, 1))

        x_train, x_valid, x_test = data_train[:, :, :x_dim], data_valid[:, :, :x_dim], data_test[:, :, :x_dim]
        y_train, y_valid, y_test = data_train[:, -1, x_dim:], data_valid[:, -1, x_dim:], data_test[:, -1, x_dim:]

    print(x_train.shape, y_train.shape, x_valid.shape, y_valid.shape, x_test.shape, y_test.shape)

    args.x_dim = x_train.shape[-1]
    args.y_dim = y_train.shape[-1]

    output_path = f"{args.root_path}/{args.data}_{args.model}_{args.seed}_{args.task}"
    if args.task == 'uvss':
        output_path = f"{output_path}_{args.var_idx}"

    if args.sub_dir:
        output_path += f'/{args.sub_dir}'
    os.makedirs(output_path, exist_ok=True)

    yscaler = split_yscaler(data_scaler, split_dim=-y_dim)
    save_pkl(f"{output_path}/yscaler.pkl", yscaler)

    if args.model == 'aor':
        args.gate_type = 'softmax'
        model = AOR(args, x_dim=x_train.shape[-1], y_dim=y_train.shape[-1], task=args.task, hidden=args.hidden_dim)
        trainer = SoftSensor(args, model, device=torch.device(args.device), output_path=output_path, optimizer=torch.optim.Adam, lr=args.lr, l2_reg=args.l2_reg, batch_size=args.batch_size, num_epoch=args.num_epoch, num_task=y_train.shape[-1], data_scaler=yscaler)
    else:
        assert NotImplementedError

    if args.infer:
        trainer.infer(x_test, y_test)
    else:
        if not args.rerun and os.path.exists(output_path) and \
            os.path.exists(os.path.join(output_path, "test.yaml")):
            print(f"Setting {output_path} already run, skip")
            sys.exit()

        trainer.train(x_train, y_train, x_valid, y_valid, x_test, y_test)
