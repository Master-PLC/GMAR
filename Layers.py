import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):

    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, mask=None):

        attn = torch.bmm(q, k.transpose(1, 2))
        attn = attn / self.temperature
        if mask is not None:
            attn = attn.masked_fill(mask, -np.inf)
        attn = self.softmax(attn)
        attn = self.dropout(attn)
        output = torch.bmm(attn, v)

        return output, attn


class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, n_head, d_model, d_hidden, dropout=0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_hidden // n_head
        self.w_qs = nn.Linear(d_model, d_hidden)
        self.w_ks = nn.Linear(d_model, d_hidden)
        self.w_vs = nn.Linear(d_model, d_hidden)
        nn.init.normal_(self.w_qs.weight, mean=0, std=np.sqrt(2.0 / (d_model + self.d_k)))
        nn.init.normal_(self.w_ks.weight, mean=0, std=np.sqrt(2.0 / (d_model + self.d_k)))
        nn.init.normal_(self.w_vs.weight, mean=0, std=np.sqrt(2.0 / (d_model + self.d_k)))

        self.attention = ScaledDotProductAttention(temperature=np.power(self.d_k, 0.2))
        self.layer_norm = nn.LayerNorm(d_hidden)
        if d_model != d_hidden:
            self.res = nn.Linear(d_model, d_hidden)
        else:
            self.res = nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        d_k, n_head = self.d_k, self.n_head

        bs, seq_len, _ = x.size()
        residual = self.res(x)

        q = self.w_qs(x).view(bs, seq_len, n_head, d_k)
        k = self.w_ks(x).view(bs, seq_len, n_head, d_k)
        v = self.w_vs(x).view(bs, seq_len, n_head, d_k)

        q = q.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)  # (n*b) x lq x dk
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)  # (n*b) x lk x dk
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)  # (n*b) x lv x dv

        output, attn = self.attention(q, k, v, mask=mask)
        output = output.view(n_head, bs, seq_len, d_k)
        output = output.permute(1, 2, 0, 3).contiguous().view(bs, seq_len, -1) # b x lq x (n*dk)
        output = self.dropout(output)
        output = self.layer_norm(output + residual)

        return output, attn


class FFNBlock(nn.Module):
    ''' A two-feed-forward-layer module '''

    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)  # position-wise
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)  # position-wise
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        output = x.transpose(1, 2)  # b x din x lq
        output = self.dropout(F.relu(self.w_1(output)))
        output = self.dropout(self.w_2(output).transpose(1, 2))
        # output = self.w_2(F.relu(self.w_1(output)))
        # output = output.transpose(1, 2)
        # output = self.dropout(output)
        output = self.layer_norm(output + residual)
        return output


class OutputBlock(nn.Module):

    def __init__(self, d_model, d_out=1, task='moe', n_layer=1, dropout=0.):
        super().__init__()
        self.task = task
        self.d_out = d_out

        if task == 'uvss':
            self.mlp = nn.Linear(d_model, 1)

        elif task == 'mvss':
            self.mlp = nn.Linear(d_model, d_out)

        elif task == 'moe':
            self.mlp = nn.ModuleList([Tower(d_model, 1, n_layer) for _ in range(d_out)])

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        if self.task in ['uvss', 'mvss']:
            output = x[:, -1, :] if x.ndim == 3 else x
            output = self.dropout(output)
            output = self.mlp(output)

        elif self.task in ['moe']:
            output = list(map(
                lambda mlp, _x: mlp(self.dropout(_x[:, -1, :] if _x.ndim == 3 else _x)), 
                self.mlp, x
            ))
            output = torch.concat(output, dim=1)

        return output


class MLPLayer(nn.Module):
    def __init__(self, d_model, d_hidden, activation=F.relu):
        super().__init__()
        self.linear = nn.Linear(d_model, d_hidden)
        self.activation = activation

    def forward(self, input):
        output = self.linear(input)
        if self.activation is not None:
            output = self.activation(output)

        return output


class MLPBlock(nn.Module):
    def __init__(self, d_model, d_hidden, n_layer, activation=F.relu, **kwargs):
        super().__init__()
        layers = []
        for l in range(n_layer):
            d_m = d_model if l == 0 else d_hidden
            _activation = activation if l < n_layer - 1 else None
            layers.append(MLPLayer(d_m, d_hidden, _activation))
        self.MLP = nn.ModuleList(layers)

    def forward(self, input):
        output = input
        for mlp in self.MLP:
            output = mlp(output)
        return output


class Transpose(nn.Module):
    def __init__(self, dim0, dim1):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x):
        return x.transpose(self.dim0, self.dim1)


class ReduceRNNOutput(nn.Module):
    def forward(self, x):
        return x[0]


class TransFormerBlock(nn.Module):
    def __init__(self, x_dim, hidden, n_layer, n_head, dropout=0.):

        super().__init__()

        self.round = n_layer
        self.TA = nn.ModuleList([MultiHeadAttentionBlock(n_head, hidden, hidden, dropout=dropout) for i in range(n_layer)])
        self.ffn = nn.ModuleList([FFNBlock(hidden, hidden, dropout=dropout) for i in range(n_layer)])
        if x_dim != hidden:
            self.mlp1 = nn.Linear(x_dim, hidden)
        else:
            self.mlp1 = nn.Identity()

    def forward(self, input):

        output = self.mlp1(input)
        for round in range(self.round):
            output, _ = self.TA[round](output, mask=None)
            output = self.ffn[round](output)

        return output, output


class Experts(nn.Module):

    def __init__(self, args, x_dim, hidden, n_layer, n_exp, seq_len=None, exp_type='mlp'):
        super().__init__()

        self.args = args
        self.n_exp = n_exp

        if exp_type == 'mlp':
            experts = [MLPBlock(x_dim, hidden, n_layer) for _ in range(n_exp)]
        elif exp_type == 'lstm':
            experts = [
                nn.Sequential(
                    nn.LSTM(x_dim, hidden, n_layer, bidirectional=False, batch_first=True),
                    ReduceRNNOutput()
                ) for _ in range(n_exp)
            ]
        elif exp_type == 'conv1d':
            experts = [
                nn.Sequential(
                    *([Transpose(1, 2), nn.Conv1d(x_dim, hidden, 1)] + \
                      [nn.Conv1d(hidden, hidden, 1) for _ in range(n_layer - 1)] + \
                      [Transpose(1, 2)])
                ) for _ in range(n_exp)
            ]
        elif exp_type == 'transformer':
            experts = [TransFormerBlock(x_dim, hidden, n_layer, n_head=args.n_head, dropout=args.dropout) for _ in range(n_exp)]
        else:
            raise NotImplementedError
        self.experts = nn.ModuleList(experts)

    def forward(self, x):
        if isinstance(x, list):
            expert_tensors = list(map(lambda exp, input: exp(input), self.experts, x))
        else:
            expert_tensors = list(map(lambda exp: exp(x), self.experts))

        if isinstance(expert_tensors[0], tuple):
            expert_tensors = [exp[0] for exp in expert_tensors]

        expert_tensors = torch.stack(expert_tensors, dim=0)  # (n_exp, batch_size, *, hidden)
        return expert_tensors


class SoftmaxGate(nn.Module):
    def __init__(self, x_dim, n_exp, seq_len=None):
        super().__init__()

        # self.gate = nn.Linear(x_dim, n_exp)
        self.gate_w = nn.Parameter(torch.randn(n_exp, x_dim))
        self.gate_b = nn.Parameter(torch.randn(n_exp))

    def forward(self, x):
        # scores = self.gate(x)
        scores = torch.einsum('ex,btx->bte', self.gate_w, x) + self.gate_b
        gate_out = F.softmax(scores, dim=-1)
        return gate_out


class Gates(nn.Module):

    def __init__(self, args, x_dim, n_exp, n_gate, seq_len=None, gate_type='softmax'):
        super().__init__()
        self.n_gate = n_gate
        self.gate_type = gate_type

        if gate_type == 'softmax':
            gates = [SoftmaxGate(x_dim, n_exp, seq_len) for _ in range(n_gate)]
        else:
            raise NotImplementedError

        self.gates = nn.ModuleList(gates)

    def forward(self, x, expert_tensors):
        if isinstance(x, list):
            if isinstance(expert_tensors, list):
                gate_out = list(map(
                    lambda gate, input, expert_tensor: torch.einsum('bse,ebsd->bsd', gate(input), expert_tensor), 
                    self.gates, x, expert_tensors
                ))  # [(batch_size, *, n_exp) * n_task]
            else:
                gate_out = list(map(
                    lambda gate, input: torch.einsum('bse,ebsd->bsd', gate(input), expert_tensors), 
                    self.gates, x
                ))
        else:
            if isinstance(expert_tensors, list):
                gate_out = list(map(
                    lambda gate, expert_tensor: torch.einsum('bse,ebsd->bsd', gate(x), expert_tensor), 
                    self.gates, expert_tensors
                ))
            else:
                gate_out = list(map(
                    lambda gate: torch.einsum('bse,ebsd->bsd', gate(x), expert_tensors), 
                    self.gates
                ))
        return gate_out


class Tower(nn.Module):
    def __init__(self, hidden, y_dim, n_layer=1, activation=F.relu):
        super().__init__()

        layers = []
        for l in range(n_layer):
            d_h = hidden if l < n_layer - 1 else y_dim
            _activation = activation if l < n_layer - 1 else None
            layers.append(MLPLayer(hidden, d_h, _activation))
        self.Tower = nn.ModuleList(layers)

    def forward(self, x):
        output = x
        for mlp in self.Tower:
            output = mlp(output)
        return output
