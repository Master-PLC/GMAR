import torch
import torch.nn as nn

from Layers import OutputBlock, Experts, Gates


class AORLayer(nn.Module):

    def __init__(
        self, args, x_dim, hidden, n_exp_layer, n_exp, n_exp_shared, n_task, seq_len, exp_type='mlp', 
        gate_type='softmax', is_end=False
    ):
        super().__init__()

        self.x_dim = x_dim
        self.n_exp = n_exp
        self.n_exp_shared = n_exp_shared
        self.is_end = is_end
        self.lambda_r = args.lambda_r

        self.experts_task_specific = nn.ModuleList([
            Experts(args, x_dim, hidden, n_exp_layer, n_exp, seq_len=seq_len, exp_type=exp_type) for _ in range(n_task)
        ])
        self.experts_shared = Experts(
            args, x_dim, hidden, n_exp_layer, n_exp_shared, seq_len=seq_len, exp_type=exp_type
        )

        self.gate_all_task_specific = Gates(args, x_dim, n_exp * n_task + n_exp_shared, n_gate=n_task, seq_len=seq_len, gate_type=gate_type)

        self.gate_native_task_specific = nn.ModuleList([
            nn.Linear(n_exp, 1, bias=False) for _ in range(n_task)
        ])
        if not is_end:
            self.gate_all_shared = Gates(args, x_dim, n_task * n_exp + n_exp_shared, n_gate=1, seq_len=seq_len, gate_type=gate_type)
            self.gate_native_shared = nn.Linear(n_exp_shared, 1, bias=False)

    def forward(self, x):
        if isinstance(x, list):
            # experts task specific
            expert_tensors_task_specific = [experts(input) for experts, input in zip(self.experts_task_specific, x[:-1])]  # [(n_exp, batch_size, *, hidden) * n_task]
            # experts shared
            expert_tensors_shared = self.experts_shared(x[-1])  # (n_exp_shared, batch_size, *, hidden)
        else:
            # experts task specific
            expert_tensors_task_specific = [experts(x) for experts in self.experts_task_specific]  # [(n_exp, batch_size, *, hidden) * n_task]
            # experts shared
            expert_tensors_shared = self.experts_shared(x)  # (n_exp_shared, batch_size, *, hidden)

        all_expert_tensors = torch.cat([*expert_tensors_task_specific, expert_tensors_shared], dim=0)  # (n_task * n_exp + n_exp_shared, batch_size, *, hidden)

        residual = self.gate_all_task_specific(x[:-1] if isinstance(x, list) else x, all_expert_tensors)

        output = [
            gnt(input.permute(1, 2, 3, 0)).squeeze(-1) 
            for gnt, input in zip(self.gate_native_task_specific, expert_tensors_task_specific)
        ]
        output = [out + self.lambda_r * res for out, res in zip(output, residual)]

        if not self.is_end:
            input_shared = x[-1] if isinstance(x, list) else x
            residual_shared = self.gate_all_shared(input_shared, all_expert_tensors)[0]
            output_shared = self.gate_native_shared(expert_tensors_shared.permute(1, 2, 3, 0)).squeeze(-1)
            output.append(output_shared + self.lambda_r * residual_shared)

        return output


class AOR(nn.Module):
    def __init__(self, args, x_dim, y_dim, task, hidden):
        super().__init__()

        self.args = args
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.seq_len = args.window
        self.exp_type = args.exp_type
        self.gate_type = args.gate_type
        self.n_task = y_dim

        self.exp_hidden = hidden
        self.n_exp = args.n_exp
        self.n_exp_shared = args.n_exp_shared
        self.n_exp_layer = args.layerE
        self.n_layer = args.round

        self.n_tower_layer = args.layerT

        layer_args = {
            "hidden": self.exp_hidden, "n_exp_layer": self.n_exp_layer, "n_exp": self.n_exp, 
            "n_exp_shared": self.n_exp_shared, "n_task": self.n_task, "seq_len": self.seq_len, 
            "exp_type": self.exp_type, "gate_type": self.gate_type
        }
        AOR = []
        for round in range(self.n_layer):
            layer_args["x_dim"] = x_dim if round == 0 else self.exp_hidden
            AOR.append(AORLayer(args, **layer_args, is_end=(round == self.n_layer - 1)))
        self.AOR = nn.ModuleList(AOR)

        self.OutputBlock = OutputBlock(self.exp_hidden, self.y_dim, task, self.n_tower_layer)

    def forward(self, x):
        output = x
        # representation task specific
        for aor in self.AOR:
            output = aor(output)  # [(batch_size, *, hidden) * n_task]
        output = self.OutputBlock(output)
        return output, None

    def shared_parameters(self):
        parameters = []
        for name, param in self.AOR.named_parameters():
            if 'shared' in name:
                parameters.append(param)
        return parameters

    def task_specific_parameters(self):
        parameters = []
        for name, param in self.AOR.named_parameters():
            if 'task_specific' in name:
                parameters.append(param)
        parameters += list(self.OutputBlock.parameters())
        return parameters
