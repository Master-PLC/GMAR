import random
from copy import deepcopy

import torch


class GMPSolver(object):
    def __init__(self, args, n_task: int, device: torch.device):
        super().__init__()

        self.args = args
        self.n_task = n_task
        self.device = device

        scale = args.loss_scale
        if scale is None:
            self.scale = torch.ones(n_task, device=device) / n_task
        else:
            assert len(scale) == n_task
            self.scale = torch.tensor(scale, device=device)
            self.scale /= self.scale.sum()

        self.grad_reduction = args.grad_reduction
        assert self.grad_reduction in ["mean", "sum"]

    def get_weighted_loss(
        self, losses, shared_parameters=None, task_specific_parameters=None, **kwargs,
    ):
        # shared part
        if isinstance(shared_parameters, torch.Tensor):
            shared_parameters = [shared_parameters]

        if len(shared_parameters) > 0:
            shared_grads = [
                torch.autograd.grad(loss, shared_parameters, retain_graph=True) for loss in losses
            ]
            manipulated_grads = self.projection(shared_grads)
            for p, g in zip(shared_parameters, manipulated_grads):
                p.grad = g

        loss = (losses * self.scale).sum()
        # task specific part
        if task_specific_parameters is not None and len(task_specific_parameters) > 0:
            if isinstance(task_specific_parameters, torch.Tensor):
                task_specific_parameters = [task_specific_parameters]

            task_specific_grads = torch.autograd.grad(loss, task_specific_parameters)
            for p, g in zip(task_specific_parameters, task_specific_grads):
                p.grad = g
        return loss, self.scale.tolist()

    def projection(self, grads):
        pc_grad = deepcopy(grads)
        for i, g_i in enumerate(pc_grad):
            order = [j for j in range(len(grads)) if j != i]
            random.shuffle(order)
            for j in order:
                g_j = grads[j]
                g_i_g_j = sum([
                    torch.dot(grad_i.flatten(), grad_j.flatten()) for grad_i, grad_j in zip(g_i, g_j)
                ])
                if g_i_g_j < 0:
                    g_j_norm_square = (
                        torch.norm(torch.cat([torch.flatten(g) for g in g_j])) ** 2
                    )
                    for grad_i, grad_j in zip(g_i, g_j):
                        grad_i -= g_i_g_j * grad_j / g_j_norm_square

        manipulated_grad = [sum(g) for g in zip(*pc_grad)]
        if self.grad_reduction == "mean":
            manipulated_grad = [g / self.n_task for g in manipulated_grad]

        return manipulated_grad

    def backward(
        self, losses, shared_parameters=None, task_specific_parameters=None, **kwargs,
    ):
        loss, scale = self.get_weighted_loss(losses, shared_parameters, task_specific_parameters)
        return loss, scale
