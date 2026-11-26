import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        torch.no_grad()
        stats_list = []
        
        for layer in model.children():
            x = layer(x)

            if isinstance(layer, nn.Linear): # don't compute stats on relu layers
                mean = round(torch.mean(x).item(), 4) # .item() to get float from tensor
                std = round(torch.std(x).item(), 4)
                dead_fraction = round((x <= 0).all(dim=0).float().mean().item(), 4)
                # (x <= 0) is boolean tensor
                # .all on dim=0 is true if neuron is <= 0 for all samples
                # .float().mean() fraction of neurons that are dead

                stats = {
                    'mean':mean,
                    'std':std,
                    'dead_fraction':dead_fraction}
                
                stats_list.append(stats)
        
        return stats_list


    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        
        criterion = nn.MSELoss()
        output = model(x)
        loss = criterion(output, y)

        model.zero_grad()
        loss.backward()

        stats_list = []
        
        for layer in model.children():
            if isinstance(layer, nn.Linear):
                grads = layer.weight.grad
                mean = round(torch.mean(grads).item(), 4)
                std = round(torch.std(grads).item(), 4)
                norm = round(torch.norm(grads).item(), 4)

                stats = {
                    'mean':mean,
                    'std':std,
                    'norm':norm}
                
                stats_list.append(stats)
        
        return stats_list

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        for i in range(len(activation_stats)):
            if activation_stats[i]['dead_fraction'] > 0.5:
                return 'dead_neurons'
            elif gradient_stats[i]['norm'] > 1000:
                return 'exploding_gradients'
            elif gradient_stats[i]['norm'] < 1e-5:
                return 'vanishing_gradients'
            elif activation_stats[i]['std'] < 0.1:
                return 'vanishing_gradients'
            elif activation_stats[i]['std'] > 10.0:
                return 'exploding_gradients'
        
        return 'healthy'
            
