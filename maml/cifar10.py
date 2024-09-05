import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from collections import namedtuple
# import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from torchvision.utils import make_grid
from torch.utils.data.dataloader import DataLoader
from torch.utils.data import random_split
from maml.model import ModelConvCIFARFS

Benchmark = namedtuple('Benchmark', 'meta_train_dataset meta_val_dataset '
                                    'meta_test_dataset model loss_function')


def get_benchmark_by_name(name,
                          folder,
                          num_ways,
                          hidden_size=None):
    if name == "cifar10":
        folder = "/mnt"
        transform = transforms.Compose(
            [transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        dataset = torchvision.datasets.CIFAR10(root=folder, train=True,
                                                download=False, transform=transform)

        # trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
        #                                         shuffle=True, num_workers=2)

        test_ds = torchvision.datasets.CIFAR10(root=folder, train=False,
                                            download=False, transform=transform)

        # testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
        #                                         shuffle=False, num_workers=2)

        classes = ('plane', 'car', 'bird', 'cat',
                'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        print(f"The dataset classes are: {dataset.classes}")
        
        class_count = {}
        for _, index in dataset:
            label = classes[index]
            if label not in class_count:
                class_count[label] = 0
            class_count[label] += 1
        print(f"Class counts: {class_count}")

        torch.manual_seed(43)
        val_size = 5000
        train_size = len(dataset) - val_size

        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        print(f"Train dataset size: {len(train_ds)}", f"Validation dataset size: {len(val_ds)}")

        model = ModelConvCIFARFS(num_ways, hidden_size=hidden_size)
        loss_function = F.cross_entropy
    else:
        raise NotImplementedError('Unknown dataset `{0}`.'.format(name))
    
    return  Benchmark(meta_train_dataset=train_ds,
                     meta_val_dataset=val_ds,
                     meta_test_dataset=test_ds,
                     model=model,
                     loss_function=loss_function)

if __name__ == "__main__": 
    pass