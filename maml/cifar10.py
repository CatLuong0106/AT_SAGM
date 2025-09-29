import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from collections import namedtuple
# import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10, Omniglot
from torchvision.utils import make_grid
from torch.utils.data.dataloader import DataLoader
from torch.utils.data import random_split
from maml.model import ModelConvCIFARFS, ModelConvOmniglot, ModelConvMiniImagenet
#from torchmeta.datasets import Omniglot, MiniImagenet, CIFARFS
import torchmeta
from torch.utils.data import RandomSampler
import random
from torch.utils.data import Subset
from datasets import load_dataset

def tuple_collate_fn(batch):
    #images = torch.stack([item[0] for item in batch])
    images = [torch.tensor(item[0]) if not isinstance(item[0], torch.Tensor) else item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return (images, labels)

Benchmark = namedtuple('Benchmark', 'meta_train_dataset meta_val_dataset '
                                    'meta_test_dataset model loss_function')


def debug_dataset(dataset, num_samples=5):
    print("=== Dataset Debug ===")
    for i in range(min(num_samples, len(dataset))):
        item = dataset[i]
        print(f"Sample {i}:")
        print(f"  Label: {item['label']}, Type: {type(item['label'])}")
        print(f"  Image type: {type(item['image'])}")
        if hasattr(item['image'], 'shape'):
            print(f"  Image shape: {item['image'].shape}")
        print()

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
                                                download=True, transform=transform)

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

        print("load: ",type(train_ds[0][0]))

        model = ModelConvCIFARFS(num_ways, hidden_size=hidden_size)
        loss_function = F.cross_entropy

    elif name == "omniglot":
        folder = "/mnt"
        transform = transforms.Compose(
            [transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        dataset = torchvision.datasets.Omniglot(root = folder, 
                                                background=True,
                                                transform=transform, 
                                                download=True)

        test_ds = torchvision.datasets.Omniglot(root=folder, 
                                                background=False,
                                                download=True, 
                                                transform=transform)

        torch.manual_seed(43)
        val_size = 5000
        train_size = len(dataset) - val_size

        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        print(f"Train dataset size: {len(train_ds)}", f"Validation dataset size: {len(val_ds)}")

        print("load: ",type(train_ds[0][0]))

        model = ModelConvOmniglot(64, hidden_size=hidden_size)
        loss_function = F.cross_entropy
    elif name == "miniimagenet":
        folder = "/mnt"
        transform = transforms.Compose(
            [transforms.Resize((224, 224)), 
             transforms.ToTensor(),
             transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        
        # def apply_transform(data):
        #     data['image'] = transform(data['image'])
        #     return data
        def apply_transform(data):
            image = data['image']
            #print(f"Image mode: {data['image'].mode}")
            #print(f"Image size: {data['image'].size}")
            if image.mode != 'RGB':
                image = image.convert('RGB')
            transformed_image = transform(image)
            print(type(transformed_image), transformed_image.shape)
            return {
                'image': transformed_image,
                'label': data['label']
            }
        
        class TupleWrapper:
            def __init__(self, hf_dataset):
                self.dataset = hf_dataset
            
            def __len__(self):
                return len(self.dataset)
            
            def __getitem__(self, idx):
                item = self.dataset[idx]
                return (item['image'], item['label'])

        train_ds = load_dataset("timm/mini-imagenet", split = "train")
        test_ds = load_dataset("timm/mini-imagenet", split = "test")
        val_ds = load_dataset("timm/mini-imagenet", split = "validation")

        print("load: ",type(train_ds[0]['image']))

        train_ds = train_ds.map(apply_transform)
        test_ds = test_ds.map(apply_transform)
        val_ds = val_ds.map(apply_transform)
        print("map: ",type(test_ds[0]['image']))

        train_ds = TupleWrapper(train_ds)
        test_ds = TupleWrapper(test_ds)
        val_ds = TupleWrapper(val_ds)
        print("wrap: ",type(test_ds[0][0]))

        torch.manual_seed(43)
        # val_size = 5000
        # train_size = len(dataset) - val_size

        # train_ds, val_ds = random_split(dataset, [train_size, val_size])
        print(f"Train dataset size: {len(train_ds)}", f"Validation dataset size: {len(val_ds)}")

        model = ModelConvMiniImagenet(64, hidden_size=hidden_size)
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