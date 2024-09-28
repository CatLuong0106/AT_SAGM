import torch
import torchvision
import torchvision.transforms as transforms
import tarfile
import os
import pickle
import h5py
import json
import glob
from pathlib import Path
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import CIFAR10


class CIFAR10_DataLoader(): 
    def __init__(self,
                 root: str = '/app/data', 
                 batch_size: int = 4, 
                 transform: bool = True, 
                 download: bool = True,
                 num_workers = 1) -> None: 
        self.root = root
        self.batch_size = batch_size
        self.transform = transform 
        self.download = download
        self.num_workers = num_workers
        self.val_split = 0.2

    def loader(self) -> (torch.utils.data.DataLoader, torch.utils.data.DataLoader): 
        if self.transform: 
            transform = transforms.Compose([transforms.ToTensor(),
                                            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        else: 
            transform = None
            
        trainset = CIFAR10(root=self.root, train=True, download=self.download, transform=transform)
        
        train_size = int((1 - self.val_split) * len(trainset))
        val_size = len(trainset) - train_size
        trainset, valset = random_split(trainset, [train_size, val_size])
        
        testset = CIFAR10(root=self.root, train=False, download=self.download, transform=transform)
        
        trainloader = DataLoader(trainset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, pin_memory=True)
        testloader = DataLoader(testset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)
        valloader = DataLoader(valset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)
        
        return trainloader, testloader, valloader

test = True

def main(): 
    if test: 
        cifar_10 = CIFAR10_DataLoader(root = '/app/data', download = False)
        trainloader, testloader, valloader = cifar_10.loader()
        for batch in trainloader: 
            image, label = batch
            print("Image: ", image)
            print("Label: ", label)
        
if __name__ == "__main__": 
    main()
    


    
        
        
    
    
            
    
