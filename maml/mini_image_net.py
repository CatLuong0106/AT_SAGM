import os
import pandas as pd
import pickle
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# FIND FILES HERE: https://drive.google.com/drive/folders/137M9jEv8nw0agovbUiEN_fPl_waJ2jIj
class MiniImageNetDataset(Dataset):
    def __init__(self, csv_file, data_dir, transform=None, pkl_file=None):
        """
        Args:
            csv_file (string): Path to the CSV file with image filenames and labels.
            data_dir (string): Root directory containing the subdirectories with images.
            transform (callable, optional): Transform to be applied to each image.
            pkl_file (string, optional): Path to a .pkl file, if any, containing additional metadata (e.g., label mappings).
        """
        self.data_dir = data_dir
        self.data_info = pd.read_csv(csv_file)
        self.transform = transform

        # if .pkl file (aka not tar files), load it to retrieve additional metadata (e.g., label mapping)
        if pkl_file is not None:
            with open(pkl_file, 'rb') as f:
                self.pkl_data = pickle.load(f)
        else:
            self.pkl_data = None

    def __len__(self):
        return len(self.data_info)

    def __getitem__(self, idx):
        # image filename and label filename
        img_name = self.data_info.iloc[idx, 0]
        label = int(self.data_info.iloc[idx, 1])

        img_path = os.path.join(self.data_dir, img_name + '.jpg')

        image = Image.open(img_path).convert('RGB')

        # below 2 sections i'm not sure i need yet
        if self.transform:
            image = self.transform(image)

        if self.pkl_data is not None and 'label_mapping' in self.pkl_data:
            label = self.pkl_data['label_mapping'][label]

        return image, label


# def get_miniimagenet_dataloader(data_folder, split='train', batch_size=32, num_workers=4, pin_memory=True, pkl_file=None):
#     """
#     args:
#         data_folder (string): Path to the folder where train/val/test folders are located.
#         split (string): Specify whether to load 'train', 'val', or 'test' set.
#         batch_size (int): Number of samples per batch.
#         num_workers (int): Number of subprocesses for data loading.
#         pin_memory (bool): Whether to use pin memory for faster data transfer to GPU.
#         pkl_file (string, optional): Path to the .pkl file for label mapping or metadata (if available).

#     returns:
#         DataLoader: PyTorch DataLoader for the Mini-ImageNet dataset.
#     """
#     # path to the csv file and the folder with images
#     csv_file = os.path.join(data_folder, f'{split}.csv')
#     img_dir = os.path.join(data_folder, f'{split}')
    
#     # define transformations for the dataset (to be finalized)
    # transform = transforms.Compose([
    #     transforms.Resize((84, 84)),  # MIN images are 84x84
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # avg RGB of imagenet, std RGB of dataset
    # ])

#     dataset = MiniImageNetDataset(csv_file=csv_file, data_dir=img_dir, transform=transform, pkl_file=pkl_file)
#     dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True if split == 'train' else False,
#                             num_workers=num_workers, pin_memory=pin_memory)

#     return dataloader