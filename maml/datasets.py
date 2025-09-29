import torch.nn.functional as F
import torchvision 
from collections import namedtuple
from torchmeta.datasets import Omniglot, MiniImagenet, CIFARFS
from torchmeta.toy import Sinusoid
from torchmeta.transforms import ClassSplitter, Categorical, Rotation
from torchvision.transforms import ToTensor, Resize, Compose, Normalize

from maml.model import ModelConvOmniglot, ModelConvMiniImagenet, ModelMLPSinusoid, ModelConvCIFARFS
from maml.models import MiniImagenetClassDataset, OmniglotClassDataset, MiniImagenetDataset, OmniglotDataset, MiniImagenet, Omniglot
from maml.utils import ToTensor1D

Benchmark = namedtuple('Benchmark', 'meta_train_dataset meta_val_dataset '
                                    'meta_test_dataset model loss_function')

def get_benchmark_by_name(name,
                          folder,
                          num_ways,
                          num_shots,
                          num_shots_test,
                          hidden_size=None):
    # dataset_transform = ClassSplitter(shuffle=True,
    #                                   num_train_per_class=num_shots,
    #                                   num_test_per_class=num_shots_test)
    # if name == 'sinusoid':
    #     transform = ToTensor1D()

    #     meta_train_dataset = Sinusoid(num_shots + num_shots_test,
    #                                   num_tasks=1000000,
    #                                   transform=transform,
    #                                   target_transform=transform,
    #                                   dataset_transform=dataset_transform)
    #     meta_val_dataset = Sinusoid(num_shots + num_shots_test,
    #                                 num_tasks=1000000,
    #                                 transform=transform,
    #                                 target_transform=transform,
    #                                 dataset_transform=dataset_transform)
    #     meta_test_dataset = Sinusoid(num_shots + num_shots_test,
    #                                  num_tasks=1000000,
    #                                  transform=transform,
    #                                  target_transform=transform,
    #                                  dataset_transform=dataset_transform)

    #     model = ModelMLPSinusoid(hidden_sizes=[40, 40])
    #     loss_function = F.mse_loss

    if name == "cifar10_obs": 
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
    
    if name == 'omniglot':
        class_augmentations = [Rotation([90, 180, 270])]
        transform = Compose([Resize(28), ToTensor()])

        meta_train_dataset = Omniglot(folder,
                                      num_classes_per_task=num_ways,
                                      meta_train=True, 
                                      transform=transform,
                                      target_transform=Categorical(num_ways),
                                      class_augmentations=class_augmentations,
                                      download=False)
        
        meta_val_dataset = Omniglot(folder,
                                    num_classes_per_task=num_ways,
                                    meta_val=True, 
                                    transform=transform,
                                    target_transform=Categorical(num_ways),
                                    class_augmentations=class_augmentations,
                                    download=False)
        
        meta_test_dataset = Omniglot(folder,
                                     num_classes_per_task=num_ways,
                                      meta_test=True, 
                                      transform=transform,
                                      target_transform=Categorical(num_ways),
                                      class_augmentations=class_augmentations,
                                      download=False)
        #check_dataset(meta_train_dataset, "Omniglot", "Train")
        #check_dataset(meta_val_dataset, "Omniglot", "Val")
        #check_dataset(meta_test_dataset, "Omniglot", "Test")





        model = ModelConvOmniglot(num_ways, hidden_size=hidden_size)
        loss_function = F.cross_entropy

    elif name == 'miniimagenet':
        folder = "./"
        transform = Compose([Resize(28), ToTensor()])

        meta_train_dataset = MiniImagenet(folder,
                                          transform=transform,
                                          num_classes_per_task=num_ways,
                                        #   class_name=1,
                                          target_transform=Categorical(num_ways),
                                          meta_train=True,
                                          download=True)
        meta_val_dataset = MiniImagenet(folder,
                                        transform=transform,
                                        num_classes_per_task=num_ways,
                                        #   class_name=1,
                                        # target_transform=Categorical(num_ways),
                                        # class_name=1,
                                        target_transform=Categorical(num_ways),
                                        meta_val=True,
                                        download=True)
        meta_test_dataset = MiniImagenet(folder,
                                         transform=transform,
                                         num_classes_per_task=num_ways,
                                        #   class_name=1,
                                        #  target_transform=Categorical(num_ways),
                                        #  class_name=1,
                                        target_transform=Categorical(num_ways),
                                         meta_test=True,
                                         download=True)

        model = ModelConvMiniImagenet(num_ways, hidden_size=hidden_size)
        loss_function = F.cross_entropy
    
    # Add Cifar dataset
    # elif name == "cifar100":
    #     transform = Compose([ToTensor()])

    #     meta_train_dataset = CIFARFS(folder, 
    #                                  transform=transform,
    #                                  meta_train = True,
    #                                  download=True)
        
    #     meta_val_dataset = CIFARFS(folder,
    #                                transform=transform,
    #                                meta_val=True)
        
    #     meta_test_dataset = CIFARFS(folder, 
    #                                 transform=transform,
    #                                 meta_test=True)
        
    #     model = ModelConvCIFARFS(num_ways, hidden_size=hidden_size)
    #     loss_function = F.cross_entropy
    elif name == "cifar10":
        folder = "/mnt"
        transform = Compose(
            [Resize(28), ToTensor(),
            Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        meta_train_dataset = CIFARFS(folder,
                                      num_classes_per_task=num_ways,
                                      meta_train=True, 
                                      transform=transform,
                                      target_transform=Categorical(num_ways),
                                      #class_augmentations=class_augmentations,
                                      download=True)
        
        meta_val_dataset = CIFARFS(folder,
                                    num_classes_per_task=num_ways,
                                    meta_val=True, 
                                    transform=transform,
                                    target_transform=Categorical(num_ways),
                                    #class_augmentations=class_augmentations,
                                    download=False)
        
        meta_test_dataset = CIFARFS(folder,
                                     num_classes_per_task=num_ways,
                                      meta_test=True, 
                                      transform=transform,
                                      target_transform=Categorical(num_ways),
                                      #class_augmentations=class_augmentations,
                                      download=False)

        model = ModelConvCIFARFS(num_ways, hidden_size=hidden_size)
        loss_function = F.cross_entropy
    else:
        raise NotImplementedError('Unknown dataset `{0}`.'.format(name))

    return Benchmark(meta_train_dataset=meta_train_dataset,
                     meta_val_dataset=meta_val_dataset,
                     meta_test_dataset=meta_test_dataset,
                     model=model,
                     loss_function=loss_function)


def check_dataset(dataset, label, split = "None"):
    print("--------------------------------------------------------")
    print("-------------------- Dataset Check ---------------------")
    print(label,":")
    print(split,":")
    print(f"Dataset length: {len(dataset)}")
    print(f"Number of classes per task: {dataset.num_classes_per_task}")
    if hasattr(dataset, 'num_tasks'):
        print(f"Number of tasks: {dataset.num_tasks}")

    # Get a single task
    task = dataset[(0,1,2,3,4,5)]  # First task
    support, query = task

    # Check support set dimensions
    support_inputs, support_targets = support
    print(f"Support inputs shape: {support_inputs.shape}")
    print(f"Support targets shape: {support_targets.shape}")

    # Check query set dimensions  
    query_inputs, query_targets = query
    print(f"Query inputs shape: {query_inputs.shape}")
    print(f"Query targets shape: {query_targets.shape}")



    print("--------------------------------------------------------")
    return 