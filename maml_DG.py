#https://github.com/tristandeleu/pytorch-maml

import torch
import math
import os
import time
import json
import logging

from torchmeta.utils.data import BatchMetaDataLoader

from maml.datasets import get_benchmark_by_name
#from maml.cifar10 import get_benchmark_by_name, tuple_collate_fn
from maml.metalearners.maml_sharp import ModelAgnosticMetaLearning

from sam import SAM
from sam_folder.model.smooth_cross_entropy import smooth_crossentropy
from sam_folder.utility.bypass_bn import enable_running_stats, disable_running_stats
from sam_folder.model.wide_res_net import WideResNet
from sam_folder.utility.step_lr import StepLR

from torch.utils.data import DataLoader


class input_data():
    def __init__(self):
        self.folder = '/mnt'
        self.dataset0 = "omniglot"
        self.dataset1 = "miniimagenet"
        self.dataset2 = "cifar10"
        self.output_folder = 'output'
        self.num_ways = 6
        self.num_shots = 1 # None for CIFAR
        self.num_shots_test = 1
        self.hidden_size = 64
        self.batch_size = 7
        self.num_steps = 5
        self.num_epochs = 5
        self.num_batches = 10
        self.step_size = 0.01
        self.first_order = True
        self.meta_lr = 0.0001
        self.num_workers = 0
        self.verbose = True
        self.use_cuda = True
        
        self.alpha = 0.05
        self.adap = True
        self.SAM_lower = False
        self.m = 1
        self.delta = 0.1
        
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.isMomentum = False



def main():
    args = input_data()
    args.dataset = args.dataset0

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    device = torch.device('cuda' if args.use_cuda
                        and torch.cuda.is_available() else 'cpu')

    if (args.output_folder is not None):
        if not os.path.exists(args.output_folder):
            os.makedirs(args.output_folder)
            logging.debug('Creating folder `{0}`'.format(args.output_folder))
            
    folder = os.path.join(args.output_folder, time.strftime('%Y-%m-%d_%H%M%S'))

    os.makedirs(folder)
    logging.debug('Creating folder `{0}`'.format(folder))

    args.folder = os.path.abspath(args.folder)
    args.model_path = os.path.abspath(os.path.join(folder, 'model.th'))
    # Save the configuration in a config.json file
    with open(os.path.join(folder, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    logging.info('Saving configuration file in `{0}`'.format(
                os.path.abspath(os.path.join(folder, 'config.json'))))
    
    

    

    benchmark = get_benchmark_by_name(args.dataset,
                                        args.folder,
                                        args.num_ways,
                                        args.num_shots,
                                        args.num_shots_test,
                                        hidden_size=args.hidden_size)


    if True:
        # meta_train_dataloader = DataLoader(benchmark.meta_train_dataset,
        #                                 batch_size=args.batch_size,
        #                                 shuffle=True,
        #                                 num_workers=args.num_workers,
        #                                 pin_memory=True)
        meta_train_dataloader = BatchMetaDataLoader(benchmark.meta_train_dataset,
                                                    batch_size=args.batch_size,          # meta-batch size (how many tasks per batch)
                                                    num_workers=args.num_workers,
                                                    shuffle=True
                                                    )
        
        # meta_val_dataloader = DataLoader(benchmark.meta_val_dataset,
        #                                 batch_size=args.batch_size,
        #                                 shuffle=True,
        #                                 num_workers=args.num_workers,
        #                                 pin_memory=True)
        
        meta_val_dataloader = BatchMetaDataLoader(benchmark.meta_val_dataset,
                                                    batch_size=args.batch_size,          # meta-batch size (how many tasks per batch)
                                                    num_workers=args.num_workers,
                                                    shuffle=True
                                                    )
        
        # meta_test_dataloader = DataLoader(benchmark.meta_test_dataset,
        #                                 batch_size=args.batch_size,
        #                                 shuffle=True,
        #                                 num_workers=args.num_workers,
        #                                 pin_memory=True)
        
        meta_test_dataloader = BatchMetaDataLoader(benchmark.meta_test_dataset,
                                                    batch_size=args.batch_size,          # meta-batch size (how many tasks per batch)
                                                    num_workers=args.num_workers,
                                                    shuffle=True
                                                    )
    else:
        meta_train_dataloader = DataLoader(benchmark.meta_train_dataset,
                                        batch_size=args.batch_size,
                                        shuffle=True,
                                        num_workers=args.num_workers,
                                        collate_fn=tuple_collate_fn,
                                        pin_memory=True)
        
        meta_val_dataloader = DataLoader(benchmark.meta_val_dataset,
                                        batch_size=args.batch_size,
                                        shuffle=True,
                                        num_workers=args.num_workers,
                                        collate_fn=tuple_collate_fn,
                                        pin_memory=True)
        
        meta_test_dataloader = DataLoader(benchmark.meta_test_dataset,
                                        batch_size=args.batch_size,
                                        shuffle=True,
                                        num_workers=args.num_workers,
                                        collate_fn=tuple_collate_fn,
                                        pin_memory=True)

    # def print_sample_batch(dataloader, name):
    #     batch = next(iter(dataloader))
    #     if isinstance(batch, dict):  # torchmeta-style
    #         x, y = batch['train'][0], batch['train'][1]
    #     elif isinstance(batch, (list, tuple)):
    #         x, y = batch[0], batch[1]
    #     else:
    #         print(f"{name}: Unknown batch format")
    #         return
    #     print(f"{name} targets: {y[:10]}")
    #     print(f"{name} image hash: {hash(x[:1].cpu().numpy().tobytes())}")
    
    # print_sample_batch(meta_train_dataloader, "Train")
    # print_sample_batch(meta_val_dataloader, "Val")
    # print_sample_batch(meta_test_dataloader, "Test")
    



    # meta_optimizer = torch.optim.Adam(benchmark.model.parameters(), lr=args.meta_lr)
    base_optimizer = torch.optim.Adam
    meta_optimizer = SAM(benchmark.model.parameters(), base_optimizer, rho=args.alpha,
                        adaptive=args.adap, lr=args.meta_lr)

    print('\n\ndataset: ', args.dataset)
    print('alpha: ', args.alpha)
    print('SAM_lower: ', args.SAM_lower)
    print('device: ', device)

    metalearner = ModelAgnosticMetaLearning(benchmark.model,  
                                            meta_optimizer,
                                            adap=args.adap,
                                            alpha=args.alpha,
                                            delta=args.delta,
                                            SAM_lower=args.SAM_lower,
                                            first_order=args.first_order,
                                            num_adaptation_steps=args.num_steps,
                                            step_size=args.step_size,
                                            m=args.m,
                                            beta1=args.beta1,
                                            beta2=args.beta2,
                                            isMomentum=args.isMomentum,
                                            beta=args.meta_lr,
                                            loss_function=benchmark.loss_function,
                                            device=device)


    best_value = None
    # print(f"PyTorch version: {torch.__version__}")
    # print(f"CUDA available: {torch.cuda.is_available()}")
    # if torch.cuda.is_available():
    #     print(f"PyTorch CUDA version: {torch.version.cuda}")
    #     print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
    #     print(f"cuDNN version: {torch.backends.cudnn.version()}")

    # Training loop
    epoch_desc = 'Epoch {{0: <{0}d}}'.format(1 + int(math.log10(args.num_epochs)))
    for epoch in range(args.num_epochs):
        dataset = {
            'train': meta_train_dataloader,
            'test': meta_val_dataloader
        }
        metalearner.train(dataset,
                        max_batches=args.num_batches,
                        verbose=args.verbose,
                        desc='Training',
                        leave=False)
        
        results = metalearner.evaluate(meta_test_dataloader,
                                        max_batches=args.num_batches,
                                        verbose=args.verbose,
                                        desc=epoch_desc.format(epoch + 1))

        # Save best model
        if 'accuracies_after' in results:
            if (best_value is None) or (best_value < results['accuracies_after']):
                best_value = results['accuracies_after']
                save_model = True
        elif (best_value is None) or (best_value > results['mean_outer_loss']):
            best_value = results['mean_outer_loss']
            save_model = True
        else:
            save_model = False

        if save_model and (args.output_folder is not None):
            with open(args.model_path, 'wb') as f:
                torch.save(benchmark.model.state_dict(), f)

    if hasattr(benchmark.meta_train_dataset, 'close'):
        benchmark.meta_train_dataset.close()
        benchmark.meta_val_dataset.close()

    #This was originally not commented out. No sure why this is here at all when the dataloader is created earlier.
    # meta_test_dataloader = DataLoader(benchmark.meta_test_dataset,
    #                                     batch_size=args.num_batches,
    #                                     shuffle=True,
    #                                     num_workers=args.num_workers,
    #                                     pin_memory=True)

    results = metalearner.evaluate(meta_test_dataloader,
                                   max_batches=args.num_batches,
                                   verbose=args.verbose,
                                   desc='Test')

    #with open('results_maml_DG.json', 'w') as file:
    #    json.dump(results, file)


    with open(os.path.abspath(os.path.join(folder, 'results_maml_DG.json')), 'w') as file:
        json.dump(results, file)
        

if __name__ == "__main__":
    main()
