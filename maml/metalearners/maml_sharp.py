import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from collections import OrderedDict
# from torchmeta.utils import gradient_update_parameters
from maml.gradient_based_sharp import gradient_update_parameters
from maml.utils import tensors_to_device, compute_accuracy
from torchvision import transforms
from torchmeta.modules import MetaModule
from torch.nn.functional import normalize
# from utils import *

__all__ = ['ModelAgnosticMetaLearning', 'MAML', 'FOMAML']



class ModelAgnosticMetaLearning(object):
    """Meta-learner class for Model-Agnostic Meta-Learning [1].

    Parameters
    ----------
    model : `torchmeta.modules.MetaModule` instance
        The model.

    optimizer : `torch.optim.Optimizer` instance, optional
        The optimizer for the outer-loop optimization procedure. This argument
        is optional for evaluation.

    step_size : float (default: 0.1)
        The step size of the gradient descent update for fast adaptation
        (inner-loop update).

    first_order : bool (default: False)
        If `True`, then the first-order approximation of MAML is used.

    learn_step_size : bool (default: False)
        If `True`, then the step size is a learnable (meta-trained) additional
        argument [2].

    per_param_step_size : bool (default: False)
        If `True`, then the step size parameter is different for each parameter
        of the model. Has no impact unless `learn_step_size=True`.

    num_adaptation_steps : int (default: 1)
        The number of gradient descent updates on the loss function (over the
        training dataset) to be used for the fast adaptation on a new task.

    scheduler : object in `torch.optim.lr_scheduler`, optional
        Scheduler for the outer-loop optimization [3].

    loss_function : callable (default: `torch.nn.functional.cross_entropy`)
        The loss function for both the inner and outer-loop optimization.
        Usually `torch.nn.functional.cross_entropy` for a classification
        problem, of `torch.nn.functional.mse_loss` for a regression problem.

    device : `torch.device` instance, optional
        The device on which the model is defined.

    References
    ----------
    .. [1] Finn C., Abbeel P., and Levine, S. (2017). Model-Agnostic Meta-Learning
           for Fast Adaptation of Deep Networks. International Conference on
           Machine Learning (ICML) (https://arxiv.org/abs/1703.03400)

    .. [2] Li Z., Zhou F., Chen F., Li H. (2017). Meta-SGD: Learning to Learn
           Quickly for Few-Shot Learning. (https://arxiv.org/abs/1707.09835)

    .. [3] Antoniou A., Edwards H., Storkey A. (2018). How to train your MAML.
           International Conference on Learning Representations (ICLR).
           (https://arxiv.org/abs/1810.09502)
    """
    def __init__(self, model, optimizer=None, step_size=0.1, m=1, adap=False, alpha=0.05, delta=0.001, 
                 SAM_lower=False, first_order=False,
                 learn_step_size=False, per_param_step_size=False,
                 num_adaptation_steps=1, scheduler=None,
                 beta1=0.9, beta2=0.99, isMomentum=True, beta=0.001,
                 loss_function=F.cross_entropy, device=None):
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        total_size_mb = (param_size + buffer_size) / (1024**2)
        print(f"Model size: {total_size_mb:.2f} MB")


        self.model = model.to(device=device)
        self.optimizer = optimizer
        self.step_size = step_size
        self.first_order = first_order
        self.num_adaptation_steps = num_adaptation_steps
        self.scheduler = scheduler
        self.loss_function = loss_function
        self.device = device
        self.adap = adap
        self.alpha = alpha
        self.SAM_lower = SAM_lower
        self.m = m
        self.delta = delta
        self.beta1 = beta1
        self.beta2 = beta2
        self.isMomentum = isMomentum
        self.beta = beta


        if per_param_step_size:
            self.step_size = OrderedDict((name, torch.tensor(step_size,
                dtype=param.dtype, device=self.device,
                requires_grad=learn_step_size)) for (name, param)
                in model.meta_named_parameters())
        else:
            self.step_size = torch.tensor(step_size, dtype=torch.float32,
                device=self.device, requires_grad=learn_step_size)

        if (self.optimizer is not None) and learn_step_size:
            self.optimizer.add_param_group({'params': self.step_size.values()
                if per_param_step_size else [self.step_size]})
            if scheduler is not None:
                for group in self.optimizer.param_groups:
                    group.setdefault('initial_lr', group['lr'])
                self.scheduler.base_lrs([group['initial_lr']
                    for group in self.optimizer.param_groups])
    
    def compute_regularization(self, adversarial_inputs, original_inputs, perturbation_radius):
        # TODO: Make sure that this is correct in comparison with the DEAT code
        # TODO: Add for L_infinity
        """
        Compute the regularization term as the L2 norm difference between the adversarial
        and original inputs, scaled by the perturbation radius.

        Parameters:
        - adversarial_inputs (torch.Tensor): The inputs modified by the adversarial attack.
        - original_inputs (torch.Tensor): The original unmodified inputs.
        - perturbation_radius (float): The maximum allowed perturbation.

        Returns:
        - regularization (torch.Tensor): The computed regularization term.
        """
        # Calculate the perturbations
        perturbations = adversarial_inputs - original_inputs

        # Compute the L2 norm of perturbations per example --> Give this the option of the infinity norm
        perturbation_norms = perturbations.view(perturbations.shape[0], -1).norm(p=2, dim=1)
        
        # Compute the excess perturbation where norms exceed the radius
        excess = perturbation_norms - perturbation_radius

        # Apply regularization only to the excess perturbations
        regularization = torch.mean(torch.clamp(excess, min=0) ** 2)
            
        return regularization

    def get_outer_loss(self, batch, perturbation_radius, adversarial_lr, adversarial_steps):
        # if 'test' not in batch:
        #     raise RuntimeError('The batch does not contain any test dataset.')

        # _, test_targets = batch['test']
        train_inputs, train_targets = batch
        num_tasks = len(train_targets)
        is_classification_task = True#(not train_targets.dtype.is_floating_point)
        results = {
            'num_tasks': num_tasks,
            'inner_losses': np.zeros((self.num_adaptation_steps,
                num_tasks), dtype=np.float32),
            'outer_losses': np.zeros((num_tasks,), dtype=np.float32),
            'mean_outer_loss': 0.
        }

        if is_classification_task:
            results.update({
                'accuracies_before': np.zeros((num_tasks,), dtype=np.float32),
                'accuracies_after': np.zeros((num_tasks,), dtype=np.float32)
            })
            
        mean_outer_loss = torch.tensor(0., device=self.device)
        # Regularization scaler
        lreg_scale = 0.01

        for task_id, (train_inputs, train_targets) in enumerate(zip(*batch)):
            #print("Size of train inputs: ", train_inputs.shape)
            #print("Size of train targets: ", train_targets.shape)
            # train_inputs = train_inputs.unsqueeze(0)
            # train_targets = train_targets.unsqueeze(0)
            # Generate adversarial examples within the task using the current parameters
            adversarial_inputs = self.generate_adversarial_examples(
                train_inputs, train_targets, perturbation_radius, adversarial_lr, adversarial_steps, self.device
            )
            # print("Original Inputs:", train_inputs)
            # print("Adversarial Inputs:", adversarial_inputs)
            # Adapt the model to the current task's training data
            params, _ = self.adapt(
                    self.adap, self.alpha, self.SAM_lower, train_inputs, train_targets,
                    is_classification_task=is_classification_task,
                    num_adaptation_steps=self.num_adaptation_steps,
                    step_size=self.step_size, first_order=self.first_order,
                    delta=self.delta, beta1=self.beta1, beta2=self.beta2,
                    isMomentum=self.isMomentum, beta=self.beta
                )

            # Compute loss with respect to adversarial examples
            test_logits = self.model(adversarial_inputs, params=params)
            #train_targets = self.remap_targets(train_targets)
            train_targets = train_targets.T 
            if(len(train_targets.shape) != 1):
                train_targets = train_targets.argmax(dim=1)
            outer_loss = self.loss_function(test_logits, train_targets)
            
            # Regularize based on the perturbation radius
            regularization_term = self.compute_regularization(adversarial_inputs, train_inputs, perturbation_radius)
            total_loss = outer_loss + lreg_scale * regularization_term
            
            results['outer_losses'][task_id] = total_loss.item()
            mean_outer_loss += total_loss

            if is_classification_task:
                results['accuracies_after'][task_id] = compute_accuracy(
                    test_logits, train_targets)

        mean_outer_loss.div_(num_tasks)
        results['mean_outer_loss'] = mean_outer_loss.item()

        return mean_outer_loss, results
    
    def remap_targets(self, targets):
        unique = torch.unique(targets)
        mapping = {int(k): i for i, k in enumerate(unique)}
        tmp = torch.tensor([mapping[int(t)] for t in targets], dtype=torch.long)
        tmp = tmp.to(self.device)
        return tmp


    def get_outer_loss_first(self, batch, perturbation_radius, adversarial_lr, adversarial_steps):
        # TODO: Refactor this so that it works with perturbation. Add perturbation!
        # if 'test' not in batch:
        #     raise RuntimeError('The batch does not contain any test dataset.')

        # _, test_targets = batch['test']\
        train_inputs, train_targets = batch['train']
        test_inputs, test_targets = batch['test']

        #print("maml_sharp: ", len(train_targets))

        # train_targets = self.remap_targets(train_targets)
        # test_targets = self.remap_targets(test_targets)

        num_tasks = len(train_targets)
        # print("Batch")
        # test_targets = batch[1]
        # _, test_preds = torch.max(batch[0], 1)
        # # num_tasks = test_targets.size(0)
        # num_tasks = len(test_targets) 

        # print("Batch length: ", len(batch))
        is_classification_task = True #(not train_targets.dtype.is_floating_point)
        results = {
            'num_tasks': num_tasks,
            'inner_losses': np.zeros((self.num_adaptation_steps,
                                      num_tasks), dtype=np.float32),
            'outer_losses': np.zeros((num_tasks,), dtype=np.float32),
            'mean_outer_loss': 0.
        }
        if is_classification_task:
            results.update({
                'accuracies_before': np.zeros((num_tasks,), dtype=np.float32),
                'accuracies_after': np.zeros((num_tasks,), dtype=np.float32)
            })

        mean_outer_loss = torch.tensor(0., device=self.device)
        lreg_scale = 0.01
        # for task_id, (train_inputs, train_targets, test_inputs, test_targets) \
        #         in enumerate(zip(*batch['train'], *batch['test'])):
        for task_id, (train_inputs, train_targets, test_inputs, test_targets) in enumerate(zip(*batch['train'], *batch['test'])):
            # test_inputs = test_inputs[0:self.m]
            # test_targets = test_targets[0:self.m]
            #print("Task: ", task_id)

            # print("\n\naa: ", self.m)
            # # print("\n\nbb: ", train_inputs.size())
            #print("Batch size: ", train_targets.size())
            # print("\n\ndd: ", test_inputs.size())
            # print("\n\nee: ", test_targets.size())

            # params, adaptation_results = self.adapt(self.adap, self.alpha, self.SAM_lower, train_inputs, train_targets,
            #                                         is_classification_task=is_classification_task,
            #                                         num_adaptation_steps=self.num_adaptation_steps,
            #                                         step_size=self.step_size, first_order=self.first_order,
            #                                        delta=self.delta, beta1=self.beta1, beta2=self.beta2, 
            #                                         isMomentum=self.isMomentum, beta=self.beta)

            # results['inner_losses'][:, task_id] = adaptation_results['inner_losses']
            # if is_classification_task:
            #     results['accuracies_before'][task_id] = adaptation_results['accuracy_before']

            # with torch.set_grad_enabled(self.model.training):
            #     test_logits = self.model(test_inputs, params=params)
            #     outer_loss = self.loss_function(test_logits, test_targets)
            #     results['outer_losses'][task_id] = outer_loss.item()
            #     mean_outer_loss += outer_loss

            # if is_classification_task:
            #     results['accuracies_after'][task_id] = compute_accuracy(
            #         test_logits, test_targets)

            # Generate adversarial examples within the task using the current parameters
            # Right before line 309 where the error occurs
            

            # train_targets = train_targets.unsqueeze(0)
            # train_inputs = train_inputs.unsqueeze(0)
            # test_targets = test_targets.unsqueeze(0)
            # test_inputs = test_inputs.unsqueeze(0)

            # if adversarial_inputs.dim() == 5:
            #     adversarial_inputs = adversarial_inputs.view(-1, *adversarial_inputs.shape[2:])

            adversarial_inputs = self.generate_adversarial_examples(
                test_inputs, test_targets, perturbation_radius, adversarial_lr, adversarial_steps, self.device
            )
            # print("Original Inputs:", train_inputs)
            # print("Adversarial Inputs:", adversarial_inputs)
            # Adapt the model to the current task's training data
            params, _ = self.adapt(
                    self.adap, self.alpha, self.SAM_lower, train_inputs, train_targets,
                    is_classification_task=is_classification_task,
                    num_adaptation_steps=self.num_adaptation_steps,
                    step_size=self.step_size, first_order=self.first_order,
                    delta=self.delta, beta1=self.beta1, beta2=self.beta2,
                    isMomentum=self.isMomentum, beta=self.beta
                )

            # Compute loss with respect to adversarial examples
            test_logits = self.model(adversarial_inputs, params=params)
            # print("Adversarial: ", adversarial_inputs)
            # print("Logits: ", test_logits)
            # print("Train: ", train_targets)
            # print("Test :", test_targets.shape)

            # train_targets = self.remap_targets(train_targets)
            # test_targets = self.remap_targets(test_targets)
            test_targets = test_targets.T 
            if(len(test_targets.shape) != 1):
                test_targets = test_targets.argmax(dim=1)
            outer_loss = self.loss_function(test_logits, test_targets)
            
            # Regularize based on the perturbation radius
            #regularization_term = self.compute_regularization(adversarial_inputs, train_inputs, perturbation_radius)
            #total_loss = outer_loss + lreg_scale * regularization_term
            total_loss = outer_loss
            results['outer_losses'][task_id] = total_loss.item()
            mean_outer_loss += total_loss

            if is_classification_task:
                results['accuracies_after'][task_id] = compute_accuracy(
                    test_logits, test_targets)

        mean_outer_loss.div_(num_tasks)
        results['mean_outer_loss'] = mean_outer_loss.item()

        return mean_outer_loss, results

    def adapt(self, adap, alpha, SAM_lower, inputs, targets,  
            is_classification_task=None,
            num_adaptation_steps=1, step_size=0.1, first_order=False,
            delta=0.001, beta1=0.9, beta2=0.99, isMomentum=True, beta=0.001):
        
        # Determine if the target data type indicates a classification task
        if is_classification_task is None:
            is_classification_task = (not targets.dtype.is_floating_point)

        params = None
        # Initialize momentum and velocity if not provided
        # Change: Initialize momentum and velocity as empty lists to be filled with zeros on first use.
        momentum = []
        velocity = []

        # Structure to store the results of adaptation steps
        results = {'inner_losses': np.zeros((num_adaptation_steps,), dtype=np.float32)}
        targets = targets.T 
        #print(targets.size)
        if(len(targets.shape) != 1):
            targets = targets.argmax(dim=1)

        for step in range(num_adaptation_steps):
            logits = self.model(inputs, params=params)
            #targets = self.remap_targets(targets)
            inner_loss = self.loss_function(logits, targets)
            results['inner_losses'][step] = inner_loss.item()

            # Track accuracy before any adaptation
            if (step == 0) and is_classification_task:
                results['accuracy_before'] = compute_accuracy(logits, targets)

            self.model.zero_grad()

            # Change: If momentum and velocity are not initialized (i.e., empty lists), initialize them with zeros.
            # This initialization is done inside the loop to handle cases where parameters change dimensions or are reset.
            if not momentum or not velocity:
                for param in list(self.model.parameters()):
                    momentum.append(torch.zeros_like(param.data))
                    velocity.append(torch.zeros_like(param.data))

            # Update parameters, momentum, and velocity using the gradient_update_parameters function.
            # Change: Pass the initialized/updated momentum and velocity lists to the function.
            params, momentum, velocity = gradient_update_parameters(
                self.model, inner_loss, inputs, targets,
                step_size=step_size, params=params, velocity=velocity, momentum=momentum, 
                t=step, adaptive=adap,
                alpha=alpha, sam_lower=SAM_lower,
                first_order=(not self.model.training) or first_order,
                delta=delta, beta1=beta1, beta2=beta2, 
                isMomentum=isMomentum, beta=beta
            )

        return params, results
    
    def clamp(self, X, lower_limit, upper_limit):
        return torch.max(torch.min(X, upper_limit), lower_limit)
    
    # Cifar normalization
    def normalize(self, X):
        cifar10_mean = [0.491, 0.482, 0.446]
        cifar10_std = [0.247, 0.243, 0.261]
        mu = torch.tensor(cifar10_mean).view(3,1,1).cuda()
        std = torch.tensor(cifar10_std).view(3,1,1).cuda()
        return (X - mu)/std
        
    '''TODO
    Initialization: Set up the loss function with adversarial perturbation - meta_lr for meta learning rate and alpha for perterburation radius
    Adversarial Training Loop: Iterate over epochs (outer loop) and within each epoch 
        iterate over mini-batches (inner loop).
    Adversarial Perturbation: Create and update adversarial perturbation within the inner 
        loop.
    Parameter Update: After perturbation, compute the gradient with respect to model 
        parameters and update them.'''
    def generate_adversarial_examples(self, inputs, targets, perturbation_radius, adversarial_lr, num_steps, device):
        # Initialization of perturbations with small random noise
        attacks = torch.zeros_like(inputs, device=device)
        attacks.requires_grad = True
        batch_size = inputs.shape[0]

        targets = targets.squeeze(0)

        #print(type(targets))
        #print(targets.shape)     

        if(len(targets.shape) != 1):

            # Step 2: Transpose to match [100, 5]
            targets = targets.permute(1, 0)  # [100, 5]

            # Step 3: Convert one-hot to class indices
            targets = targets.argmax(dim=1) # [100]

            # Step 4: Ensure long type
            targets = targets.long()
        # print("Attacks before", attacks)
        for _ in range(num_steps):
            adversarial_inputs = inputs + attacks
            # adversarial_inputs = self.normalize(adversarial_inputs)
            # print(f"Shape of adversarial_inputs: {adversarial_inputs.shape}")
            # print(f"Dtype of adversarial_inputs: {adversarial_inputs.dtype}")
        
            
            outputs = self.model(adversarial_inputs)
            # print(outputs)
            # print(targets)
            # targets = self.normalize(targets)
            #targets = self.remap_targets(targets)
            
            loss = self.loss_function(outputs, targets)
            loss.backward()
            

            with torch.no_grad():
                if attacks.grad is not None: 
                    # Update
                    # Use full gradient (no sign), and average across batch
                    grad = attacks.grad  # Shape: (B, C, H, W)
                    
                    ##############################
                    # WIP
                    #attacks = attacks.detach().clone().requires_grad_(True) 
                    # 0.0011 for now but should be hyperparameter lambda
                    relaxation_term = 0.001 * (attacks.norm(p = 2) - perturbation_radius)
                    J = loss - relaxation_term
                    # if attacks.grad is not None:
                    #     attacks.grad.zero_()

                    #J.backward()
                    grad_r = attacks.grad.detach().clone()  # shape (1, d)
                    #grad_r = torch.autograd.grad(J, attacks)

                    # update: r <- r + (gamma / b) * sum_j grad_j  ; using mean loss we use r += gamma * grad
                    # Because loss_fn should be reduction='mean', grad is already averaged over batch.
                    gamma = 0.001  # This should be a hyperparameter
                    attacks = (attacks + gamma * grad_r).detach().requires_grad_(True)



                    ##############################
                    
                    
                    
                    
                    # Attempted Fix
                    # grad_mean = grad.mean(dim=0, keepdim=True)  # Broadcastable back to full shape
                    # # Update attacks using averaged gradient
                    # attacks += adversarial_lr * grad_mean
                    
                    
                    #Previous
                    # Adjust perturbation based on gradient sign - core of adversarial example generation
                    # attacks += adversarial_lr * attacks.grad.sign()
                    # # Ensuring perturbations stay within the specified radius
                    # attacks = torch.clamp(attacks, -perturbation_radius, perturbation_radius)
                
                attacks.grad = None  # Reset gradients for next iteration
            # print("Attacks after: ", attacks)
        return inputs + attacks
    
    
    def relax_term(self, attack, epsilon = 0.05, p=2):
        return (attack.norm(p = p) - epsilon)
    
    def loss_function_gm(self, params, input, attack, targets, delta_hyper = 0.001):
        adversarial_input = input+attack
        logits = self.model(adversarial_input, params=params)
        loss = self.loss_function(logits, targets, reduction = "none")
        tmp_loss = self.loss_function(logits, targets)

        
        # for i in range(len(loss)):
        #     tmp_grads = torch.autograd.grad(loss[i], params.values(), create_graph=True)[0]
        
        grads = torch.autograd.grad(tmp_loss, params.values(), create_graph=True)
        updated_params = OrderedDict()
        #updated_params['classifier.weight'] = params['classifier.weight'] - delta_hyper * grads
        #updated_params['classifier.bias'] = params['classifier.bias'] 
        for (name, param), grad in zip(params.items(), grads):
                updated_params[name] = param - delta_hyper * grad

        #tmp_params = params - delta_hyper*loss.grad 

        logits_p = self.model(adversarial_input, params=updated_params)
        loss_p = self.loss_function(logits_p, targets, reduction = "none")
               
        return loss + loss_p

    def objective_gm(self, params, input, attack, targets, relax_hyper = 0.001):
        adversarial_input = input+attack
        logits = self.model(adversarial_input, params=params)
        loss = self.loss_function_gm(params, input, attack, targets)

        
        return loss - relax_hyper*self.relax_term(attack)
    
    def objective(self, params, input, attack, targets, relax_hyper = 0.001):
        adversarial_input = input+attack
        logits = self.model(adversarial_input, params=params)
        loss = self.loss_function(logits, targets, reduction = "none")
        return loss - relax_hyper*self.relax_term(attack)

    def update_parameters_gm(self, params, hyper_gamma, input, attack, targets, relax_hyper = 0.001):
        batch_size = input.shape[0]
        tmp = self.objective_gm(params, input, attack, targets, relax_hyper)

        grad_sum_0 = torch.zeros_like(params['classifier.weight'], device=input.device, requires_grad=True)
        grad_sum_1 = torch.zeros_like(params['classifier.bias'], device=input.device, requires_grad=True)
        for i in range(len(tmp)):
            tmp_l = tmp[i]
            tmp_grad = torch.autograd.grad(tmp_l, params.values(), create_graph=True)
            grad_sum_0 = grad_sum_0 + tmp_grad[0]#.detach()
            grad_sum_1 = grad_sum_1 + tmp_grad[1]

        grad_sum_0 = (1/batch_size)*grad_sum_0
        grad_sum_1 = (1/batch_size)*grad_sum_1

        g_t = [grad_sum_0, grad_sum_1]
        
        
        # grads = torch.autograd.grad(tmp, params.values(), create_graph=True)
        # g_t = grads.mean(dim = 0)

        updated_params = OrderedDict()

        for (name, param), grad in zip(params.items(), g_t):
            updated_params[name] = param - hyper_gamma * grad

        #updated_params = params - hyper_gamma * g_t
        return updated_params
    def generate_adversarial_examples1(self, inputs, targets, perturbation_radius, adversarial_lr, num_steps, device):
        # Initialization of perturbations with small random noise
        attacks = torch.zeros_like(inputs, device=device, requires_grad=True)
        targets = targets.squeeze(0)

        batch_size = inputs.shape[0]
        
        for _ in range(num_steps):
            params = None
            tmp = self.objective(params, inputs, attacks, targets, relax_hyper = 0.001)
            
            # Previous
            # adversarial_inputs = inputs + attacks    
            # outputs = self.model(adversarial_inputs)        
            # loss = self.loss_function(outputs, targets)
            # loss.backward()
            grad_sum = torch.zeros_like(attacks, device=device, requires_grad=True)
            for i in range(len(tmp)):
                tmp_l = tmp[i]
                tmp_grad = torch.autograd.grad(tmp_l, attacks, retain_graph=True)[0]
                grad_sum = grad_sum + tmp_grad#.detach()

            grad_sum = (adversarial_lr/batch_size)*grad_sum
            attacks = attacks + tmp_grad.detach()




            # with torch.no_grad():
                
            #     for i in range(len(tmp)):
            #         tmp_l = tmp[i]
            #         tmp_grad += torch.autograd.grad(tmp_l, attacks)

                
                
                
            #     #if attacks.grad is not None: 
            #     tmp_grad = torch.autograd.grad(tmp, attacks, create_graph=True)
            #     # Flatten all gradients and concatenate
            #     flat_grads = torch.cat([g.reshape(-1) for g in tmp_grad])
            #     grad_mean = flat_grads.mean()
                
            #     attacks += adversarial_lr*grad_mean.detach()
            #     # Previous
            #     # Use full gradient (no sign), and average across batch
            #     # grad = attacks.grad  # Shape: (B, C, H, W)             
            #     #Previous
            #     # Adjust perturbation based on gradient sign - core of adversarial example generation
            #     # attacks += adversarial_lr * attacks.grad.sign()
            #     # # Ensuring perturbations stay within the specified radius
            #     # attacks = torch.clamp(attacks, -perturbation_radius, perturbation_radius)
                
            #     attacks.grad = None  # Reset gradients for next iteration
        return attacks
    
    def get_inner_loss(self, batch, perturbation_radius, adversarial_lr, adversarial_steps):
        train_inputs, train_targets = batch['train']
        test_inputs, test_targets = batch['test']

        num_tasks = len(train_targets)
        
        is_classification_task = True #(not train_targets.dtype.is_floating_point)
        results = {
            'num_tasks': num_tasks,
            'inner_losses': np.zeros((self.num_adaptation_steps,
                                      num_tasks), dtype=np.float32),
            'outer_losses': np.zeros((num_tasks,), dtype=np.float32),
            'mean_outer_loss': 0.
        }
        if is_classification_task:
            results.update({
                'accuracies_before': np.zeros((num_tasks,), dtype=np.float32),
                'accuracies_after': np.zeros((num_tasks,), dtype=np.float32)
            })

        mean_outer_loss = torch.tensor(0., device=self.device)
        lreg_scale = 0.01
        hyper_gamma = 0.001 #adversarial_lr
        # This is not accessed original purpose the same as adversarial_steps
        num_steps = 10
        params = None
        if params is None:
            params = OrderedDict(self.model.meta_named_parameters())
        # for task_id, (train_inputs, train_targets, test_inputs, test_targets) \
        #         in enumerate(zip(*batch['train'], *batch['test'])):
        for task_id, (train_inputs, train_targets, test_inputs, test_targets) in enumerate(zip(*batch['train'], *batch['test'])):
            #This section stored in generate_adversarial_1
            # attacks = torch.zeros_like(train_inputs, device=self.device, requires_grad=True)

            # train_targets = train_targets.squeeze(0)
            # params = list(self.model.parameters())

            # for _ in range(num_steps):
            #     print("")
            #     params = None
            #     tmp = self.objective(params, train_inputs, attacks, train_targets, relax_hyper = 0.001)
                
            #     tmp_grad = torch.autograd.grad(tmp, attacks, create_graph=True)
            #     # Flatten all gradients and concatenate
            #     flat_grads = torch.cat([g.reshape(-1) for g in tmp_grad])
            #     grad_mean = flat_grads.mean()
                
            #     attacks += hyper_gamma*grad_mean.detach()

            # attacks.grad = None
            # adversarial_inputs = train_inputs + attacks

            attacks = self.generate_adversarial_examples1(
                train_inputs, train_targets, perturbation_radius, adversarial_lr, adversarial_steps, self.device
            )
            adversarial_inputs = train_inputs + attacks
            update_params = self.update_parameters_gm(params, hyper_gamma, train_inputs, attacks, train_targets, relax_hyper = 0.001)

            test_logits = self.model(adversarial_inputs, params=update_params)
            
            outer_loss = self.loss_function(test_logits, test_targets)
            total_loss = outer_loss
            results['outer_losses'][task_id] = total_loss.item()
            mean_outer_loss += total_loss

            if is_classification_task:
                results['accuracies_after'][task_id] = compute_accuracy(
                    test_logits, test_targets)
            params = update_params

        mean_outer_loss.div_(num_tasks)
        results['mean_outer_loss'] = mean_outer_loss.item()


        return mean_outer_loss, results

    def train1(self, dataloader, max_batches=500, verbose=True, **kwargs):
        with tqdm(total=max_batches, disable=not verbose, **kwargs) as pbar:
            for results in self.train_iter1(dataloader, max_batches=max_batches):
                pbar.update(1)
                postfix = {'loss': '{0:.4f}'.format(results['mean_outer_loss'])}
                if 'accuracies_after' in results:
                    postfix['accuracy'] = '{0:.4f}'.format(
                        np.mean(results['accuracies_after']))
                pbar.set_postfix(**postfix)

    def train_iter1(self, dataloader, max_batches=500, perturbation_radius=0.05, 
               adversarial_lr=0.01, adversarial_steps=10):
        # TODO: Check if this is correct, training is single-level and not bi-level
        if self.optimizer is None:
            raise RuntimeError('Trying to call `train_iter`, while the '
                'optimizer is `None`. In order to train `{0}`, you must '
                'specify a Pytorch optimizer as the argument of `{0}` '
                '(eg. `{0}(model, optimizer=torch.optim.SGD(model.'
                'parameters(), lr=0.01), ...).'.format(__class__.__name__))
        num_batches = 0
        self.model.train()
        while num_batches < max_batches:
            for batch_train, batch_test in zip(dataloader['train'], dataloader['test']):
                if num_batches >= max_batches:
                    break

                if self.scheduler is not None:
                    self.scheduler.step(epoch=num_batches)

                self.optimizer.zero_grad()

                batch_train = tensors_to_device(batch_train, device=self.device)
                batch_test = tensors_to_device(batch_test, device=self.device)
                batches = {
                    'train': batch_train,
                    'test': batch_test
                }
                ############################################################
                # Implementation from "scratch" 10/1/2025
                inner_loss, results = self.get_inner_loss(batches, perturbation_radius, 
                                                            adversarial_lr, adversarial_steps)
                ############################################################











                outer_loss, results = self.get_outer_loss_first(batches, perturbation_radius, 
                                                            adversarial_lr, adversarial_steps)
                # --- Diagnostic prints ---
                # print("Batch train labels:", batch_train[1][:10])
                # print("Batch test labels:", batch_test[1][:10])
                # if 'accuracies_after' in results:
                #     print("Batch accuracy:", np.mean(results['accuracies_after']))
                # print("Batch loss:", outer_loss.item())
                # ------------------------

                outer_loss.backward()
                self.optimizer.first_step(zero_grad=True)

                # outer_loss2, results2 = self.get_outer_loss(batch, perturbation_radius, 
                #                                         adversarial_lr, adversarial_steps)
                # outer_loss2.backward()
                # self.optimizer.second_step(zero_grad=True)
                yield results

                num_batches += 1
    
    
        



    def train(self, dataloader, max_batches=500, verbose=True, **kwargs):
        with tqdm(total=max_batches, disable=not verbose, **kwargs) as pbar:
            for results in self.train_iter(dataloader, max_batches=max_batches):
                pbar.update(1)
                postfix = {'loss': '{0:.4f}'.format(results['mean_outer_loss'])}
                if 'accuracies_after' in results:
                    postfix['accuracy'] = '{0:.4f}'.format(
                        np.mean(results['accuracies_after']))
                pbar.set_postfix(**postfix)

    def train_iter(self, dataloader, max_batches=500, perturbation_radius=0.05, 
               adversarial_lr=0.01, adversarial_steps=10):
        # TODO: Check if this is correct, training is single-level and not bi-level
        if self.optimizer is None:
            raise RuntimeError('Trying to call `train_iter`, while the '
                'optimizer is `None`. In order to train `{0}`, you must '
                'specify a Pytorch optimizer as the argument of `{0}` '
                '(eg. `{0}(model, optimizer=torch.optim.SGD(model.'
                'parameters(), lr=0.01), ...).'.format(__class__.__name__))
        num_batches = 0
        self.model.train()
        while num_batches < max_batches:
            for batch_train, batch_test in zip(dataloader['train'], dataloader['test']):
                if num_batches >= max_batches:
                    break

                if self.scheduler is not None:
                    self.scheduler.step(epoch=num_batches)

                self.optimizer.zero_grad()

                batch_train = tensors_to_device(batch_train, device=self.device)
                batch_test = tensors_to_device(batch_test, device=self.device)
                batches = {
                    'train': batch_train,
                    'test': batch_test
                }
                outer_loss, results = self.get_outer_loss_first(batches, perturbation_radius, 
                                                            adversarial_lr, adversarial_steps)
                # --- Diagnostic prints ---
                # print("Batch train labels:", batch_train[1][:10])
                # print("Batch test labels:", batch_test[1][:10])
                # if 'accuracies_after' in results:
                #     print("Batch accuracy:", np.mean(results['accuracies_after']))
                # print("Batch loss:", outer_loss.item())
                # ------------------------

                outer_loss.backward()
                self.optimizer.first_step(zero_grad=True)

                # outer_loss2, results2 = self.get_outer_loss(batch, perturbation_radius, 
                #                                         adversarial_lr, adversarial_steps)
                # outer_loss2.backward()
                # self.optimizer.second_step(zero_grad=True)
                yield results

                num_batches += 1

    def evaluate(self, dataloader, max_batches=500, verbose=True, **kwargs):
        mean_outer_loss, mean_accuracy, count = 0., 0., 0
        with tqdm(total=max_batches, disable=not verbose, **kwargs) as pbar:
            for results in self.evaluate_iter(dataloader, max_batches=max_batches):
                pbar.update(1)
                count += 1
                mean_outer_loss += (results['mean_outer_loss']
                    - mean_outer_loss) / count
                postfix = {'loss': '{0:.4f}'.format(mean_outer_loss)}
                if 'accuracies_after' in results:
                    mean_accuracy += (np.mean(results['accuracies_after'])
                        - mean_accuracy) / count
                    postfix['accuracy'] = '{0:.4f}'.format(mean_accuracy)
                pbar.set_postfix(**postfix)

        mean_results = {'mean_outer_loss': mean_outer_loss}
        if 'accuracies_after' in results:
            mean_results['accuracies_after'] = mean_accuracy

        return mean_results

    def evaluate_iter(self, dataloader, max_batches=500, perturbation_radius=0.05, 
               adversarial_lr=0.001, adversarial_steps=10):
        num_batches = 0
        self.model.eval()
        while num_batches < max_batches:
            for batch in dataloader:
                if num_batches >= max_batches:
                    break

                batch = tensors_to_device(batch, device=self.device)
                _, results = self.get_outer_loss(batch, perturbation_radius, adversarial_lr, adversarial_steps)
                yield results

                num_batches += 1

MAML = ModelAgnosticMetaLearning

class FOMAML(ModelAgnosticMetaLearning):
    def __init__(self, model, optimizer=None, step_size=0.1,
                 learn_step_size=False, per_param_step_size=False,
                 num_adaptation_steps=1, scheduler=None,
                 loss_function=F.cross_entropy, device=None):
        super(FOMAML, self).__init__(model, optimizer=optimizer, first_order=True,
            step_size=step_size, learn_step_size=learn_step_size,
            per_param_step_size=per_param_step_size,
            num_adaptation_steps=num_adaptation_steps, scheduler=scheduler,
            loss_function=loss_function, device=device)
