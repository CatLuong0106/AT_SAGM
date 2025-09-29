import torch
import gc
import psutil
import os

# First, let's check your current memory usage
def check_gpu_memory():
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        print(f"Reserved GPU memory: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
        print(f"Allocated GPU memory: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
        print(f"Free GPU memory: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved(0)) / 1024**3:.2f} GB")
    else:
        print("CUDA not available")

def clear_gpu_memory():
    """Clear GPU memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print("GPU memory cleared")
        check_gpu_memory()

# Memory-efficient training setup
def create_memory_efficient_dataloader(dataset, batch_size=32, num_workers=2):
    """Create memory-efficient dataloader"""
    # Reduce batch size if needed
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

# Debug version of your training loop
def debug_training_step(model, data_loader, optimizer, device):
    """Debug version with memory monitoring"""
    model.train()
    
    for batch_idx, (data, target) in enumerate(data_loader):
        print(f"\nBatch {batch_idx}:")
        check_gpu_memory()
        
        try:
            # Move data to device
            data, target = data.to(device), target.to(device)
            print(f"Data moved to device. Shape: {data.shape}")
            
            # Forward pass
            optimizer.zero_grad()
            output = model(data)
            print(f"Forward pass completed. Output shape: {output.shape}")
            
            # Calculate loss (example)
            loss = torch.nn.functional.cross_entropy(output, target)
            print(f"Loss calculated: {loss.item()}")
            
            # Backward pass
            loss.backward()
            print("Backward pass completed")
            
            # Update weights
            optimizer.step()
            print("Optimizer step completed")
            
            # Clean up
            del data, target, output, loss
            
        except RuntimeError as e:
            print(f"Error in batch {batch_idx}: {e}")
            check_gpu_memory()
            clear_gpu_memory()
            break
        
        # Break after first batch for debugging
        if batch_idx == 0:
            break

# Memory optimization settings
def optimize_memory_settings():
    """Apply memory optimization settings"""
    # Reduce memory fragmentation
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    
    # Enable memory-efficient attention if using transformers
    torch.backends.cuda.enable_flash_sdp(False)  # Disable flash attention if causing issues
    
    # Set environment variable for debugging
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    
    print("Memory optimization settings applied")

# Quick fixes to try
def quick_fixes():
    """Quick fixes for memory issues"""
    fixes = [
        "1. Reduce batch size (try 16, 8, or even 4)",
        "2. Use gradient accumulation instead of large batches",
        "3. Use mixed precision training (torch.cuda.amp)",
        "4. Reduce model size or use a smaller model",
        "5. Use gradient checkpointing",
        "6. Clear cache between batches: torch.cuda.empty_cache()",
        "7. Use DataLoader with pin_memory=True and fewer workers",
        "8. Check if you're storing unnecessary variables in GPU memory"
    ]
    
    for fix in fixes:
        print(fix)

# Example of gradient accumulation (memory-efficient alternative to large batches)
def gradient_accumulation_training(model, data_loader, optimizer, device, 
                                 accumulation_steps=4, effective_batch_size=32):
    """Training with gradient accumulation"""
    model.train()
    
    for batch_idx, (data, target) in enumerate(data_loader):
        data, target = data.to(device), target.to(device)
        
        # Forward pass
        output = model(data)
        loss = torch.nn.functional.cross_entropy(output, target)
        
        # Scale loss by accumulation steps
        loss = loss / accumulation_steps
        loss.backward()
        
        # Update weights every accumulation_steps
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            
        # Clean up
        del data, target, output, loss

# Mixed precision training example
def mixed_precision_training(model, data_loader, optimizer, device):
    """Training with mixed precision to save memory"""
    scaler = torch.cuda.amp.GradScaler()
    model.train()
    
    for data, target in data_loader:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        
        # Use autocast for forward pass
        with torch.cuda.amp.autocast():
            output = model(data)
            loss = torch.nn.functional.cross_entropy(output, target)
        
        # Scale loss and backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Clean up
        del data, target, output, loss

#if __name__ == "__main__":
    # Run diagnostics
    #print("=== GPU Memory Diagnostics ===")
    #check_gpu_memory()
    
    #print("\n=== Quick Fixes ===")
    #quick_fixes()
    
    #print("\n=== Memory Optimization ===")
    #optimize_memory_settings()


import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version (PyTorch reports): {torch.version.cuda}")
    print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
    print(f"cuDNN version (PyTorch reports): {torch.backends.cudnn.version()}")