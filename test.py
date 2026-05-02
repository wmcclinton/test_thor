import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    device_id = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(device_id)
    total_mem = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)

    print(f"GPU ID: {device_id}")
    print(f"GPU Name: {device_name}")
    print(f"Total Memory: {total_mem:.2f} GB")

    # Test allocation
    x = torch.rand((1000, 1000), device='cuda')
    print("Successfully allocated tensor on GPU:", x.device)
else:
    print("No GPU detected.")