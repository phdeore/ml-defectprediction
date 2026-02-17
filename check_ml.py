import sys
import platform
import torch
import tensorflow as tf

def validate_environment():
    print("--- Machine Learning Environment Check ---")
    
    # 1. System Info
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"Processor: {platform.processor()}")
    print(f"Machine Arch: {platform.machine()}")
    
    if platform.machine() != "arm64":
        print("⚠️ WARNING: You are running an x86 version of Python via Rosetta.")
        print("For best ML performance, use a native arm64 Python installation.")
    else:
        print("✅ Success: Running native Apple Silicon (arm64) Python.")

    print("-" * 40)

    # 2. PyTorch Check
    print("Checking PyTorch...")
    if torch.backends.mps.is_available():
        mps_device = torch.device("mps")
        x = torch.ones(1, device=mps_device)
        print(f"✅ PyTorch: MPS (GPU) is AVAILABLE.")
        print(f"   Tensor on GPU: {x}")
    else:
        print("❌ PyTorch: MPS (GPU) not found. Check macOS version (12.3+) and torch version.")

    print("-" * 40)

    # 3. TensorFlow Check
    print("Checking TensorFlow...")
    gpu_devices = tf.config.list_physical_devices('GPU')
    if len(gpu_devices) > 0:
        print(f"✅ TensorFlow: GPU is AVAILABLE.")
        print(f"   Detected devices: {gpu_devices}")
    else:
        print("❌ TensorFlow: GPU not found. Ensure 'tensorflow-metal' is installed.")

if __name__ == "__main__":
    validate_environment()
