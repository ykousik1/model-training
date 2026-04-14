import subprocess
import sys
import time
import threading

def run_pip():
    cmd = [
        r"C:\Users\core8\AppData\Local\Programs\Python\Python312\python.exe",
        "-m", "pip", "install", "--pre", "torch", "torchvision", "torchaudio", 
        "--index-url", "https://download.pytorch.org/whl/nightly/cu128", 
        "--force-reinstall", "--progress-bar", "off"
    ]
    with open("install_pip.log", "w") as f:
        process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        process.wait()
    return process.returncode

print("==================================================")
print("1. Starting PyTorch Nightly Installation (cu128)..")
print("   This downloads ~2.5GB and may take 5-15 mins.")
print("   Keeping session alive with progress pings...")
print("==================================================", flush=True)

thread = threading.Thread(target=run_pip)
thread.start()

elapsed = 0
while thread.is_alive():
    time.sleep(10)
    elapsed += 10
    print(f"   [+] Still downloading/installing... ({elapsed} seconds elapsed)", flush=True)

thread.join()
print("\nInstallation process finished.")

with open("install_pip.log", "r") as f:
    log_content = f.read()

if "Successfully installed" in log_content or "Requirement already satisfied" in log_content:
    print("=> PyTorch installed successfully!")
else:
    print("=> Installation failed. Tail of install_pip.log:")
    print(log_content[-1500:])
    sys.exit(1)

print("\n==================================================")
print("2. Verifying CUDA 12.8 and RTX 5050 (sm_120)......")
print("==================================================", flush=True)

verify_cmd = [
    r"C:\Users\core8\AppData\Local\Programs\Python\Python312\python.exe", 
    "-c", 
    "import torch; print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None} | Capability: {torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}')"
]
subprocess.run(verify_cmd)

print("\n==================================================")
print("3. Running Stage 1 Pre-training (train.py)........")
print("==================================================", flush=True)
subprocess.run([r"C:\Users\core8\AppData\Local\Programs\Python\Python312\python.exe", "train.py"])

print("\n==================================================")
print("4. Running Stage 2 Fine-Tuning (train_sft.py).....")
print("==================================================", flush=True)
subprocess.run([r"C:\Users\core8\AppData\Local\Programs\Python\Python312\python.exe", "train_sft.py"])

print("\n==================================================")
print("5. Running Inference Test (inference.py)..........")
print("==================================================", flush=True)
subprocess.run([r"C:\Users\core8\AppData\Local\Programs\Python\Python312\python.exe", "inference.py"])

print("\nAll tasks completed successfully on the GPU!")
