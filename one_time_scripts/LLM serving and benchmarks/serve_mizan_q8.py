import subprocess
import time
import modal

APP_NAME = "mizan-v3-heavy-server"
PORT = 8080
MODEL_REPO = "Nimruz/Mizan-v3-3B-GGUF"
# Heavy 8-bit calibrated file (3.1 GB) for maximum GGUF accuracy:
MODEL_FILE = "mizan-v3-3b-Q8_0.gguf"

app = modal.App(APP_NAME)

# Persistent volume so cold starts never re-download the 3.1 GB weights
model_volume = modal.Volume.from_name("mizan-weights-vol", create_if_missing=True)

# Pull official CUDA llama-server image and add fast HF downloader
image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.11")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

@app.cls(
    image=image,
    gpu="L4",  # Change to "T4" if you prefer the $0.59/hr GPU
    volumes={"/models": model_volume},
    min_containers=0,       # Scale to zero when not in use ($0 idle cost)
    scaledown_window=10,    # Shut down GPU 60 seconds after your last request
    timeout=600,
)
@modal.concurrent(max_inputs=16)  # Allow 16 parallel requests on a single GPU
class MizanServer:
    @modal.web_server(port=PORT, startup_timeout=300)
    def serve(self):
        import os
        from huggingface_hub import hf_hub_download

        model_path = f"/models/{MODEL_FILE}"
        if not os.path.exists(model_path):
            print(f"Downloading {MODEL_FILE} to persistent volume...")
            hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                local_dir="/models",
            )
            model_volume.commit()

        # Launch llama-server on all GPU layers (-ngl 99) with parallel slots
        cmd = [
            "/app/llama-server",
            "-m", model_path,
            "--host", "0.0.0.0",
            "--port", str(PORT),
            "-c", "16384",
            "-b", "8192",
            "-ub", "8192",      # Must cover your longest single input record
            "-ngl", "99",       # Offload 100% of layers to L4/T4 GPU
            "--parallel", "4",  # Process 4 requests simultaneously
        ]
        print("Starting llama-server:", " ".join(cmd))
        subprocess.Popen(cmd)
