import sys
import os
import modal

app = modal.App("mizan-v3-bf16-fastapi")
model_volume = modal.Volume.from_name("mizan-bf16-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "safetensors",
        "huggingface_hub[hf_transfer]",
        "fastapi[standard]",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

@app.cls(
    image=image,
    gpu="L4",               # L4 has native bfloat16 Tensor Cores
    volumes={"/models": model_volume},
    secrets=[modal.Secret.from_name("mizan-auth")],
    min_containers=0,       # Scale to zero when idle
    scaledown_window=10,    # Turn off 60s after last request
    enable_memory_snapshot=True,
)
@modal.concurrent(max_inputs=8)
class MizanBF16:
    @modal.enter()
    def load_model(self):
        from huggingface_hub import snapshot_download

        target_dir = "/models/Mizan-v3-3B"
        if not os.path.exists(f"{target_dir}/model.safetensors"):
            snapshot_download(repo_id="Nimruz/Mizan-v3-3B", local_dir=target_dir)
            model_volume.commit()

        sys.path.insert(0, target_dir)
        from joint_schema_model import load_release_model

        self.model, self.processor = load_release_model(target_dir, device="cuda")

    @modal.fastapi_endpoint(method="POST", docs=True)
    def systemone(self, payload: dict, x_api_key: str = ""):
        from fastapi import HTTPException
        from joint_schema_model import systemone

        if os.environ.get("API_KEY") and x_api_key != os.environ.get("API_KEY"):
            raise HTTPException(status_code=401, detail="Invalid API key")

        return systemone(self.model, self.processor, payload)
