# Aurora-on-Clore prebaked image (2026-07-23): all heavy downloads happen at
# BUILD time so the rented container downloads ~nothing at runtime (Clore
# hosts kill containers doing multi-GB post-boot pulls; registry pulls are
# tolerated -- every rental pulls the image).
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server \
    && mkdir -p /run/sshd && apt-get clean && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir microsoft-aurora eccodes boto3 huggingface_hub pandas pyarrow
# bake the Aurora v1.5 weights + static pickle into the image cache
RUN python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('ikwessel/aurora-1.5','aurora-0.25-v1.5-static.pickle'); \
from aurora import AuroraV1p5; m=AuroraV1p5(); m.load_checkpoint(); print('weights baked')"
