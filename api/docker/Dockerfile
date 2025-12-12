FROM nvcr.io/nvidia/tensorrt:24.03-py3

WORKDIR /workspace

# System deps
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python deps
RUN pip install --no-cache-dir \
    "numpy<2" \
    fastapi \
    uvicorn \
    opencv-python-headless \
    pynvml \
    python-multipart

# Project files
COPY . .

# Expose API
EXPOSE 8000

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
