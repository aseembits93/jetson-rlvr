FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel

RUN python3 -m pip install --break-system-packages --no-cache-dir 'opencv-python-headless==4.12.0.88' 'numpy==2.2.6'
RUN ninja --version && nvcc --version
WORKDIR /app
COPY starter.py /app/submission.py
ENV PYTHONUNBUFFERED=1
