FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel

RUN printf 'torch==2.10.0\n' > /tmp/torch-constraint.txt && python3 -m pip install --break-system-packages --no-cache-dir -c /tmp/torch-constraint.txt 'flashinfer-python==0.7.6'
RUN ninja --version && nvcc --version
WORKDIR /app
COPY starter.py /app/submission.py
ENV PYTHONUNBUFFERED=1
