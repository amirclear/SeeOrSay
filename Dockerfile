# docker build -t seeorsay .
# docker run --gpus all -v $PWD/data:/work/data -v $PWD/results:/work/results -v $PWD/checkpoints:/work/checkpoints seeorsay bash scripts/reproduce.sh
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 HF_HOME=/work/.hf
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt bitsandbytes pytest
COPY . .
RUN pip install --no-cache-dir -e .
CMD ["bash", "scripts/reproduce.sh"]
