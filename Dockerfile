FROM python:3.11-slim

# Librerías del sistema que necesita OpenCV
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODELO_YOLO=yolo11x.pt \
    OMP_NUM_THREADS=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

WORKDIR /app

COPY requirements.txt .
# ultralytics instala opencv-python (con GUI); se sustituye por la versión headless
RUN pip install -r requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install --force-reinstall --no-deps opencv-python-headless

COPY . .

# Descarga el modelo durante el build para que no se descargue en cada arranque
RUN python -c "from ultralytics import YOLO; YOLO('yolo11x.pt')"

CMD ["python", "bot_telegram.py"]
