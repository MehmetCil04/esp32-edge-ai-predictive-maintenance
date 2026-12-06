# Build from the repository root:  docker build -f edge-sim/Dockerfile .
FROM python:3.12-slim

WORKDIR /app
COPY edge-sim/requirements.txt edge-sim/requirements.txt
RUN pip install --no-cache-dir -r edge-sim/requirements.txt

COPY ml/signal_config.py ml/features.py ml/synth_data.py ml/
COPY ml/model/ ml/model/
COPY edge-sim/edge_device.py edge-sim/

CMD ["python", "edge-sim/edge_device.py"]
