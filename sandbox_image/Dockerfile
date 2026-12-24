FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 sandbox && useradd --uid 1000 -g 1000 -M -d /workspace/.home sandbox \
    && mkdir -p /run/agentbox /opt/agentbox /workspace
COPY requirements.txt /opt/agentbox/
RUN python -m pip install --no-cache-dir -r /opt/agentbox/requirements.txt
COPY supervisor.py bridge.py files.py /opt/agentbox/
ENV HOME=/workspace/.home MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 IPYTHONDIR=/workspace/.home/ipython
WORKDIR /workspace
USER 1000:1000
ENTRYPOINT ["/usr/bin/tini","--"]
CMD ["python","-I","-u","/opt/agentbox/supervisor.py"]
