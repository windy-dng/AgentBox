FROM python:3.11-slim
WORKDIR /opt/agentbox
COPY pyproject.toml .
COPY src ./src
RUN python -m pip install --no-cache-dir .
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn","agentbox.api.app:app","--host","0.0.0.0","--port","8000","--workers","1"]
