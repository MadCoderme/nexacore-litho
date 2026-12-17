FROM node:22-slim AS frontend-builder

WORKDIR /web
COPY web/package.json ./
RUN npm install --no-audit --no-fund
COPY web ./
RUN npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# OpenCASCADE (build123d), trimesh, and Pillow runtime shared libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglu1-mesa \
    libxrender1 \
    libgomp1 \
    libglib2.0-0 \
    libexpat1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch first for smaller container footprint
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch>=2.2 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY .streamlit ./.streamlit
COPY configs ./configs
COPY src ./src
COPY app ./app
COPY scripts ./scripts
COPY artifacts ./artifacts
COPY --from=frontend-builder /web/dist ./web/dist

RUN pip install --no-cache-dir .

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8000/api/health || exit 1

CMD ["sh", "-c", "uvicorn b2_sim.web_api.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
