# Stage 1: build the React dashboard
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python API serving the model and the built dashboard
FROM python:3.12-slim
RUN useradd -m -u 1000 app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=app denialguard/ denialguard/
COPY --chown=app scripts/ scripts/
COPY --from=web --chown=app /web/dist frontend/dist
RUN mkdir -p artifacts data && chown -R app /app
USER app
# Train once at build time so the container starts instantly.
RUN python -m scripts.train && python -m scripts.eval_retrieval
EXPOSE 7860
# Render (and most hosts) pass the port in $PORT; default 7860 for local docker run.
CMD ["sh", "-c", "uvicorn denialguard.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
