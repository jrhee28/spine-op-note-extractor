# Spine Coder web app. Build: docker build -t spine-coder .   Run: see README, "Web app".
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DATA_DIR=/data COOKIE_SECURE=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
# Train the small local model at build time (a few seconds), so the slow free CPU never has to.
RUN python train_small_extractor.py
RUN useradd --create-home app && mkdir -p /data && chown -R app /data /srv
USER app
VOLUME /data
EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8080} --proxy-headers --forwarded-allow-ips='*'"]
