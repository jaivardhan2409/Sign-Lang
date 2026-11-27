# Use official Python 3.11 slim image
FROM python:3.11-slim

# Avoid interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Install required system dependencies for OpenCV and audio
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs as user ID 1000 by default
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy dependency definition and install
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-install the Argos Translate English->Hindi package so startup is instant
RUN python -c "\
import argostranslate.package; \
argostranslate.package.update_package_index(); \
available = argostranslate.package.get_available_packages(); \
pkg = next(filter(lambda x: x.from_code == 'en' and x.to_code == 'hi', available), None); \
if pkg: argostranslate.package.install_from_path(pkg.download()) \
"

# Copy the rest of the application
COPY --chown=user . .

# Ensure static directory exists for gTTS mp3 caching
RUN mkdir -p static

# Hugging Face Spaces listens on port 7860
EXPOSE 7860

# Run with gunicorn (1 worker + threads recommended for TensorFlow memory efficiency)
CMD ["gunicorn", "-b", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
