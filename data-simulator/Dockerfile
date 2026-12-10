FROM python:3.11-slim

WORKDIR /app

# OS security updates + current pip (base image ships an older pip with known CVEs)
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade "pip>=26.1.2" "setuptools>=84.1.0" "wheel>=0.46.2" \
 && pip install --no-cache-dir -r requirements.txt

COPY simulate.py .

# Default: chạy 1 lần khi container start
# Override CMD khi cần thiết
ENTRYPOINT ["python", "simulate.py"]
CMD ["--help"]
