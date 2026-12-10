# buster is end-of-life (no security updates); use the maintained slim base
FROM python:3.11-slim
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*
# Install python packages
COPY requirements.txt /tmp
RUN pip install -r /tmp/requirements.txt