# Ubuntu 24.04 + Python + PyTorch XPU (Intel Arc A750). Pass /dev/dri into the container.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 TZ=America/New_York
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip git cron tzdata ca-certificates \
        gpg wget && rm -rf /var/lib/apt/lists/*

# Intel GPU runtime (Level Zero + compute runtime) for the A750
RUN wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | gpg --dearmor -o /usr/share/keyrings/intel-graphics.gpg \
 && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu noble client" \
        > /etc/apt/sources.list.d/intel-gpu.list \
 && apt-get update && apt-get install -y --no-install-recommends \
        libze1 intel-level-zero-gpu intel-opencl-icd && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

WORKDIR /app
# Big, rarely-changing layers first so code changes rebuild in seconds
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/xpu
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
RUN mkdir -p src/tradeai && touch src/tradeai/__init__.py && pip install --no-cache-dir -e .
COPY . .

# Schedule (New York time): day replay 9:30, nightly retrain 17:00, Agent 2 Saturday 08:00
COPY docker/crontab /etc/cron.d/tradeai
RUN chmod 0644 /etc/cron.d/tradeai

CMD ["sh", "-c", "mkdir -p /data/logs && printenv | grep -E '^(ALPACA|TRADEAI|TZ|PATH)' > /etc/environment && chmod 600 /etc/environment && cron -f"]
