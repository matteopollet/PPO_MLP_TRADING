# Environnement Linux reproductible : torch CPU + versions exactes de requirements.lock ; lance les tests par défaut.
FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# libgomp1 : OpenMP requis par LightGBM, absent de l'image slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.lock .
RUN pip install "$(grep '^torch==' requirements.lock)" --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.lock
COPY . .
CMD ["python", "-m", "pytest", "-q", "tests"]
