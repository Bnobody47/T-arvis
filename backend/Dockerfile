# One image for the API, the worker and maintenance commands.
FROM python:3.13-slim

# LibreOffice (about 400 MB) reads old .doc files. Leave it out with --build-arg WITH_LIBREOFFICE=0
ARG WITH_LIBREOFFICE=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-amh \
 && if [ "$WITH_LIBREOFFICE" = "1" ]; then apt-get install -y --no-install-recommends libreoffice-writer-nogui; fi \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/data
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY . .

RUN useradd --uid 10001 --create-home tarvis && mkdir -p /data/originals && chown -R tarvis /data
USER tarvis
EXPOSE 8000
CMD ["uvicorn", "tarvis.main:app", "--host", "0.0.0.0", "--port", "8000"]
