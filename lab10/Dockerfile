# Optional: container for the Lab 10 service.  Build from lab10/:
#   docker build -t fashion-api .   &&   docker run -p 8000:8000 fashion-api
FROM python:3.11-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY model ./model
ENV LOG_DIR=/srv/logs
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
