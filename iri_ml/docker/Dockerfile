FROM python:3.10-slim

WORKDIR /app

# Install dependencies 
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


COPY requirements.txt requirements.txt

COPY . .


# Default command
CMD ["uvicorn", "scripts.serve:app", "--host", "0.0.0.0", "--ports", "8000"]

