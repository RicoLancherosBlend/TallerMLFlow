# Base image with Python 3.11
FROM python:3.11

# Set working directory inside container
WORKDIR /usr/src/app

# Copy requirements file first for better layer caching
COPY requirements.txt ./

# Install Python dependencies with increased timeout
RUN pip install --default-timeout=300 --no-cache-dir -r requirements.txt

# Copy all project files to the container
COPY . .

# Expose ports for MLflow server and model serving
EXPOSE 5000 1234
