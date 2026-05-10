FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app and model files
COPY app.py .
COPY best_model.pkl .
COPY scaler.pkl .
COPY feature_columns.pkl .

# Expose port
EXPOSE 8000

# Launch API
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]