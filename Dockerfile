FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Le modèle n'est pas versionné (models/ est dans .gitignore) :
# on l'entraîne pendant le build de l'image.
RUN python main.py

EXPOSE 8000
CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000"]
