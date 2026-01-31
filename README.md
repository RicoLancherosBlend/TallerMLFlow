# Taller MLflow + Docker

Un proyecto completo para aprender el ciclo de vida del Machine Learning utilizando MLflow y Docker en un taller practico de 2 horas.

## Descripcion General

Este proyecto demuestra como transformar datos en modelos desplegados, cubriendo:
- Entrenamiento de modelos con scikit-learn
- Seguimiento de experimentos con MLflow
- Registro y versionado de modelos
- Servicio de modelos via API REST
- Orquestacion con Docker Compose

## Conceptos de MLflow

### MLflow Tracking

MLflow Tracking es el componente para registrar y consultar experimentos de Machine Learning. Permite:

- **Parametros**: Registrar hiperparametros del modelo (ej: `n_estimators=100`)
- **Metricas**: Guardar metricas de rendimiento (ej: `accuracy`, `f1`, `precision`, `recall`)
- **Artefactos**: Almacenar archivos generados (modelos, graficas, datos)
- **Metadatos**: Capturar informacion del entorno de ejecucion

El servidor de tracking provee una interfaz web para visualizar y comparar experimentos.

### MLflow Model Registry

El Model Registry es un almacen centralizado para gestionar el ciclo de vida de modelos:

- **Registro**: Guardar modelos entrenados con nombre y version
- **Versionado**: Mantener historial de versiones del modelo
- **Alias**: Asignar etiquetas como "Staging" o "Production" a versiones especificas
- **Linaje**: Rastrear que experimento produjo cada modelo

En este proyecto, usamos el alias "Staging" para marcar modelos listos para pruebas.

### MLflow Model Serving

MLflow puede servir modelos como APIs REST:

- **Endpoint**: Expone `/invocations` para recibir predicciones
- **Formatos**: Acepta JSON o CSV como entrada
- **Estandarizacion**: Interfaz consistente independiente del framework de ML
- **Despliegue**: Facilita la transicion de experimento a produccion

## Prerequisitos

- Docker (version 20.10 o superior)
- Docker Compose (version 2.0 o superior)
- Git

Verificar instalacion:
```bash
docker --version
docker compose version
```

## Inicio Rapido

### Opcion 1: Stack Completo (Recomendado)

Ejecuta el servidor MLflow, entrena el modelo con registro, y sirve el modelo:

```bash
# Construir e iniciar todos los servicios
docker compose up --build

# En otra terminal, hacer predicciones
./predict.sh test.csv
```

Acceder a la interfaz MLflow: http://localhost:8000

### Opcion 2: Sin Registro (Simplificado)

Entrena y sirve el modelo sin usar el registro de MLflow:

```bash
# Construir e iniciar servicios
docker compose -f docker-compose-no-registry.yml up --build

# En otra terminal, hacer predicciones
./predict.sh test.csv
```

### Opcion 3: Solo Servidor MLflow

Inicia unicamente el servidor de tracking:

```bash
docker compose -f compose-server.yml up --build
```

Acceder a la interfaz: http://localhost:8000

## Estructura del Proyecto

```
TallerMLFlow/
├── Dockerfile                     # Imagen Docker con Python 3.11 + MLflow
├── docker-compose.yml             # Stack completo: server + train + serve
├── docker-compose-no-registry.yml # Simplificado: train + serve
├── compose-server.yml             # Solo servidor MLflow
├── requirements.txt               # Dependencias Python
├── clf-train.py                   # Entrenamiento sin registro
├── clf-train-registry.py          # Entrenamiento con registro y alias
├── runServer.sh                   # Inicia servidor MLflow
├── serveModel.sh                  # Sirve modelo via API REST
├── predict.sh                     # Realiza predicciones via curl
├── test.csv                       # Datos de prueba
└── README.md                      # Esta documentacion
```

## Uso Detallado

### Entrenamiento Manual

```bash
# Entrenar sin registro (guarda modelo localmente)
docker run --rm -v $(pwd):/usr/src/app mlflow-workshop \
    python clf-train.py --outputTestData

# Entrenar con registro (requiere servidor activo)
docker run --rm -v $(pwd):/usr/src/app --network host mlflow-workshop \
    python clf-train-registry.py http://localhost:8000
```

### Servir Modelo Manualmente

```bash
# Servir modelo local
./serveModel.sh clf-model

# Servir modelo desde registro
./serveModel.sh models:/clf-model@Staging
```

### Hacer Predicciones

```bash
# Usando el script
./predict.sh test.csv

# Usando curl directamente
curl -X POST http://localhost:1234/invocations \
    -H "Content-Type: text/csv" \
    --data-binary @test.csv
```

## Dataset

Este proyecto utiliza el dataset Wisconsin Breast Cancer de scikit-learn:
- **Muestras**: 569
- **Caracteristicas**: 30 (medidas de nucleos celulares)
- **Clases**: Maligno (1) vs Benigno (0)
- **Division**: 80% entrenamiento, 20% prueba

## Metricas del Modelo

El modelo registra las siguientes metricas:
- **Accuracy**: Proporcion de predicciones correctas
- **Precision**: Proporcion de positivos predichos que son correctos
- **Recall**: Proporcion de positivos reales detectados
- **F1-Score**: Media armonica de precision y recall

## Puertos

| Servicio | Puerto Externo | Puerto Interno | Descripcion |
|----------|----------------|----------------|-------------|
| MLflow Server | 8000 | 5000 | Interfaz web y API de tracking |
| Model Serving | 1234 | 1234 | API REST para predicciones |

## Solucion de Problemas

### El servidor no inicia
```bash
# Verificar si el puerto esta en uso
lsof -i :8000
lsof -i :1234

# Detener contenedores existentes
docker compose down
```

### Error de healthcheck
```bash
# Ver logs del servidor
docker compose logs server

# Reiniciar con build limpio
docker compose down
docker compose up --build
```

### Predicciones fallan
```bash
# Verificar que el modelo esta sirviendo
curl http://localhost:1234/health

# Ver logs del servicio
docker compose logs servemodel
```

### Limpiar todo
```bash
# Detener y eliminar contenedores, volumenes, e imagenes
docker compose down -v --rmi all

# Eliminar artefactos locales
rm -rf mlflow-artifact-root mlflow.db clf-model
```

## Referencias

- [Documentacion MLflow](https://mlflow.org/docs/latest/)
- [MLflow Docker](https://mlflow.org/docs/latest/ml/docker)
- [scikit-learn](https://scikit-learn.org/)
- [Tutorial Base](https://github.com/mtpatter/mlflow-tutorial)
# TallerMLFlow
