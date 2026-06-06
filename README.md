# Sistema de Reconocimiento Facial con OpenCV y LBPH

Sistema académico de reconocimiento biométrico facial que detecta e identifica personas en tiempo real usando aprendizaje automático, con interfaz web moderna.

---

## Tecnologías

| Componente | Tecnología |
|---|---|
| Detección de rostros | Haar Cascade (OpenCV) |
| Reconocimiento | LBPH (Local Binary Patterns Histograms) |
| Backend/API | FastAPI + Uvicorn |
| Frontend | HTML5, CSS3, JavaScript |
| Lenguaje | Python 3.8+ |

---

## Requisitos

- Python 3.8 o superior
- Cámara web funcional
- 4 GB RAM mínimo

---

## Instalación

```bash
# 1. Entrar a la carpeta del proyecto
cd proyecto_asistencia

# 2. (Recomendado) Crear entorno virtual
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Instalar dependencias
pip install -r requirements.txt
```

---

## Uso

### Paso 1 — Registrar personas

Ejecuta para cada persona que quieras registrar:

```bash
python registro.py
```

- Ingresa el nombre cuando se te solicite
- Se abrirá la cámara; presiona **ESPACIO** para capturar cada foto
- Necesitas 30 fotos por persona (varía ángulos e iluminación)
- Presiona **Q** para salir

Las fotos se guardan en `datos_rostros/{Nombre}/`.

### Paso 2 — Entrenar el modelo

```bash
python entrenar.py
```

Lee todas las imágenes, extrae características y entrena el modelo LBPH.  
Genera los archivos `modelos/modelo_rostros.yml` y `modelos/label_map.pkl`.

### Paso 3 — Iniciar el servidor

```bash
python main.py
```

Abre en el navegador: **http://localhost:8000**

---

## Estructura del Proyecto

```
proyecto_asistencia/
├── registro.py          # Captura fotos con la webcam
├── entrenar.py          # Entrena el modelo LBPH
├── reconocer.py         # Clase de reconocimiento (usada por main.py)
├── main.py              # Servidor FastAPI
├── requirements.txt     # Dependencias Python
│
├── datos_rostros/       # Fotos capturadas (auto-creada)
│   ├── Juan/
│   └── Maria/
│
├── modelos/             # Modelos entrenados (auto-creada)
│   ├── modelo_rostros.yml
│   └── label_map.pkl
│
├── static/
│   └── index.html       # Interfaz web
│
└── logs/                # Archivos de registro (auto-creados)
```

---

## API REST

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Interfaz web principal |
| `GET` | `/api/video` | Stream de video MJPEG en vivo |
| `GET` | `/api/personas` | JSON con personas detectadas en la sesión |
| `DELETE` | `/api/personas` | Limpia el historial de detecciones |
| `POST` | `/api/subir-imagen` | Analiza una imagen subida |
| `GET` | `/api/estado` | Estado del sistema (modelo, cámara, etc.) |

---

## Algoritmo LBPH

**Local Binary Patterns Histograms** es un algoritmo clásico de reconocimiento facial:

1. **Dividir imagen**: La imagen del rostro se divide en regiones locales (celdas)
2. **Calcular patrón**: Para cada píxel, compara con sus 8 vecinos. Si vecino ≥ centro → bit 1, si no → bit 0. El resultado es un número de 8 bits
3. **Histograma**: Se construye un histograma de los patrones de cada celda
4. **Descriptor final**: La concatenación de todos los histogramas es el "descriptor" único del rostro
5. **Predicción**: Se compara el descriptor con los ejemplos de entrenamiento usando distancia Chi-cuadrado. A menor distancia, mayor similitud

**Ventajas**: Rápido, funciona sin GPU, robusto ante cambios de iluminación.

---

## Solución de Problemas

**Error: "No se pudo abrir la cámara"**  
- Verifica que ninguna otra aplicación use la cámara (Zoom, Meet, etc.)
- En macOS: Ajustes del Sistema > Privacidad > Cámara → permitir Python/Terminal

**Error: "Modelo no encontrado"**  
- Ejecuta primero `python registro.py` y luego `python entrenar.py`

**Error: "No module named cv2.face"**  
- Desinstala opencv-python e instala solo opencv-contrib-python:
  ```bash
  pip uninstall opencv-python opencv-contrib-python
  pip install opencv-contrib-python
  ```

**Reconocimiento poco preciso**  
- Captura más fotos (intenta con 50 en lugar de 30)
- Varía los ángulos: frontal, 45° izquierda, 45° derecha, ligero arriba/abajo
- Asegúrate de buena iluminación al registrar y al reconocer

**Puerto 8000 ocupado**  
- Cambia el puerto en `main.py`: `PORT = 8001`
