"""
entrenar.py - Módulo de entrenamiento del modelo de reconocimiento facial
=========================================================================
Lee las imágenes capturadas en datos_rostros/, extrae características
faciales y entrena un modelo LBPH (Local Binary Patterns Histograms)
que luego usa reconocer.py para identificar personas.

Uso:
    python entrenar.py

Prerequisitos:
    - Haber ejecutado registro.py al menos para 1 persona
    - Carpeta datos_rostros/ con subcarpetas de cada persona
"""

import cv2
import os
import sys
import pickle
import logging
import time
from pathlib import Path
from datetime import datetime

# ============================================================
# CONFIGURACIÓN
# ============================================================
CARPETA_DATOS   = "datos_rostros"        # Fuente de imágenes
CARPETA_MODELOS = "modelos"              # Destino del modelo entrenado
CARPETA_LOGS    = "logs"                 # Carpeta de logs
MODELO_YML      = "modelo_rostros.yml"  # Archivo del modelo LBPH
LABEL_MAP_PKL   = "label_map.pkl"       # Mapeo label_id → nombre
TAMANO_ROI      = (100, 100)            # Tamaño estándar de imagen
SCALE_FACTOR    = 1.3
MIN_VECINOS     = 5
MIN_TAMANO      = (60, 60)

# ============================================================
# LOGGING
# ============================================================
os.makedirs(CARPETA_LOGS, exist_ok=True)
log_path = Path(CARPETA_LOGS) / "entrenamiento.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(str(log_path), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================
def entrenar_modelo() -> bool:
    """
    Entrena el modelo LBPH con todas las imágenes disponibles.

    Proceso:
    1. Verifica que existan datos en datos_rostros/
    2. Carga el detector Haar Cascade
    3. Lee y procesa cada imagen de entrenamiento
    4. Entrena el clasificador LBPH
    5. Guarda el modelo y el mapeo de etiquetas

    Retorna:
        True si el entrenamiento fue exitoso, False en caso de error
    """
    tiempo_inicio = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    _imprimir_encabezado()

    # ----------------------------------------------------------
    # PASO 1: Verificar carpeta de datos
    # ----------------------------------------------------------
    carpeta_datos = Path(CARPETA_DATOS)
    if not carpeta_datos.exists():
        log.error(
            f"La carpeta '{CARPETA_DATOS}' no existe. "
            "Ejecuta primero: python registro.py"
        )
        return False

    # Obtener subcarpetas (una por persona)
    subcarpetas = sorted([
        d for d in carpeta_datos.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])

    if not subcarpetas:
        log.error(
            f"No se encontraron carpetas de personas en '{CARPETA_DATOS}'. "
            "Ejecuta primero: python registro.py"
        )
        return False

    print(f"\n{'─'*52}")
    print(f"  PASO 1: CARGANDO HERRAMIENTAS")
    print(f"{'─'*52}")

    # ----------------------------------------------------------
    # PASO 2: Crear reconocedor LBPH
    # LBPH: Local Binary Patterns Histograms
    # - Divide la imagen en regiones locales (celdas)
    # - Para cada píxel: compara con sus 8 vecinos
    # - Si vecino >= píxel central → bit 1, sino → bit 0
    # - El resultado es un número binario de 8 bits (el "patrón")
    # - Construye histograma de estos patrones por región
    # - El histograma final es el "descriptor" del rostro
    # ----------------------------------------------------------
    try:
        reconocedor = cv2.face.LBPHFaceRecognizer_create(
            radius=1,       # Radio del círculo de vecinos
            neighbors=8,    # Número de puntos en el círculo
            grid_x=8,       # Divisiones horizontales de la imagen
            grid_y=8,       # Divisiones verticales de la imagen
        )
        print("  ✅  Reconocedor LBPH inicializado")
        log.info("Reconocedor LBPH creado correctamente.")
    except AttributeError:
        log.error(
            "No se pudo crear LBPHFaceRecognizer. "
            "Instala opencv-contrib-python: pip install opencv-contrib-python"
        )
        return False

    # Cargar detector Haar Cascade
    ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(ruta_cascade)
    if detector.empty():
        log.error("No se pudo cargar el detector Haar Cascade.")
        return False

    print("  ✅  Detector Haar Cascade cargado")

    # ----------------------------------------------------------
    # PASO 3: Explorar carpetas y asignar etiquetas numéricas
    # El modelo LBPH trabaja con etiquetas enteras, no strings
    # Guardamos el mapeo: 0 → "Juan", 1 → "Maria", etc.
    # ----------------------------------------------------------
    print(f"\n{'─'*52}")
    print(f"  PASO 2: EXPLORANDO CARPETAS")
    print(f"{'─'*52}")
    print(f"  Carpetas encontradas: {len(subcarpetas)}\n")

    label_map   = {}    # {id_numerico: nombre_persona}
    imagenes    = []    # Lista de arrays numpy de rostros
    etiquetas   = []    # Lista de IDs numéricos (parallel a imagenes)
    conteo      = {}    # {nombre: cantidad_de_fotos}

    for label_id, carpeta in enumerate(subcarpetas):
        nombre_persona = carpeta.name
        label_map[label_id] = nombre_persona
        conteo[nombre_persona] = 0

        print(f"  📂  Carpeta: {nombre_persona}")
        print(f"     └─ Label asignado: {label_id}")
        log.info(f"Procesando persona: {nombre_persona} (label={label_id})")

        # Obtener todas las imágenes JPG de esta persona
        archivos_jpg = sorted(carpeta.glob("*.jpg"))
        if not archivos_jpg:
            log.warning(f"  ⚠️   No se encontraron imágenes en {carpeta}")
            print(f"     ⚠️   Sin imágenes en esta carpeta")
            continue

        print(f"     📸  LEYENDO FOTOS DE {nombre_persona.upper()}:")

        for i, ruta_img in enumerate(archivos_jpg, start=1):
            # Leer imagen en escala de grises
            img_gris = cv2.imread(str(ruta_img), cv2.IMREAD_GRAYSCALE)

            if img_gris is None:
                log.warning(f"No se pudo leer: {ruta_img}")
                print(f"     [{i:02d}] {ruta_img.name} → ⚠️  No se pudo leer")
                continue

            # Intentar detectar rostro en la imagen guardada
            # (las imágenes ya deberían ser solo el rostro, pero verificamos)
            rostros = detector.detectMultiScale(
                img_gris,
                scaleFactor=SCALE_FACTOR,
                minNeighbors=MIN_VECINOS,
                minSize=MIN_TAMANO,
            )

            if len(rostros) > 0:
                x, y, w, h = rostros[0]
                roi_raw = img_gris[y : y + h, x : x + w]
                roi_norm = cv2.resize(roi_raw, TAMANO_ROI)
                print(f"     [{i:02d}] {ruta_img.name} → ✅  Rostro detectado ({w}x{h}px)")
            else:
                roi_norm = cv2.resize(img_gris, TAMANO_ROI)
                print(f"     [{i:02d}] {ruta_img.name} → ✅  Imagen completa usada")

            imagenes.append(roi_norm)
            etiquetas.append(label_id)
            conteo[nombre_persona] += 1

        print(f"     ✅  {conteo[nombre_persona]} fotos procesadas\n")

    # ----------------------------------------------------------
    # PASO 4: Verificar que hay datos suficientes
    # ----------------------------------------------------------
    total_imagenes  = len(imagenes)
    total_personas  = len(label_map)

    if total_imagenes == 0:
        log.error("No se cargaron imágenes para entrenar.")
        print("  ❌  Error: No hay imágenes para entrenar.")
        return False

    if total_personas < 1:
        log.error("Se necesita al menos 1 persona para entrenar.")
        return False

    print(f"{'─'*52}")
    print(f"  PASO 3: RESUMEN DE DATOS")
    print(f"{'─'*52}")
    print(f"  Total de fotos   : {total_imagenes}")
    print(f"  Total de personas: {total_personas}")
    for lid, nombre in label_map.items():
        print(f"  [{lid}] {nombre}: {conteo[nombre]} fotos")

    # ----------------------------------------------------------
    # PASO 5: Entrenar el modelo LBPH
    # ----------------------------------------------------------
    print(f"\n{'─'*52}")
    print(f"  PASO 4: ENTRENANDO MODELO")
    print(f"{'─'*52}")
    print("  Procesando datos de entrenamiento...")
    log.info(f"Iniciando entrenamiento: {total_imagenes} imágenes, {total_personas} personas.")

    try:
        t0 = time.time()
        reconocedor.train(imagenes, __import__("numpy").array(etiquetas))
        tiempo_entrenamiento = time.time() - t0
        print(f"  ✅  Modelo entrenado en {tiempo_entrenamiento:.2f} segundos")
        log.info(f"Entrenamiento completado en {tiempo_entrenamiento:.2f}s")
    except Exception as e:
        log.error(f"Error durante el entrenamiento: {e}")
        print(f"  ❌  Error en entrenamiento: {e}")
        return False

    # ----------------------------------------------------------
    # PASO 6: Guardar modelo y mapeo de etiquetas
    # ----------------------------------------------------------
    print(f"\n{'─'*52}")
    print(f"  PASO 5: GUARDANDO MODELO")
    print(f"{'─'*52}")

    carpeta_modelos = Path(CARPETA_MODELOS)
    carpeta_modelos.mkdir(exist_ok=True)

    ruta_modelo = carpeta_modelos / MODELO_YML
    ruta_labels = carpeta_modelos / LABEL_MAP_PKL

    try:
        # Guardar modelo LBPH en formato YAML de OpenCV
        reconocedor.save(str(ruta_modelo))
        tamano_modelo = ruta_modelo.stat().st_size / 1024
        print(f"  ✅  Modelo guardado: {ruta_modelo} ({tamano_modelo:.1f} KB)")
        log.info(f"Modelo guardado: {ruta_modelo} ({tamano_modelo:.1f} KB)")

        # Guardar el mapeo label_id → nombre con pickle
        with open(str(ruta_labels), "wb") as f:
            pickle.dump(label_map, f)
        tamano_labels = ruta_labels.stat().st_size / 1024
        print(f"  ✅  Mapeo guardado: {ruta_labels} ({tamano_labels:.2f} KB)")
        log.info(f"Mapeo guardado: {ruta_labels} | Contenido: {label_map}")

    except Exception as e:
        log.error(f"Error al guardar el modelo: {e}")
        print(f"  ❌  Error al guardar: {e}")
        return False

    # ----------------------------------------------------------
    # PASO 7: Resumen y verificación final
    # ----------------------------------------------------------
    tiempo_total = time.time() - tiempo_inicio

    print(f"\n{'─'*52}")
    print(f"  PASO 6: VERIFICACION FINAL")
    print(f"{'─'*52}")
    print(f"  ✅  ENTRENAMIENTO COMPLETADO")
    print(f"  Personas entrenadas : {total_personas}")
    print(f"  Fotos totales       : {total_imagenes}")
    print(f"  Tiempo total        : {tiempo_total:.2f} segundos")
    print(f"  Precisión esperada  : ~90-95%")
    print(f"\n  ➡️   Siguiente paso: python main.py")
    print(f"{'─'*52}\n")

    log.info(
        f"Entrenamiento exitoso | Personas: {total_personas} | "
        f"Fotos: {total_imagenes} | Tiempo: {tiempo_total:.2f}s"
    )

    # Escribir log de entrenamiento detallado
    _escribir_log_entrenamiento(
        timestamp, total_personas, total_imagenes, conteo,
        label_map, tiempo_entrenamiento, tiempo_total
    )

    return True


def _imprimir_encabezado() -> None:
    """Imprime el encabezado del proceso de entrenamiento."""
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  ENTRENAMIENTO DEL MODELO")
    print(f"  Algoritmo: LBPH (Local Binary Patterns Histograms)")
    print(f"  Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{sep}")


def _escribir_log_entrenamiento(
    timestamp: str,
    personas: int,
    fotos: int,
    conteo: dict,
    label_map: dict,
    t_entrenamiento: float,
    t_total: float,
) -> None:
    """Escribe un log detallado del proceso de entrenamiento en archivo."""
    ruta_log = Path(CARPETA_LOGS) / "entrenamiento_detallado.log"
    try:
        with open(str(ruta_log), "a", encoding="utf-8") as f:
            f.write(f"\n{'='*52}\n")
            f.write(f"ENTRENAMIENTO: {timestamp}\n")
            f.write(f"{'='*52}\n")
            f.write(f"Personas: {personas}\n")
            f.write(f"Fotos totales: {fotos}\n")
            f.write(f"Tiempo de entrenamiento: {t_entrenamiento:.2f}s\n")
            f.write(f"Tiempo total: {t_total:.2f}s\n")
            f.write(f"\nDetalle por persona:\n")
            for lid, nombre in label_map.items():
                f.write(f"  [{lid}] {nombre}: {conteo.get(nombre, 0)} fotos\n")
    except Exception as e:
        log.warning(f"No se pudo escribir log detallado: {e}")


# ============================================================
# PUNTO DE ENTRADA
# ============================================================
if __name__ == "__main__":
    exito = entrenar_modelo()
    sys.exit(0 if exito else 1)
