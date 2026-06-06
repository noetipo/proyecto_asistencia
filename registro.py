"""
registro.py - Módulo de captura y registro de rostros
======================================================
Captura fotos del rostro de una persona usando la webcam,
detecta automáticamente el rostro en cada frame y las guarda
organizadas en carpetas para el entrenamiento del modelo.

Uso:
    python registro.py
"""

import cv2
import os
import sys
import logging
from pathlib import Path
from datetime import datetime

# ============================================================
# CONFIGURACIÓN GLOBAL (modificar según necesidad)
# ============================================================
CARPETA_DATOS   = "datos_rostros"   # Carpeta raíz de imágenes
CARPETA_LOGS    = "logs"            # Carpeta de logs
CANTIDAD_FOTOS  = 30                # Fotos a capturar por persona
SCALE_FACTOR    = 1.3               # Factor de escala del detector (>1.0)
MIN_VECINOS     = 5                 # Vecinos mínimos para confirmar rostro
MIN_TAMANO      = (80, 80)          # Tamaño mínimo del rostro en píxeles
TAMANO_GUARDADO = (100, 100)        # Tamaño estándar al guardar imagen

# ============================================================
# CONFIGURACIÓN DE LOGGING
# ============================================================
os.makedirs(CARPETA_LOGS, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            f"{CARPETA_LOGS}/registro.log", encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ============================================================
# FUNCIÓN PRINCIPAL DE REGISTRO
# ============================================================
def registrar_persona(nombre: str, cantidad_fotos: int = CANTIDAD_FOTOS) -> bool:
    """
    Registra el rostro de una persona capturando imágenes con la webcam.

    El proceso:
    1. Crea la carpeta datos_rostros/{nombre}/
    2. Abre la cámara web
    3. Detecta rostros en cada frame usando Haar Cascade
    4. Al presionar ESPACIO guarda la imagen del rostro detectado
    5. Termina al llegar a cantidad_fotos o al presionar Q

    Parámetros:
        nombre        : Nombre de la persona (se normaliza a Title Case)
        cantidad_fotos: Cuántas fotos capturar (default: 30)

    Retorna:
        True si se capturaron fotos exitosamente, False en caso de error
    """
    # Normalizar nombre: "juan" → "Juan", "JUAN PEREZ" → "Juan Perez"
    nombre = nombre.strip().title()
    if not nombre:
        log.error("El nombre no puede estar vacío.")
        return False

    # ----------------------------------------------------------
    # PASO 1: Crear carpeta de destino para las fotos
    # ----------------------------------------------------------
    carpeta_persona = Path(CARPETA_DATOS) / nombre
    carpeta_persona.mkdir(parents=True, exist_ok=True)
    log.info(f"Carpeta lista: {carpeta_persona}")

    # ----------------------------------------------------------
    # PASO 2: Cargar el detector de rostros Haar Cascade
    # Este archivo XML viene incluido con la instalación de OpenCV
    # Haar Cascade: algoritmo de detección basado en características
    # de tipo Haar (diferencias de intensidad entre regiones)
    # ----------------------------------------------------------
    ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(ruta_cascade)

    if detector.empty():
        log.error(
            "No se pudo cargar el detector Haar Cascade. "
            "Verifica la instalación de opencv-contrib-python."
        )
        return False

    log.info("Detector Haar Cascade cargado correctamente.")

    # ----------------------------------------------------------
    # PASO 3: Abrir cámara web
    # VideoCapture(0) = primera cámara disponible del sistema
    # ----------------------------------------------------------
    camara = cv2.VideoCapture(0)
    if not camara.isOpened():
        log.error(
            "No se pudo abrir la cámara. "
            "Verifica que esté conectada y no esté siendo usada por otra aplicación."
        )
        return False

    # Ajustar resolución de la cámara para mejor rendimiento
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    _mostrar_instrucciones(nombre, cantidad_fotos)
    log.info(f"Iniciando captura de {cantidad_fotos} fotos para: {nombre}")

    contador  = 0   # Número de fotos guardadas exitosamente
    frame_num = 0   # Frame actual (para logs)

    # ----------------------------------------------------------
    # PASO 4: Bucle principal de captura
    # ----------------------------------------------------------
    while contador < cantidad_fotos:
        ok, frame = camara.read()
        if not ok:
            log.warning("Error al leer frame de la cámara. Reintentando...")
            continue

        frame_num += 1

        # Convertir a escala de grises para la detección
        # (Haar Cascade trabaja en escala de grises)
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Ecualizar histograma para mejorar contraste (útil con poca luz)
        gris = cv2.equalizeHist(gris)

        # Detectar rostros en el frame
        rostros = detector.detectMultiScale(
            gris,
            scaleFactor=SCALE_FACTOR,   # Escala de reducción en cada pasada
            minNeighbors=MIN_VECINOS,   # Detectores que deben coincidir
            minSize=MIN_TAMANO,         # Tamaño mínimo del rostro
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        # ----------------------------------------------------------
        # Dibujar indicadores visuales en el frame
        # ----------------------------------------------------------
        for (x, y, w, h) in rostros:
            # Rectángulo verde alrededor del rostro
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Dimensiones del rostro detectado
            cv2.putText(
                frame, f"{w}x{h}px", (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
            )

        # Barra de estado superior
        texto_estado = f"Fotos: {contador}/{cantidad_fotos}  |  ESPACIO = Capturar  |  Q = Salir"
        cv2.putText(
            frame, texto_estado, (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
        )

        # Nombre de la persona registrada
        cv2.putText(
            frame, f"Persona: {nombre}", (10, 460),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2
        )

        # Barra de progreso en la parte inferior
        ancho_barra = int((contador / cantidad_fotos) * 620)
        cv2.rectangle(frame, (10, 468), (630, 478), (60, 60, 60), -1)       # Fondo
        cv2.rectangle(frame, (10, 468), (10 + ancho_barra, 478), (0, 220, 80), -1)  # Progreso

        # Mostrar ventana
        cv2.imshow(f"Registro de Rostros - {nombre}", frame)

        # Esperar tecla (1ms entre frames para no bloquear)
        tecla = cv2.waitKey(1) & 0xFF

        # ----------------------------------------------------------
        # ESPACIO: capturar foto si hay exactamente un rostro
        # ----------------------------------------------------------
        if tecla == ord(" "):
            if len(rostros) == 0:
                print("  ⚠️  No se detectó rostro. Acércate más a la cámara.")
                log.warning(f"Frame {frame_num}: Sin rostro detectado.")
                continue

            if len(rostros) > 1:
                print(f"  ⚠️  Se detectaron {len(rostros)} rostros. Solo uno a la vez.")
                log.warning(f"Frame {frame_num}: Múltiples rostros ({len(rostros)}).")
                continue

            # Extraer la Región de Interés (ROI) del rostro
            x, y, w, h = rostros[0]
            roi_gris = gris[y : y + h, x : x + w]

            # Redimensionar a tamaño estándar para entrenamiento uniforme
            roi_normalizado = cv2.resize(roi_gris, TAMANO_GUARDADO)

            # Guardar imagen como JPEG
            ruta_foto = carpeta_persona / f"{contador}.jpg"
            exito = cv2.imwrite(str(ruta_foto), roi_normalizado)

            if exito:
                contador += 1
                print(f"  📷 [{contador:02d}/{cantidad_fotos}] Foto guardada: {ruta_foto.name}")
                log.info(f"Foto {contador} guardada: {ruta_foto} ({w}x{h}px)")
            else:
                log.error(f"No se pudo guardar la foto en {ruta_foto}")

        # Q o ESC: salir antes de completar
        elif tecla == ord("q") or tecla == 27:
            print(f"\n  Captura interrumpida. Fotos guardadas: {contador}/{cantidad_fotos}")
            log.info(f"Registro interrumpido. Fotos guardadas: {contador}")
            break

    # ----------------------------------------------------------
    # PASO 5: Liberar recursos de cámara y ventanas
    # ----------------------------------------------------------
    camara.release()
    cv2.destroyAllWindows()

    # ----------------------------------------------------------
    # Resumen final
    # ----------------------------------------------------------
    _mostrar_resumen(nombre, contador, cantidad_fotos, str(carpeta_persona))

    log.info(f"Registro finalizado: {nombre} | Fotos: {contador}/{cantidad_fotos}")

    # Limpiar carpeta si quedó vacía
    if contador == 0:
        try:
            carpeta_persona.rmdir()
            log.info(f"Carpeta vacía eliminada: {carpeta_persona}")
        except OSError:
            pass

    return contador > 0


def _mostrar_instrucciones(nombre: str, cantidad: int) -> None:
    """Imprime instrucciones de uso antes de iniciar la captura."""
    sep = "=" * 52
    print(f"\n{sep}")
    print(f"  REGISTRANDO A: {nombre.upper()}")
    print(f"{sep}")
    print(f"  Necesitamos {cantidad} fotos de tu rostro\n")
    print("  Consejos para mejor reconocimiento:")
    print("    ✅  Buena iluminación (luz frontal)")
    print("    ✅  Mira directamente a la cámara")
    print("    ✅  Varía ángulos (izquierda, derecha, arriba, abajo)")
    print("    ✅  Incluye diferentes expresiones")
    print("    ✅  Mantén el rostro dentro del rectángulo verde\n")
    print("  Controles:")
    print("    ESPACIO → Capturar foto")
    print("    Q / ESC → Salir")
    print(f"{sep}\n")


def _mostrar_resumen(nombre: str, capturadas: int, total: int, carpeta: str) -> None:
    """Imprime el resumen de resultados al finalizar."""
    sep = "=" * 52
    print(f"\n{sep}")
    if capturadas == total:
        print(f"  ✅  {nombre} registrado correctamente!")
        print(f"  📁  Carpeta: {carpeta}")
        print(f"  📸  Fotos guardadas: {capturadas}/{total}")
        print(f"  ➡️   Siguiente paso: python entrenar.py")
    elif capturadas > 0:
        print(f"  ⚠️   Registro incompleto: {capturadas}/{total} fotos")
        print(f"  📁  Carpeta: {carpeta}")
        print("  Puedes volver a registrar para completar las fotos.")
    else:
        print("  ❌  No se capturó ninguna foto.")
        print("  Verifica que la cámara funcione correctamente.")
    print(f"{sep}\n")


# ============================================================
# PUNTO DE ENTRADA
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 52)
    print("  SISTEMA DE REGISTRO DE ROSTROS")
    print("  Fecha:", datetime.now().strftime("%Y-%m-%d %H:%M"))
    print("=" * 52)

    # Solicitar nombre al usuario
    nombre_input = input("\n  Nombre de la persona a registrar: ").strip()

    if not nombre_input:
        print("\n  ❌  Error: El nombre no puede estar vacío.")
        sys.exit(1)

    # Verificar si ya existe registro para esta persona
    carpeta = Path(CARPETA_DATOS) / nombre_input.strip().title()
    if carpeta.exists() and any(carpeta.iterdir()):
        fotos_existentes = len(list(carpeta.glob("*.jpg")))
        print(f"\n  ⚠️   Ya existen {fotos_existentes} fotos para '{nombre_input.title()}'.")
        respuesta = input("  ¿Agregar más fotos? (s/N): ").strip().lower()
        if respuesta != "s":
            print("  Registro cancelado.")
            sys.exit(0)

    # Iniciar el proceso de registro
    exito = registrar_persona(nombre_input)
    sys.exit(0 if exito else 1)
