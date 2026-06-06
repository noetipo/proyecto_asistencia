"""
reconocer.py - Módulo de reconocimiento facial en tiempo real
=============================================================
Carga el modelo LBPH entrenado y reconoce personas tanto en
vivo (webcam) como desde archivos de imagen estáticos.

Uso como módulo (importado por main.py):
    from reconocer import ReconocedorFacial
    rec = ReconocedorFacial()
    frame_procesado, resultados = rec.procesar_frame(frame)

Uso directo (modo standalone):
    python reconocer.py
"""

import cv2
import pickle
import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

# ============================================================
# CONFIGURACIÓN
# ============================================================
CARPETA_MODELOS  = "modelos"
CARPETA_LOGS     = "logs"
MODELO_YML       = "modelo_rostros.yml"
LABEL_MAP_PKL    = "label_map.pkl"
UMBRAL_CONFIANZA = 80.0     # Distancia LBPH máxima para aceptar (menor = más estricto)
                             # LBPH retorna distancia: 0=perfecto, >80=desconocido
SCALE_FACTOR     = 1.3
MIN_VECINOS      = 5
MIN_TAMANO       = (60, 60)
TAMANO_ROI       = (100, 100)

# ============================================================
# LOGGING
# ============================================================
os.makedirs(CARPETA_LOGS, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(
            f"{CARPETA_LOGS}/reconocimiento.log", encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ============================================================
# CLASE PRINCIPAL
# ============================================================
class ReconocedorFacial:
    """
    Clase que encapsula la lógica de reconocimiento facial usando LBPH.

    Atributos:
        modelo    : Clasificador LBPH cargado desde archivo YML
        label_map : Diccionario {id_numerico: nombre_persona}
        detector  : Clasificador Haar Cascade para detección de rostros
        detecciones_sesion: Historial de detecciones de la sesión actual
        activo    : Si la cámara está capturando en este momento
    """

    def __init__(self):
        """
        Inicializa el reconocedor cargando el modelo, el mapeo de
        etiquetas y el detector de rostros.

        Lanza:
            FileNotFoundError : Si no existen los archivos del modelo
            RuntimeError      : Si falla la carga del modelo
        """
        self.modelo             = None
        self.label_map          = {}
        self.detector           = None
        self.detecciones_sesion = {}   # {nombre: {"confianza": float, "hora": str}}
        self.activo             = False
        self._camara            = None

        self._cargar_recursos()

    def _cargar_recursos(self) -> None:
        """Carga el modelo LBPH, el mapeo de etiquetas y el detector."""
        carpeta = Path(CARPETA_MODELOS)
        ruta_modelo = carpeta / MODELO_YML
        ruta_labels = carpeta / LABEL_MAP_PKL

        # Verificar que existen los archivos necesarios
        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"Modelo no encontrado: {ruta_modelo}\n"
                "Ejecuta primero: python entrenar.py"
            )
        if not ruta_labels.exists():
            raise FileNotFoundError(
                f"Mapeo de etiquetas no encontrado: {ruta_labels}\n"
                "Ejecuta primero: python entrenar.py"
            )

        # Cargar el reconocedor LBPH desde el archivo YML
        try:
            self.modelo = cv2.face.LBPHFaceRecognizer_create()
            self.modelo.read(str(ruta_modelo))
            log.info(f"Modelo LBPH cargado: {ruta_modelo}")
        except Exception as e:
            raise RuntimeError(f"Error al cargar modelo LBPH: {e}")

        # Cargar el mapeo {id_numerico: nombre}
        try:
            with open(str(ruta_labels), "rb") as f:
                self.label_map = pickle.load(f)
            log.info(f"Mapeo cargado: {self.label_map}")
        except Exception as e:
            raise RuntimeError(f"Error al cargar mapeo de etiquetas: {e}")

        # Cargar detector Haar Cascade
        ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(ruta_cascade)
        if self.detector.empty():
            raise RuntimeError("No se pudo cargar el detector Haar Cascade.")

        log.info(
            f"ReconocedorFacial listo | "
            f"Personas: {len(self.label_map)} | "
            f"Umbral: {UMBRAL_CONFIANZA}"
        )

    def procesar_frame(self, frame) -> tuple:
        """
        Detecta y reconoce rostros en un frame de video.

        Parámetros:
            frame: Imagen BGR de OpenCV (numpy array)

        Retorna:
            tuple(frame_anotado, lista_de_resultados)
            - frame_anotado : Frame con rectángulos y nombres dibujados
            - lista_resultados: Lista de dicts con datos de cada rostro detectado
              [{"nombre": str, "confianza": float, "posicion": (x,y,w,h)}]
        """
        if frame is None:
            return frame, []

        resultados = []

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gris = cv2.equalizeHist(gris)

        rostros = self.detector.detectMultiScale(
            gris,
            scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_VECINOS,
            minSize=MIN_TAMANO,
        )

        for (x, y, w, h) in rostros:
            roi_norm = cv2.resize(gris[y : y + h, x : x + w], TAMANO_ROI)

            # Predecir identidad con el modelo LBPH
            # predict() retorna: (label_id, distancia)
            # distancia: 0 = perfecto, valores mayores = menor similitud
            label_id, distancia = self.modelo.predict(roi_norm)

            # Convertir distancia a porcentaje de confianza (0-100%)
            # A menor distancia, mayor confianza
            confianza_pct = max(0.0, 100.0 - distancia)

            # Determinar si supera el umbral de aceptación
            if distancia < UMBRAL_CONFIANZA:
                nombre     = self.label_map.get(label_id, "Desconocido")
                color      = (0, 255, 0)    # Verde: reconocido
                etiqueta   = f"{nombre} ({confianza_pct:.1f}%)"
            else:
                nombre     = "Desconocido"
                color      = (0, 0, 255)    # Rojo: no reconocido
                etiqueta   = f"Desconocido ({confianza_pct:.1f}%)"

            # --------------------------------------------------
            # Dibujar anotaciones en el frame
            # --------------------------------------------------
            # Rectángulo alrededor del rostro
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Fondo oscuro para la etiqueta (mejor legibilidad)
            (tw, th), _ = cv2.getTextSize(
                etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                frame,
                (x, y - th - 12),
                (x + tw + 4, y),
                color, -1
            )
            cv2.putText(
                frame, etiqueta, (x + 2, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )

            # Guardar resultado
            resultado = {
                "nombre"    : nombre,
                "confianza" : round(confianza_pct, 1),
                "distancia" : round(float(distancia), 2),
                "posicion"  : (int(x), int(y), int(w), int(h)),
                "hora"      : datetime.now().strftime("%H:%M:%S"),
            }
            resultados.append(resultado)

            # Registrar en el historial de la sesión
            if nombre != "Desconocido":
                self._registrar_deteccion(nombre, confianza_pct)

        return frame, resultados

    def _registrar_deteccion(self, nombre: str, confianza: float) -> None:
        """Actualiza el historial de detecciones de la sesión."""
        ahora = datetime.now().strftime("%H:%M:%S")
        if nombre not in self.detecciones_sesion:
            self.detecciones_sesion[nombre] = {
                "confianza" : round(confianza, 1),
                "hora"      : ahora,
                "conteo"    : 1,
            }
            log.info(f"Nueva detección: {nombre} ({confianza:.1f}%)")
        else:
            # Actualizar con el valor de confianza más reciente
            self.detecciones_sesion[nombre]["confianza"] = round(confianza, 1)
            self.detecciones_sesion[nombre]["hora"]      = ahora
            self.detecciones_sesion[nombre]["conteo"]   += 1

    def obtener_detecciones(self) -> dict:
        """
        Retorna el historial de todas las personas detectadas en la sesión.

        Retorna:
            dict: {nombre: {"confianza": float, "hora": str, "conteo": int}}
        """
        return dict(self.detecciones_sesion)

    def limpiar_detecciones(self) -> None:
        """Limpia el historial de detecciones de la sesión."""
        self.detecciones_sesion.clear()
        log.info("Historial de detecciones limpiado.")

    def reconocer_desde_imagen(self, ruta_imagen: str) -> list:
        """
        Analiza una imagen estática y reconoce los rostros presentes.

        Parámetros:
            ruta_imagen: Ruta al archivo de imagen (JPG, PNG, etc.)

        Retorna:
            Lista de resultados por cada rostro detectado:
            [{"nombre": str, "confianza": float, "posicion": tuple}]

        Lanza:
            FileNotFoundError: Si no existe el archivo de imagen
        """
        ruta = Path(ruta_imagen)
        if not ruta.exists():
            raise FileNotFoundError(f"Imagen no encontrada: {ruta_imagen}")

        frame = cv2.imread(str(ruta))
        if frame is None:
            raise ValueError(f"No se pudo leer la imagen: {ruta_imagen}")

        log.info(f"Analizando imagen: {ruta_imagen}")
        _, resultados = self.procesar_frame(frame)
        log.info(f"Rostros encontrados: {len(resultados)}")

        return resultados

    def reconocer_en_vivo(self) -> None:
        """
        Abre la cámara web y realiza reconocimiento en tiempo real
        mostrando el video con las anotaciones de identificación.
        (Modo standalone, no se usa cuando main.py sirve el stream)
        """
        self._camara = cv2.VideoCapture(0)
        if not self._camara.isOpened():
            log.error("No se pudo abrir la cámara.")
            return

        self._camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.activo = True

        log.info("Reconocimiento en vivo iniciado. Presiona Q para salir.")
        print("\n  Reconocimiento en vivo activo. Presiona Q para salir.\n")

        while self.activo:
            ok, frame = self._camara.read()
            if not ok:
                log.warning("Error al capturar frame.")
                break

            frame_anotado, resultados = self.procesar_frame(frame)

            # Información en pantalla
            cv2.putText(
                frame_anotado,
                f"Personas: {len(self.detecciones_sesion)} | Q=Salir",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
            )

            cv2.imshow("Reconocimiento Facial", frame_anotado)

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

        self._camara.release()
        cv2.destroyAllWindows()
        self.activo = False

        # Mostrar resumen de detecciones
        if self.detecciones_sesion:
            print("\n  Personas detectadas en esta sesión:")
            for nombre, datos in self.detecciones_sesion.items():
                print(
                    f"  - {nombre}: {datos['confianza']}% confianza | "
                    f"última vez: {datos['hora']} | "
                    f"apariciones: {datos['conteo']}"
                )
        else:
            print("\n  No se reconoció a ninguna persona en la sesión.")

    def liberar(self) -> None:
        """Libera la cámara si estaba abierta."""
        if self._camara and self._camara.isOpened():
            self._camara.release()
            self.activo = False
            log.info("Cámara liberada.")


# ============================================================
# PUNTO DE ENTRADA (modo standalone)
# ============================================================
if __name__ == "__main__":
    try:
        print("\n" + "=" * 52)
        print("  SISTEMA DE RECONOCIMIENTO FACIAL")
        print("  Modo: tiempo real (webcam)")
        print("=" * 52)

        reconocedor = ReconocedorFacial()
        reconocedor.reconocer_en_vivo()

    except FileNotFoundError as e:
        print(f"\n  ❌  Error: {e}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"\n  ❌  Error al inicializar: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n  Reconocimiento detenido por el usuario.")
        sys.exit(0)
