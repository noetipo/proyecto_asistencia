"""
ReconocedorFaceRecognition - Reconocimiento en vivo con deep learning
Usa embeddings 128-D de ResNet-34. Target: 25-30 FPS, 99%+ precisión.
"""
import cv2
import pickle
import numpy as np
import logging
from pathlib import Path
from datetime import datetime

CARPETA_MODELOS = "modelos_entrenados/facerecognition"
THRESHOLD       = 0.6   # Distancia euclidiana: < 0.6 = mismo individuo
SCALE_FACTOR    = 1.3
MIN_VECINOS     = 5
MIN_TAMANO      = (60, 60)

log = logging.getLogger(__name__)


class ReconocedorFaceRecognition:

    def __init__(self, carpeta_modelos=CARPETA_MODELOS, threshold=THRESHOLD):
        self.carpeta_modelos = Path(carpeta_modelos)
        self.threshold       = threshold
        self.label_map       = {}
        self.encodings       = []
        self.etiquetas       = []
        self.detector        = None
        self.detecciones     = {}
        self.fr              = None
        self._cargar()

    # ------------------------------------------------------------------
    def _cargar(self):
        try:
            import face_recognition
            self.fr = face_recognition
        except ImportError:
            raise ImportError(
                "Instala face_recognition: pip install face-recognition"
            )

        ruta_enc = self.carpeta_modelos / "encodings.pkl"
        if not ruta_enc.exists():
            raise FileNotFoundError(
                f"Encodings no encontrados: {ruta_enc}\n"
                "Entrena primero con la opción 2 → Face Recognition."
            )

        with open(str(ruta_enc), "rb") as f:
            datos = pickle.load(f)

        self.encodings  = datos["encodings"]
        self.etiquetas  = datos["etiquetas"]
        self.label_map  = datos["label_map"]

        ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(ruta_cascade)

        log.info(f"Face Recognition listo | Personas: {list(self.label_map.values())}")

    # ------------------------------------------------------------------
    def _identificar(self, img_rgb) -> list:
        h, w = img_rgb.shape[:2]
        face_locs  = self.fr.face_locations(img_rgb, model="hog")
        face_encs  = self.fr.face_encodings(img_rgb, face_locs)

        resultados = []
        for enc, loc in zip(face_encs, face_locs):
            distancias = self.fr.face_distance(self.encodings, enc)
            if len(distancias) == 0:
                resultados.append(("Desconocido", 0.0, 1.0, loc))
                continue

            idx_min    = int(np.argmin(distancias))
            dist_min   = float(distancias[idx_min])
            confianza  = round((1.0 - dist_min) * 100.0, 1)

            if dist_min < self.threshold:
                label_id = self.etiquetas[idx_min]
                nombre   = self.label_map.get(label_id, "Desconocido")
            else:
                nombre = "Desconocido"

            resultados.append((nombre, confianza, dist_min, loc))

        return resultados

    # ------------------------------------------------------------------
    def reconocer_en_vivo(self):
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            print("  Error: No se pudo abrir la cámara.")
            return

        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print(f"\n  Reconocimiento Face Recognition en vivo.")
        print(f"  Personas en modelo: {list(self.label_map.values())}")
        print(f"  Threshold         : {self.threshold}")
        print("  Presiona Q para salir\n")

        fps_contador = 0
        fps_tiempo   = datetime.now()
        fps_actual   = 0
        cache_res    = []   # Cache de resultados del frame anterior

        frame_idx = 0
        PROCESAR_CADA = 2   # Procesar 1 de cada 2 frames para mantener FPS

        while True:
            ok, frame = cam.read()
            if not ok:
                break

            frame_idx += 1

            if frame_idx % PROCESAR_CADA == 0:
                # Reducir resolución para procesar más rápido
                pequeño    = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                img_rgb    = cv2.cvtColor(pequeño, cv2.COLOR_BGR2RGB)
                cache_res  = self._identificar(img_rgb)

            # Dibujar resultados (escalados × 2)
            for (nombre, confianza, distancia, loc) in cache_res:
                top, right, bottom, left = loc
                top    = top    * 2
                right  = right  * 2
                bottom = bottom * 2
                left   = left   * 2

                color    = (0, 200, 0) if nombre != "Desconocido" else (0, 0, 200)
                etiqueta = f"{nombre} {confianza:.1f}%"

                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (left, top-th-10), (left+tw+4, top), color, -1)
                cv2.putText(frame, etiqueta, (left+2, top-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f"dist:{distancia:.3f}", (left, bottom+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 100), 1)

                if nombre != "Desconocido":
                    self.detecciones[nombre] = {
                        "confianza": confianza,
                        "distancia": distancia,
                        "hora"     : datetime.now().strftime("%H:%M:%S"),
                    }

            fps_contador += 1
            elapsed = (datetime.now() - fps_tiempo).total_seconds()
            if elapsed >= 1.0:
                fps_actual   = fps_contador
                fps_contador = 0
                fps_tiempo   = datetime.now()

            cv2.rectangle(frame, (0, 0), (380, 28), (20, 20, 60), -1)
            cv2.putText(frame,
                f"Face Recognition | FPS:{fps_actual} | thresh:{self.threshold} | Q=Salir",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 220, 255), 1)

            cv2.imshow("Reconocimiento Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

        cam.release()
        cv2.destroyAllWindows()
        self._mostrar_resumen_sesion()

    # ------------------------------------------------------------------
    def reconocer_imagen(self, ruta: str) -> list:
        img_bgr = cv2.imread(str(ruta))
        if img_bgr is None:
            raise FileNotFoundError(f"No se pudo leer: {ruta}")

        img_rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resultados = self._identificar(img_rgb)

        return [
            {
                "nombre"   : nombre,
                "confianza": confianza,
                "distancia": distancia,
                "posicion" : (left, top, right-left, bottom-top),
            }
            for nombre, confianza, distancia, (top, right, bottom, left) in resultados
        ]

    # ------------------------------------------------------------------
    def procesar_frame(self, frame) -> tuple:
        """Interfaz compatible con el servidor web. Retorna (frame_anotado, resultados)."""
        if frame is None:
            return frame, []

        # Reducir resolución para mantener FPS en el stream
        pequeño  = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        img_rgb  = cv2.cvtColor(pequeño, cv2.COLOR_BGR2RGB)
        detected = self._identificar(img_rgb)

        resultados = []
        for (nombre, confianza, distancia, loc) in detected:
            top, right, bottom, left = loc
            # Escalar coordenadas de vuelta a resolución original
            top    = top    * 2
            right  = right  * 2
            bottom = bottom * 2
            left   = left   * 2
            x, y, w, h = left, top, right - left, bottom - top

            color    = (0, 200, 0) if nombre != "Desconocido" else (0, 0, 200)
            etiqueta = f"{nombre} {confianza:.1f}%"

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (left, top-th-10), (left+tw+4, top), color, -1)
            cv2.putText(frame, etiqueta, (left+2, top-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if nombre != "Desconocido":
                prev = self.detecciones.get(nombre, {})
                self.detecciones[nombre] = {
                    "confianza": confianza,
                    "hora"     : datetime.now().strftime("%H:%M:%S"),
                    "conteo"   : prev.get("conteo", 0) + 1,
                }

            resultados.append({
                "nombre"   : nombre,
                "confianza": confianza,
                "posicion" : (x, y, w, h),
                "hora"     : datetime.now().strftime("%H:%M:%S"),
            })

        return frame, resultados

    def obtener_detecciones(self) -> dict:
        return dict(self.detecciones)

    def limpiar_detecciones(self) -> None:
        self.detecciones.clear()

    def liberar(self) -> None:
        pass

    # ------------------------------------------------------------------
    def _mostrar_resumen_sesion(self):
        if self.detecciones:
            print("\n  Personas reconocidas en esta sesión:")
            for nombre, d in self.detecciones.items():
                print(f"  ├─ {nombre}: {d['confianza']}% (dist={d['distancia']:.3f}) | {d['hora']}")
        else:
            print("\n  No se reconoció a nadie en la sesión.")
