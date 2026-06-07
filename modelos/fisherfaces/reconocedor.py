"""
ReconocedorFisherFaces - Reconocimiento en vivo usando FisherFaces
Target: 35-40 FPS en Mac M3
La confianza de FisherFaces es una distancia (menor = mejor).
"""
import cv2
import pickle
import logging
from pathlib import Path
from datetime import datetime

CARPETA_MODELOS  = "modelos_entrenados/fisherfaces"
UMBRAL_DISTANCIA = 1500.0   # FisherFaces retorna distancias euclidianas altas
TAMANO_ROI       = (100, 100)
SCALE_FACTOR     = 1.3
MIN_VECINOS      = 5
MIN_TAMANO       = (60, 60)

log = logging.getLogger(__name__)


class ReconocedorFisherFaces:

    def __init__(self, carpeta_modelos=CARPETA_MODELOS):
        self.carpeta_modelos = Path(carpeta_modelos)
        self.modelo          = None
        self.label_map       = {}
        self.detector        = None
        self.detecciones     = {}
        self._cargar()

    # ------------------------------------------------------------------
    def _cargar(self):
        ruta_yml = self.carpeta_modelos / "modelo_rostros.yml"
        ruta_pkl = self.carpeta_modelos / "label_map.pkl"

        if not ruta_yml.exists():
            raise FileNotFoundError(
                f"Modelo FisherFaces no encontrado: {ruta_yml}\n"
                "Entrena primero con la opción 2 → FisherFaces."
            )

        self.modelo = cv2.face.FisherFaceRecognizer_create()
        self.modelo.read(str(ruta_yml))

        with open(str(ruta_pkl), "rb") as f:
            self.label_map = pickle.load(f)

        ruta_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(ruta_cascade)

        log.info(f"Modelo FisherFaces listo | Personas: {list(self.label_map.values())}")

    # ------------------------------------------------------------------
    def _preprocesar(self, roi_gris):
        img = cv2.resize(roi_gris, TAMANO_ROI)
        img = cv2.equalizeHist(img)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img)

    # ------------------------------------------------------------------
    def _predecir(self, roi_gris) -> tuple:
        roi_proc = self._preprocesar(roi_gris)
        label_id, distancia = self.modelo.predict(roi_proc)

        # FisherFaces: distancia 0 = perfecto, mayor = menos similar
        # Convertimos a porcentaje de confianza (0-100%)
        confianza = max(0.0, 100.0 - (distancia / UMBRAL_DISTANCIA) * 100.0)
        confianza = min(confianza, 100.0)

        if distancia < UMBRAL_DISTANCIA:
            nombre = self.label_map.get(label_id, "Desconocido")
        else:
            nombre = "Desconocido"

        return nombre, round(confianza, 1), round(distancia, 1)

    # ------------------------------------------------------------------
    def reconocer_en_vivo(self):
        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            print("  Error: No se pudo abrir la cámara.")
            return

        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print(f"\n  Reconocimiento FisherFaces en vivo.")
        print(f"  Personas en modelo: {list(self.label_map.values())}")
        print(f"  Umbral distancia  : {UMBRAL_DISTANCIA:.0f}")
        print("  Presiona Q para salir\n")

        fps_contador = 0
        fps_tiempo   = datetime.now()
        fps_actual   = 0

        while True:
            ok, frame = cam.read()
            if not ok:
                break

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = self.detector.detectMultiScale(
                cv2.equalizeHist(gris), scaleFactor=SCALE_FACTOR,
                minNeighbors=MIN_VECINOS, minSize=MIN_TAMANO,
            )

            for (x, y, w, h) in rostros:
                roi = gris[y:y+h, x:x+w]
                nombre, confianza, distancia = self._predecir(roi)

                color    = (255, 165, 0) if nombre != "Desconocido" else (0, 0, 255)
                etiqueta = f"{nombre} {confianza:.1f}%"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x, y-th-10), (x+tw+4, y), color, -1)
                cv2.putText(frame, etiqueta, (x+2, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(frame, f"dist:{distancia:.0f}", (x, y+h+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 100), 1)

                if nombre != "Desconocido":
                    self.detecciones[nombre] = {
                        "confianza": confianza,
                        "hora"     : datetime.now().strftime("%H:%M:%S"),
                    }

            fps_contador += 1
            elapsed = (datetime.now() - fps_tiempo).total_seconds()
            if elapsed >= 1.0:
                fps_actual   = fps_contador
                fps_contador = 0
                fps_tiempo   = datetime.now()

            cv2.rectangle(frame, (0, 0), (360, 28), (20, 20, 60), -1)
            cv2.putText(frame,
                f"FisherFaces | FPS:{fps_actual} | umbral:{UMBRAL_DISTANCIA:.0f} | Q=Salir",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 220, 255), 1)

            cv2.imshow("Reconocimiento FisherFaces", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

        cam.release()
        cv2.destroyAllWindows()
        self._mostrar_resumen_sesion()

    # ------------------------------------------------------------------
    def reconocer_imagen(self, ruta: str) -> list:
        img = cv2.imread(str(ruta))
        if img is None:
            raise FileNotFoundError(f"No se pudo leer: {ruta}")

        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rostros = self.detector.detectMultiScale(
            cv2.equalizeHist(gris), scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_VECINOS, minSize=MIN_TAMANO,
        )
        resultados = []
        for (x, y, w, h) in rostros:
            roi = gris[y:y+h, x:x+w]
            nombre, confianza, distancia = self._predecir(roi)
            resultados.append({
                "nombre"   : nombre,
                "confianza": confianza,
                "distancia": distancia,
                "posicion" : (x, y, w, h),
            })
        return resultados

    # ------------------------------------------------------------------
    def procesar_frame(self, frame) -> tuple:
        """Interfaz compatible con el servidor web. Retorna (frame_anotado, resultados)."""
        if frame is None:
            return frame, []

        resultados = []
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostros = self.detector.detectMultiScale(
            cv2.equalizeHist(gris), scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_VECINOS, minSize=MIN_TAMANO,
        )

        for (x, y, w, h) in rostros:
            roi = gris[y:y+h, x:x+w]
            nombre, confianza, distancia = self._predecir(roi)

            color    = (255, 165, 0) if nombre != "Desconocido" else (0, 0, 255)
            etiqueta = f"{nombre} {confianza:.1f}%"

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y-th-10), (x+tw+4, y), color, -1)
            cv2.putText(frame, etiqueta, (x+2, y-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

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
                print(f"  ├─ {nombre}: {d['confianza']}% | {d['hora']}")
        else:
            print("\n  No se reconoció a nadie en la sesión.")
