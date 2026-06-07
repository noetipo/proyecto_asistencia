"""
registro_datos.py - Captura de fotos de personas para entrenamiento
Funciona para todos los modelos (LBPH, FisherFaces, Face Recognition)
"""
import cv2
import sys
import logging
from pathlib import Path
from datetime import datetime

CARPETA_DATOS = "datos_rostros"
TAMANO_ROI    = (100, 100)
SCALE_FACTOR  = 1.3
MIN_VECINOS   = 5
MIN_TAMANO    = (60, 60)
LAPLACIAN_MIN = 80.0    # Varianza mínima de Laplacian (nitidez)
BRIGHT_MIN    = 40
BRIGHT_MAX    = 220

log = logging.getLogger(__name__)


class CapturaProfesional:

    def __init__(self, carpeta_datos=CARPETA_DATOS):
        self.carpeta_datos = Path(carpeta_datos)
        self.detector = self._cargar_detector()

    # ------------------------------------------------------------------
    def _cargar_detector(self):
        ruta = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        det = cv2.CascadeClassifier(ruta)
        if det.empty():
            raise RuntimeError("No se pudo cargar el detector Haar Cascade.")
        return det

    # ------------------------------------------------------------------
    def _validar_calidad(self, roi_gris) -> tuple[bool, str]:
        h, w = roi_gris.shape[:2]
        if w < 60 or h < 60:
            return False, "Rostro muy pequeño. Acércate más."

        if w > 400 or h > 400:
            return False, "Rostro muy grande. Aléjate un poco."

        brillo = roi_gris.mean()
        if brillo < BRIGHT_MIN:
            return False, "Imagen muy oscura. Mejora la iluminación."
        if brillo > BRIGHT_MAX:
            return False, "Imagen sobreexpuesta. Reduce la luz."

        nitidez = cv2.Laplacian(roi_gris, cv2.CV_64F).var()
        if nitidez < LAPLACIAN_MIN:
            return False, f"Imagen borrosa (nitidez={nitidez:.0f}). Quieto."

        return True, "OK"

    # ------------------------------------------------------------------
    def _dibujar_overlay(self, frame, nombre, capturadas, objetivo, mensaje_error, modo_auto):
        h_frame, w_frame = frame.shape[:2]

        # Banner superior
        cv2.rectangle(frame, (0, 0), (w_frame, 50), (20, 20, 60), -1)
        cv2.putText(frame,
            f"REGISTRO: {nombre}  |  {capturadas}/{objetivo}",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 220, 255), 2)
        modo_txt = "AUTOMATICO" if modo_auto else "MANUAL (ESPACIO=capturar)"
        cv2.putText(frame, modo_txt,
            (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # Barra de progreso
        if objetivo > 0:
            pct = int((capturadas / objetivo) * (w_frame - 20))
            cv2.rectangle(frame, (10, h_frame - 20), (w_frame - 10, h_frame - 8), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, h_frame - 20), (10 + pct, h_frame - 8), (0, 200, 80), -1)

        # Mensaje de error
        if mensaje_error:
            cv2.rectangle(frame, (0, h_frame - 55), (w_frame, h_frame - 25), (0, 0, 180), -1)
            cv2.putText(frame, mensaje_error,
                (10, h_frame - 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Instrucciones laterales
        instrucciones = [
            "INSTRUCCIONES:",
            "1. Mira a la camara",
            "2. Gira: izq → centro → der",
            "3. Varia distancia",
            "4. Arriba/centro/abajo",
            "5. Distintas expresiones",
            "",
            "Q = Salir",
        ]
        for i, txt in enumerate(instrucciones):
            cv2.putText(frame, txt,
                (w_frame - 230, 70 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (220, 220, 100) if i == 0 else (200, 200, 200), 1)

        return frame

    # ------------------------------------------------------------------
    def capturar(self, nombre: str, cantidad: int = 100, modo_auto: bool = True) -> int:
        nombre = nombre.strip().title()
        if not nombre:
            print("  Error: nombre vacío.")
            return 0

        carpeta = self.carpeta_datos / nombre
        carpeta.mkdir(parents=True, exist_ok=True)

        existentes = len(list(carpeta.glob("*.jpg")))
        siguiente  = existentes
        capturadas = 0
        rechazadas = 0
        mensaje_error = ""

        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            print("  Error: No se pudo abrir la cámara.")
            return 0

        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print(f"\n  Capturando fotos de '{nombre}'")
        print(f"  Objetivo: {cantidad} fotos")
        print(f"  Modo: {'automático (5 FPS)' if modo_auto else 'manual (ESPACIO para capturar)'}")
        print("  Presiona Q para cancelar\n")

        frame_contador = 0
        CAPTURA_CADA_N_FRAMES = 6  # ~5 FPS si la cámara va a 30FPS

        while capturadas < cantidad:
            ok, frame = cam.read()
            if not ok:
                break

            gris   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gris_eq = cv2.equalizeHist(gris)

            rostros = self.detector.detectMultiScale(
                gris_eq, scaleFactor=SCALE_FACTOR,
                minNeighbors=MIN_VECINOS, minSize=MIN_TAMANO,
            )

            roi_valido = None
            for (x, y, w, h) in rostros:
                roi_raw = gris[y:y+h, x:x+w]
                valido, msg = self._validar_calidad(roi_raw)
                color = (0, 255, 100) if valido else (0, 100, 255)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, msg, (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                if valido and roi_valido is None:
                    roi_valido = cv2.resize(roi_raw, TAMANO_ROI)
                    mensaje_error = ""
                elif not valido:
                    mensaje_error = msg

            frame = self._dibujar_overlay(
                frame, nombre, capturadas, cantidad, mensaje_error, modo_auto
            )

            cv2.imshow(f"Registro: {nombre}", frame)
            tecla = cv2.waitKey(1) & 0xFF

            if tecla in (ord("q"), 27):
                print("  Captura cancelada por el usuario.")
                break

            # Capturar: automático o manual (ESPACIO)
            capturar_ahora = False
            if roi_valido is not None:
                if modo_auto and frame_contador % CAPTURA_CADA_N_FRAMES == 0:
                    capturar_ahora = True
                elif not modo_auto and tecla == ord(" "):
                    capturar_ahora = True

            if capturar_ahora and roi_valido is not None:
                ruta_img = carpeta / f"{siguiente}.jpg"
                cv2.imwrite(str(ruta_img), roi_valido)
                siguiente  += 1
                capturadas += 1
                print(f"  Foto {capturadas}/{cantidad} guardada", end="\r")
            elif not rostros.any() if len(rostros) > 0 else True:
                if len(rostros) == 0:
                    mensaje_error = "No se detecta rostro. Acércate a la cámara."

            if len(rostros) > 1:
                mensaje_error = "Múltiples rostros detectados. Quédate solo."

            frame_contador += 1

        cam.release()
        cv2.destroyAllWindows()

        calidad = (capturadas / max(capturadas + rechazadas, 1)) * 100
        print(f"\n\n  REGISTRO COMPLETADO")
        print(f"  Fotos capturadas : {capturadas}")
        print(f"  Rechazadas       : {rechazadas}")
        print(f"  Tasa de calidad  : {calidad:.0f}%")
        print(f"  Guardado en      : {carpeta}/")
        print(f"\n  Siguiente paso: Opción 2 → Entrenar modelo")

        return capturadas

    # ------------------------------------------------------------------
    def listar_personas(self) -> list:
        if not self.carpeta_datos.exists():
            return []
        return [
            {"nombre": d.name, "fotos": len(list(d.glob("*.jpg")))}
            for d in sorted(self.carpeta_datos.iterdir())
            if d.is_dir() and not d.name.startswith(".")
        ]


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    nombre = input("Nombre de la persona: ").strip()
    if nombre:
        cap = CapturaProfesional()
        cap.capturar(nombre, cantidad=100)
