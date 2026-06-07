"""
EntrenadorFaceRecognition - Entrenamiento con ResNet-34 (deep learning)
Usa la librería face_recognition (dlib). Preciso: 1-2min, 99%+
Las imágenes en datos_rostros/ son ROIs 100x100 ya recortadas.
"""
import cv2
import pickle
import json
import time
import logging
from pathlib import Path
from datetime import datetime

CARPETA_DATOS  = "datos_rostros"
CARPETA_SALIDA = "modelos_entrenados/facerecognition"
TAMANO_ROI     = (100, 100)

log = logging.getLogger(__name__)


class EntrenadorFaceRecognition:

    def __init__(self, carpeta_datos=CARPETA_DATOS, carpeta_salida=CARPETA_SALIDA):
        self.carpeta_datos  = Path(carpeta_datos)
        self.carpeta_salida = Path(carpeta_salida)
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)
        self.label_map            = {}
        self.tiempo_entrenamiento = 0.0
        self.total_imagenes       = 0
        self.encodings            = []
        self.etiquetas            = []

    # ------------------------------------------------------------------
    def _verificar_libreria(self):
        try:
            import face_recognition
            return face_recognition
        except ImportError:
            raise ImportError(
                "La librería 'face_recognition' no está instalada.\n"
                "Instala con: pip install face-recognition\n"
                "(Requiere dlib, puede tardar 10-15 minutos en compilar)"
            )

    # ------------------------------------------------------------------
    def entrenar(self) -> bool:
        print("\n" + "─" * 60)
        print("  ENTRENADOR FACE RECOGNITION (ResNet-34 Deep Learning)")
        print("─" * 60)

        fr = self._verificar_libreria()

        personas = sorted(
            [d for d in self.carpeta_datos.iterdir()
             if d.is_dir() and not d.name.startswith(".")]
        )
        if not personas:
            raise ValueError(
                f"No hay personas en '{self.carpeta_datos}'. Registra personas primero."
            )

        print(f"\n  Personas encontradas: {len(personas)}")
        print("  Modelo              : HOG (CPU) → más rápido en Mac M3")
        print("  Embeddings          : 128 dimensiones por rostro")
        print("\n  Extrayendo características (embeddings)...")
        print("  (Este proceso toma 1-2 minutos...)\n")

        t0 = time.time()
        encodings_totales = []
        etiquetas_totales = []

        for idx, carpeta in enumerate(personas):
            nombre = carpeta.name
            self.label_map[idx] = nombre
            fotos  = sorted(carpeta.glob("*.jpg"))
            exitosas = 0
            fallidas = 0

            print(f"  Procesando {nombre} ({len(fotos)} fotos):")

            for i, ruta in enumerate(fotos, 1):
                img_bgr = cv2.imread(str(ruta))
                if img_bgr is None:
                    fallidas += 1
                    continue

                # Convertir BGR → RGB (face_recognition usa RGB)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                h, w = img_rgb.shape[:2]
                # Ubicación forzada: la imagen completa ES el rostro (ya recortado)
                face_locations = [(0, w, h, 0)]  # (top, right, bottom, left)

                try:
                    encs = fr.face_encodings(img_rgb, known_face_locations=face_locations)
                    if encs:
                        encodings_totales.append(encs[0])
                        etiquetas_totales.append(idx)
                        exitosas += 1
                    else:
                        fallidas += 1
                except Exception:
                    fallidas += 1

                if i % 20 == 0 or i == len(fotos):
                    pct = int(exitosas / max(len(fotos), 1) * 20)
                    barra = "█" * pct + "░" * (20 - pct)
                    print(f"  [{barra}] {i}/{len(fotos)} | OK:{exitosas} ERR:{fallidas}")

            print(f"  └─ {nombre}: {exitosas} embeddings extraídos\n")

        self.tiempo_entrenamiento = time.time() - t0
        self.total_imagenes       = len(encodings_totales)
        self.encodings            = encodings_totales
        self.etiquetas            = etiquetas_totales

        if self.total_imagenes == 0:
            raise ValueError("No se pudo extraer ningún embedding. Verifica las imágenes.")

        self._guardar()
        self._mostrar_resumen()
        return True

    # ------------------------------------------------------------------
    def _guardar(self):
        datos = {
            "encodings" : self.encodings,
            "etiquetas" : self.etiquetas,
            "label_map" : self.label_map,
        }
        with open(str(self.carpeta_salida / "encodings.pkl"), "wb") as f:
            pickle.dump(datos, f)

        with open(str(self.carpeta_salida / "label_map.pkl"), "wb") as f:
            pickle.dump(self.label_map, f)

        metricas = {
            "modelo"              : "facerecognition",
            "fecha_entrenamiento" : datetime.now().isoformat(),
            "tiempo_total"        : round(self.tiempo_entrenamiento, 2),
            "total_imagenes"      : self.total_imagenes,
            "personas"            : list(self.label_map.values()),
            "parametros"          : {
                "model"     : "hog",
                "threshold" : 0.6,
                "embedding" : "128-D ResNet-34",
            },
            "fps_estimado"        : 28,
            "precision_estimada"  : "99%+",
        }
        with open(str(self.carpeta_salida / "metricas.json"), "w", encoding="utf-8") as f:
            json.dump(metricas, f, indent=2, ensure_ascii=False)

        print(f"\n  Archivos en {self.carpeta_salida}/")
        print("  ├─ encodings.pkl")
        print("  ├─ label_map.pkl")
        print("  └─ metricas.json")

    # ------------------------------------------------------------------
    def _mostrar_resumen(self):
        print("\n" + "═" * 60)
        print("  ENTRENAMIENTO FACE RECOGNITION COMPLETADO")
        print("═" * 60)
        print(f"  Personas    : {len(self.label_map)}")
        print(f"  Embeddings  : {self.total_imagenes} vectores 128-D")
        print(f"  Tiempo      : {self.tiempo_entrenamiento:.1f}s")
        print(f"  Precisión   : 99%+ (estimado)")
        print(f"  FPS vivo    : 25-30 (estimado)")
        print("═" * 60)
