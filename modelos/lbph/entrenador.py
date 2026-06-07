"""
EntrenadorLBPH - Entrenamiento con Local Binary Patterns Histograms
Algoritmo clásico: rápido (~10-20s), precisión 70-80%
"""
import cv2
import numpy as np
import pickle
import json
import time
import logging
from pathlib import Path
from datetime import datetime

CARPETA_DATOS  = "datos_rostros"
CARPETA_SALIDA = "modelos_entrenados/lbph"
TAMANO_ROI     = (100, 100)

log = logging.getLogger(__name__)


class EntrenadorLBPH:

    def __init__(self, carpeta_datos=CARPETA_DATOS, carpeta_salida=CARPETA_SALIDA):
        self.carpeta_datos  = Path(carpeta_datos)
        self.carpeta_salida = Path(carpeta_salida)
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)
        self.label_map            = {}
        self.tiempo_entrenamiento = 0.0
        self.total_imagenes       = 0
        self.modelo               = None

    # ------------------------------------------------------------------
    def _cargar_imagenes(self):
        datos, etiquetas = [], []
        personas = sorted(
            [d for d in self.carpeta_datos.iterdir()
             if d.is_dir() and not d.name.startswith(".")]
        )
        if not personas:
            raise ValueError(
                f"No hay personas en '{self.carpeta_datos}'. Registra personas primero."
            )

        print(f"\n  Personas encontradas: {len(personas)}")
        for idx, carpeta in enumerate(personas):
            nombre = carpeta.name
            self.label_map[idx] = nombre
            fotos = sorted(carpeta.glob("*.jpg"))
            cargadas = 0
            for ruta in fotos:
                img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.equalizeHist(cv2.resize(img, TAMANO_ROI))
                datos.append(img)
                etiquetas.append(idx)
                cargadas += 1
            print(f"  ├─ {nombre}: {cargadas} imágenes")

        self.total_imagenes = len(datos)
        return datos, np.array(etiquetas)

    # ------------------------------------------------------------------
    def entrenar(self) -> bool:
        print("\n" + "─" * 60)
        print("  ENTRENADOR LBPH (Local Binary Patterns Histograms)")
        print("─" * 60)

        datos, etiquetas = self._cargar_imagenes()
        if self.total_imagenes == 0:
            raise ValueError("No se encontraron imágenes válidas.")

        print(f"\n  Total imágenes  : {self.total_imagenes}")
        print(f"  Total personas  : {len(self.label_map)}")
        print("\n  Parámetros LBPH:")
        print("  ├─ radius=1  (vecindario local)")
        print("  ├─ neighbors=8  (puntos circulares)")
        print("  ├─ grid_x=8, grid_y=8  (celdas de análisis)")
        print("  └─ threshold=70.0  (umbral de confianza)")

        self.modelo = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=70.0
        )

        print("\n  Entrenando... (estimado: 10-20 segundos)")
        t0 = time.time()
        self.modelo.train(datos, etiquetas)
        self.tiempo_entrenamiento = time.time() - t0

        print(f"  Completado en {self.tiempo_entrenamiento:.1f}s")
        self._guardar()
        self._mostrar_resumen()
        return True

    # ------------------------------------------------------------------
    def _guardar(self):
        self.modelo.save(str(self.carpeta_salida / "modelo_rostros.yml"))

        with open(str(self.carpeta_salida / "label_map.pkl"), "wb") as f:
            pickle.dump(self.label_map, f)

        metricas = {
            "modelo"              : "lbph",
            "fecha_entrenamiento" : datetime.now().isoformat(),
            "tiempo_total"        : round(self.tiempo_entrenamiento, 2),
            "total_imagenes"      : self.total_imagenes,
            "personas"            : list(self.label_map.values()),
            "parametros"          : {
                "radius": 1, "neighbors": 8,
                "grid_x": 8, "grid_y": 8, "threshold": 70.0,
            },
            "fps_estimado"        : 45,
            "precision_estimada"  : "70-80%",
        }
        with open(str(self.carpeta_salida / "metricas.json"), "w", encoding="utf-8") as f:
            json.dump(metricas, f, indent=2, ensure_ascii=False)

        print(f"\n  Archivos en {self.carpeta_salida}/")
        print("  ├─ modelo_rostros.yml")
        print("  ├─ label_map.pkl")
        print("  └─ metricas.json")

    # ------------------------------------------------------------------
    def _mostrar_resumen(self):
        print("\n" + "═" * 60)
        print("  ENTRENAMIENTO LBPH COMPLETADO")
        print("═" * 60)
        print(f"  Personas    : {len(self.label_map)}")
        print(f"  Imágenes    : {self.total_imagenes}")
        print(f"  Tiempo      : {self.tiempo_entrenamiento:.1f}s")
        print(f"  Precisión   : 70-80% (estimado)")
        print(f"  FPS vivo    : 40-50 (estimado)")
        print("═" * 60)
