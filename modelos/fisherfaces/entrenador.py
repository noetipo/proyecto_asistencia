"""
EntrenadorFisherFaces - Entrenamiento con análisis discriminante lineal (LDA)
Algoritmo medio: 30-60s, precisión 85-90%
Requisito: mínimo 2 personas registradas.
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
CARPETA_SALIDA = "modelos_entrenados/fisherfaces"
TAMANO_ROI     = (100, 100)

log = logging.getLogger(__name__)


class EntrenadorFisherFaces:

    def __init__(self, carpeta_datos=CARPETA_DATOS, carpeta_salida=CARPETA_SALIDA):
        self.carpeta_datos  = Path(carpeta_datos)
        self.carpeta_salida = Path(carpeta_salida)
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)
        self.label_map            = {}
        self.tiempo_entrenamiento = 0.0
        self.total_imagenes       = 0
        self.modelo               = None

    # ------------------------------------------------------------------
    def _preprocesar(self, img_gris):
        img = cv2.resize(img_gris, TAMANO_ROI)
        img = cv2.equalizeHist(img)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        return img

    # ------------------------------------------------------------------
    def _cargar_imagenes(self):
        datos, etiquetas = [], []
        personas = sorted(
            [d for d in self.carpeta_datos.iterdir()
             if d.is_dir() and not d.name.startswith(".")]
        )
        if len(personas) < 2:
            raise ValueError(
                "FisherFaces requiere mínimo 2 personas.\n"
                f"Solo hay {len(personas)} persona(s) registrada(s).\n"
                "Registra al menos 2 personas antes de entrenar."
            )

        print(f"\n  Personas encontradas: {len(personas)}")
        conteo_por_persona = {}

        for idx, carpeta in enumerate(personas):
            nombre = carpeta.name
            self.label_map[idx] = nombre
            fotos = sorted(carpeta.glob("*.jpg"))
            cargadas = 0
            for ruta in fotos:
                img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = self._preprocesar(img)
                datos.append(img)
                etiquetas.append(idx)
                cargadas += 1
            conteo_por_persona[nombre] = cargadas
            print(f"  ├─ {nombre}: {cargadas} imágenes")

        # FisherFaces exige igual cantidad de muestras por clase
        min_fotos = min(conteo_por_persona.values())
        if len(set(conteo_por_persona.values())) > 1:
            print(f"\n  Balanceando dataset → {min_fotos} fotos por persona")
            datos_bal, etiquetas_bal = [], []
            conteo = {i: 0 for i in range(len(personas))}
            for img, label in zip(datos, etiquetas):
                if conteo[label] < min_fotos:
                    datos_bal.append(img)
                    etiquetas_bal.append(label)
                    conteo[label] += 1
            datos, etiquetas = datos_bal, etiquetas_bal

        self.total_imagenes = len(datos)
        return datos, np.array(etiquetas)

    # ------------------------------------------------------------------
    def entrenar(self) -> bool:
        print("\n" + "─" * 60)
        print("  ENTRENADOR FISHERFACES (LDA - Linear Discriminant Analysis)")
        print("─" * 60)

        datos, etiquetas = self._cargar_imagenes()
        if self.total_imagenes == 0:
            raise ValueError("No se encontraron imágenes válidas.")

        print(f"\n  Total imágenes  : {self.total_imagenes}")
        print(f"  Total personas  : {len(self.label_map)}")
        print("\n  Preprocesamiento: equalizeHist + CLAHE")
        print("  Algoritmo       : LDA (maximiza separación entre clases)")
        print("  Componentes     : automático (n_clases - 1)")

        self.modelo = cv2.face.FisherFaceRecognizer_create()

        print("\n  Entrenando... (estimado: 30-60 segundos)")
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
            "modelo"              : "fisherfaces",
            "fecha_entrenamiento" : datetime.now().isoformat(),
            "tiempo_total"        : round(self.tiempo_entrenamiento, 2),
            "total_imagenes"      : self.total_imagenes,
            "personas"            : list(self.label_map.values()),
            "parametros"          : {
                "preprocesamiento": "equalizeHist + CLAHE",
                "algoritmo"       : "LDA",
            },
            "fps_estimado"        : 38,
            "precision_estimada"  : "85-90%",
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
        print("  ENTRENAMIENTO FISHERFACES COMPLETADO")
        print("═" * 60)
        print(f"  Personas    : {len(self.label_map)}")
        print(f"  Imágenes    : {self.total_imagenes}")
        print(f"  Tiempo      : {self.tiempo_entrenamiento:.1f}s")
        print(f"  Precisión   : 85-90% (estimado)")
        print(f"  FPS vivo    : 35-40 (estimado)")
        print("═" * 60)
