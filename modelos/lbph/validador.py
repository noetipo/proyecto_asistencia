"""
ValidadorLBPH - Validación con split 80/20 para LBPH
Calcula accuracy, precision, recall, F1 y matriz de confusión.
"""
import cv2
import numpy as np
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

CARPETA_DATOS    = "datos_rostros"
CARPETA_SALIDA   = "modelos_entrenados/lbph"
TAMANO_ROI       = (100, 100)
UMBRAL_CONFIANZA = 70.0

log = logging.getLogger(__name__)


class ValidadorLBPH:

    def __init__(self, carpeta_datos=CARPETA_DATOS, carpeta_salida=CARPETA_SALIDA):
        self.carpeta_datos  = Path(carpeta_datos)
        self.carpeta_salida = Path(carpeta_salida)
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)
        self.label_map  = {}
        self.resultados = {}

    # ------------------------------------------------------------------
    def _cargar_split(self, test_ratio=0.20):
        train_imgs, train_labels = [], []
        test_imgs, test_labels   = [], []

        personas = sorted(
            [d for d in self.carpeta_datos.iterdir()
             if d.is_dir() and not d.name.startswith(".")]
        )
        if not personas:
            raise ValueError("No hay personas registradas.")

        for idx, carpeta in enumerate(personas):
            nombre = carpeta.name
            self.label_map[idx] = nombre
            fotos = sorted(carpeta.glob("*.jpg"))
            n      = len(fotos)
            n_test = max(1, int(n * test_ratio))

            for i, ruta in enumerate(fotos):
                img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = cv2.equalizeHist(cv2.resize(img, TAMANO_ROI))

                if i < n - n_test:
                    train_imgs.append(img)
                    train_labels.append(idx)
                else:
                    test_imgs.append(img)
                    test_labels.append(idx)

        return (train_imgs, np.array(train_labels),
                test_imgs, np.array(test_labels))

    # ------------------------------------------------------------------
    def validar_precision(self) -> dict:
        print("\n" + "─" * 60)
        print("  VALIDACION LBPH  (split 80% train / 20% test)")
        print("─" * 60)

        train_imgs, train_labels, test_imgs, test_labels = self._cargar_split()

        print(f"\n  Train : {len(train_imgs)} imágenes")
        print(f"  Test  : {len(test_imgs)} imágenes")

        modelo = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=70.0
        )
        t0 = time.time()
        modelo.train(train_imgs, train_labels)
        t_entrena = time.time() - t0

        # Predecir
        pares, tiempos = [], []
        por_persona = defaultdict(lambda: {"correctas": 0, "total": 0, "conf": []})

        for img, label_real in zip(test_imgs, test_labels):
            t_p = time.time()
            label_pred, distancia = modelo.predict(img)
            tiempos.append((time.time() - t_p) * 1000)

            confianza = max(0.0, 100.0 - distancia)
            pred_ok   = label_pred if distancia < UMBRAL_CONFIANZA else -1
            nombre    = self.label_map.get(label_real, "?")

            acierto = (pred_ok == label_real)
            pares.append((label_real, pred_ok))
            por_persona[nombre]["total"]    += 1
            por_persona[nombre]["correctas"] += int(acierto)
            por_persona[nombre]["conf"].append(confianza)

        total      = len(test_imgs)
        correctas  = sum(1 for (r, p) in pares if r == p)
        accuracy   = correctas / total * 100 if total else 0
        t_pred_avg = sum(tiempos) / len(tiempos) if tiempos else 0

        # Métricas por persona
        metricas_p = {}
        n_clases   = len(self.label_map)

        for idx, nombre in self.label_map.items():
            tp = sum(1 for r, p in pares if r == idx and p == idx)
            fp = sum(1 for r, p in pares if r != idx and p == idx)
            fn = sum(1 for r, p in pares if r == idx and p != idx)

            prec   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1     = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            datos  = por_persona[nombre]
            acc_p  = datos["correctas"] / datos["total"] * 100 if datos["total"] else 0
            c_prom = sum(datos["conf"]) / len(datos["conf"]) if datos["conf"] else 0

            metricas_p[nombre] = {
                "fotos_test"          : datos["total"],
                "correctas"           : datos["correctas"],
                "accuracy"            : round(acc_p, 1),
                "precision"           : round(prec, 3),
                "recall"              : round(rec, 3),
                "f1"                  : round(f1, 3),
                "confianza_promedio"  : round(c_prom, 1),
                "tiempo_prediccion_ms": round(t_pred_avg, 1),
            }

        # Matriz de confusión
        matriz = [[0] * n_clases for _ in range(n_clases)]
        for r, p in pares:
            if 0 <= r < n_clases and 0 <= p < n_clases:
                matriz[r][p] += 1

        self.resultados = {
            "accuracy_total"          : round(accuracy, 1),
            "correctas"               : correctas,
            "total_test"              : total,
            "tiempo_entrenamiento_s"  : round(t_entrena, 2),
            "tiempo_prediccion_ms"    : round(t_pred_avg, 1),
            "por_persona"             : metricas_p,
            "matriz_confusion"        : matriz,
            "nombres"                 : list(self.label_map.values()),
        }

        self._mostrar()
        self._guardar()
        return self.resultados

    # ------------------------------------------------------------------
    def _mostrar(self):
        r = self.resultados
        print(f"\n{'═' * 60}")
        print(f"  RESULTADOS LBPH")
        print(f"{'═' * 60}")
        print(f"  Accuracy total  : {r['accuracy_total']}%  ({r['correctas']}/{r['total_test']})")
        print(f"  Tiempo entrena  : {r['tiempo_entrenamiento_s']}s")
        print(f"  Tiempo pred     : {r['tiempo_prediccion_ms']}ms")

        print(f"\n  {'Persona':<14} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7}")
        print(f"  {'─'*14} {'─'*7} {'─'*7} {'─'*7} {'─'*7}")
        for nombre, m in r["por_persona"].items():
            print(f"  {nombre:<14} {m['accuracy']:>6.1f}% {m['precision']:>7.3f}"
                  f" {m['recall']:>7.3f} {m['f1']:>7.3f}")

        nombres = r["nombres"]
        print(f"\n  Matriz de Confusión:")
        print(f"  {'':>12}", end="")
        for n in nombres:
            print(f"  {n[:8]:>8}", end="")
        print()
        for i, row in enumerate(r["matriz_confusion"]):
            print(f"  {nombres[i][:12]:>12}", end="")
            for v in row:
                print(f"  {v:>8}", end="")
            print()

    # ------------------------------------------------------------------
    def _guardar(self):
        metricas = {
            "modelo"           : "lbph",
            "fecha_validacion" : datetime.now().isoformat(),
            **self.resultados,
        }
        ruta = self.carpeta_salida / "metricas_validacion.json"
        with open(str(ruta), "w", encoding="utf-8") as f:
            json.dump(metricas, f, indent=2, ensure_ascii=False)
        print(f"\n  Métricas guardadas: {ruta}")
