"""
ValidadorFaceRecognition - Validación con split 80/20 para Face Recognition
Precisión esperada: 99%+. Usa embeddings 128-D.
"""
import cv2
import numpy as np
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

CARPETA_DATOS  = "datos_rostros"
CARPETA_SALIDA = "modelos_entrenados/facerecognition"
THRESHOLD      = 0.6

log = logging.getLogger(__name__)


class ValidadorFaceRecognition:

    def __init__(self, carpeta_datos=CARPETA_DATOS, carpeta_salida=CARPETA_SALIDA,
                 threshold=THRESHOLD):
        self.carpeta_datos  = Path(carpeta_datos)
        self.carpeta_salida = Path(carpeta_salida)
        self.carpeta_salida.mkdir(parents=True, exist_ok=True)
        self.threshold  = threshold
        self.label_map  = {}
        self.resultados = {}

    # ------------------------------------------------------------------
    def _verificar_libreria(self):
        try:
            import face_recognition
            return face_recognition
        except ImportError:
            raise ImportError("Instala: pip install face-recognition")

    # ------------------------------------------------------------------
    def _extraer_encoding(self, fr, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w    = img_rgb.shape[:2]
        locs    = [(0, w, h, 0)]
        encs    = fr.face_encodings(img_rgb, known_face_locations=locs)
        return encs[0] if encs else None

    # ------------------------------------------------------------------
    def validar_precision(self) -> dict:
        print("\n" + "─" * 60)
        print("  VALIDACION FACE RECOGNITION  (split 80% / 20%)")
        print("─" * 60)

        fr = self._verificar_libreria()

        personas = sorted(
            [d for d in self.carpeta_datos.iterdir()
             if d.is_dir() and not d.name.startswith(".")]
        )
        if not personas:
            raise ValueError("No hay personas registradas.")

        print(f"\n  Personas: {[d.name for d in personas]}")
        print("  Extrayendo embeddings de entrenamiento...")

        train_encs, train_labels = [], []
        test_encs, test_labels   = [], []
        test_ratio = 0.20

        for idx, carpeta in enumerate(personas):
            nombre = carpeta.name
            self.label_map[idx] = nombre
            fotos  = sorted(carpeta.glob("*.jpg"))
            n      = len(fotos)
            n_test = max(1, int(n * test_ratio))

            ok_train = ok_test = 0

            for i, ruta in enumerate(fotos):
                img = cv2.imread(str(ruta))
                if img is None:
                    continue
                enc = self._extraer_encoding(fr, img)
                if enc is None:
                    continue

                if i < n - n_test:
                    train_encs.append(enc)
                    train_labels.append(idx)
                    ok_train += 1
                else:
                    test_encs.append(enc)
                    test_labels.append(idx)
                    ok_test += 1

            print(f"  ├─ {nombre}: {ok_train} train / {ok_test} test")

        print(f"\n  Validando {len(test_encs)} muestras...")

        pares, tiempos = [], []
        por_persona = defaultdict(lambda: {"correctas": 0, "total": 0, "dist": []})

        for enc, label_real in zip(test_encs, test_labels):
            t_p = time.time()
            distancias = fr.face_distance(train_encs, enc)
            tiempos.append((time.time() - t_p) * 1000)

            idx_min  = int(np.argmin(distancias))
            dist_min = float(distancias[idx_min])

            pred_ok = train_labels[idx_min] if dist_min < self.threshold else -1
            nombre  = self.label_map.get(label_real, "?")

            acierto = (pred_ok == label_real)
            pares.append((label_real, pred_ok))
            por_persona[nombre]["total"]    += 1
            por_persona[nombre]["correctas"] += int(acierto)
            por_persona[nombre]["dist"].append(dist_min)

        total     = len(test_encs)
        correctas = sum(1 for r, p in pares if r == p)
        accuracy  = correctas / total * 100 if total else 0
        t_p_avg   = sum(tiempos) / len(tiempos) if tiempos else 0

        n_clases   = len(self.label_map)
        metricas_p = {}

        for idx, nombre in self.label_map.items():
            tp = sum(1 for r, p in pares if r == idx and p == idx)
            fp = sum(1 for r, p in pares if r != idx and p == idx)
            fn = sum(1 for r, p in pares if r == idx and p != idx)

            prec  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec   = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1    = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            datos = por_persona[nombre]
            acc_p = datos["correctas"] / datos["total"] * 100 if datos["total"] else 0
            d_avg = sum(datos["dist"]) / len(datos["dist"]) if datos["dist"] else 0

            metricas_p[nombre] = {
                "fotos_test"          : datos["total"],
                "correctas"           : datos["correctas"],
                "accuracy"            : round(acc_p, 1),
                "precision"           : round(prec, 3),
                "recall"              : round(rec, 3),
                "f1"                  : round(f1, 3),
                "distancia_promedio"  : round(d_avg, 4),
                "tiempo_prediccion_ms": round(t_p_avg, 1),
                "confianza_promedio"  : round((1 - d_avg) * 100, 1),
            }

        matriz = [[0] * n_clases for _ in range(n_clases)]
        for r, p in pares:
            if 0 <= r < n_clases and 0 <= p < n_clases:
                matriz[r][p] += 1

        self.resultados = {
            "accuracy_total"       : round(accuracy, 1),
            "correctas"            : correctas,
            "total_test"           : total,
            "threshold"            : self.threshold,
            "tiempo_prediccion_ms" : round(t_p_avg, 1),
            "por_persona"          : metricas_p,
            "matriz_confusion"     : matriz,
            "nombres"              : list(self.label_map.values()),
        }

        self._mostrar()
        self._guardar()
        return self.resultados

    # ------------------------------------------------------------------
    def _mostrar(self):
        r = self.resultados
        print(f"\n{'═' * 60}")
        print(f"  RESULTADOS FACE RECOGNITION")
        print(f"{'═' * 60}")
        print(f"  Accuracy total  : {r['accuracy_total']}%  ({r['correctas']}/{r['total_test']})")
        print(f"  Threshold       : {r['threshold']}")
        print(f"  Tiempo pred     : {r['tiempo_prediccion_ms']}ms")

        print(f"\n  {'Persona':<14} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Conf':>7}")
        print(f"  {'─'*14} {'─'*7} {'─'*7} {'─'*7} {'─'*7} {'─'*7}")
        for nombre, m in r["por_persona"].items():
            print(f"  {nombre:<14} {m['accuracy']:>6.1f}% {m['precision']:>7.3f}"
                  f" {m['recall']:>7.3f} {m['f1']:>7.3f} {m['confianza_promedio']:>6.1f}%")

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
            "modelo"           : "facerecognition",
            "fecha_validacion" : datetime.now().isoformat(),
            **self.resultados,
        }
        ruta = self.carpeta_salida / "metricas_validacion.json"
        with open(str(ruta), "w", encoding="utf-8") as f:
            json.dump(metricas, f, indent=2, ensure_ascii=False)
        print(f"\n  Métricas guardadas: {ruta}")
