"""
comparador.py - Compara los 3 modelos y genera tabla + gráficos
Lee los metricas_validacion.json de cada modelo entrenado/validado.
"""
import json
import logging
from pathlib import Path
from datetime import datetime

log = logging.getLogger(__name__)

RUTAS_METRICAS = {
    "LBPH"           : "modelos_entrenados/lbph/metricas_validacion.json",
    "FisherFaces"    : "modelos_entrenados/fisherfaces/metricas_validacion.json",
    "Face Rec"       : "modelos_entrenados/facerecognition/metricas_validacion.json",
}

RUTAS_ENTRENA = {
    "LBPH"           : "modelos_entrenados/lbph/metricas.json",
    "FisherFaces"    : "modelos_entrenados/fisherfaces/metricas.json",
    "Face Rec"       : "modelos_entrenados/facerecognition/metricas.json",
}

CARPETA_REPORTES = Path("reportes")


class Comparador:

    def __init__(self):
        CARPETA_REPORTES.mkdir(exist_ok=True)
        self.datos = {}

    # ------------------------------------------------------------------
    def _cargar_datos(self):
        self.datos = {}
        for nombre, ruta in RUTAS_METRICAS.items():
            p = Path(ruta)
            if p.exists():
                with open(str(p), encoding="utf-8") as f:
                    metricas = json.load(f)

                # Enriquecer con datos de entrenamiento
                ruta_e = Path(RUTAS_ENTRENA.get(nombre, ""))
                fps = 0
                t_entrena = metricas.get("tiempo_entrenamiento_s", 0)

                if ruta_e.exists():
                    with open(str(ruta_e), encoding="utf-8") as f:
                        ent = json.load(f)
                    fps       = ent.get("fps_estimado", 0)
                    t_entrena = ent.get("tiempo_total", t_entrena)

                self.datos[nombre] = {
                    "accuracy"        : metricas.get("accuracy_total", 0),
                    "fps"             : fps,
                    "t_entrena"       : t_entrena,
                    "t_pred"          : metricas.get("tiempo_prediccion_ms", 0),
                    "personas"        : metricas.get("nombres", []),
                    "correctas"       : metricas.get("correctas", 0),
                    "total"           : metricas.get("total_test", 0),
                    "fecha"           : metricas.get("fecha_validacion", ""),
                }

    # ------------------------------------------------------------------
    def comparar_todos(self):
        self._cargar_datos()

        if not self.datos:
            print("\n  No hay modelos validados todavía.")
            print("  Flujo sugerido:")
            print("  1. Registrar personas (opción 1)")
            print("  2. Entrenar un modelo  (opción 2)")
            print("  3. Validar el modelo   (opción 4)")
            print("  4. Volver aquí         (opción 5)")
            return

        self._tabla_comparativa()
        self._grafico_ascii()
        self._recomendaciones()
        self._guardar_reporte()

    # ------------------------------------------------------------------
    def _tabla_comparativa(self):
        print("\n" + "═" * 72)
        print("  COMPARACION DE MODELOS")
        print("═" * 72)
        print(f"\n  {'Modelo':<16} {'Accuracy':>9} {'FPS':>6} {'T.Entrena':>10} "
              f"{'T.Pred':>8} {'Correctas':>10}")
        print(f"  {'─'*16} {'─'*9} {'─'*6} {'─'*10} {'─'*8} {'─'*10}")

        for nombre, d in self.datos.items():
            correctas_str = f"{d['correctas']}/{d['total']}" if d['total'] > 0 else "N/A"
            fps_str   = f"{d['fps']} FPS" if d['fps'] else "N/A"
            t_e_str   = f"{d['t_entrena']:.1f}s" if d['t_entrena'] else "N/A"
            t_p_str   = f"{d['t_pred']:.1f}ms" if d['t_pred'] else "N/A"

            print(f"  {nombre:<16} {d['accuracy']:>8.1f}% {fps_str:>6} "
                  f"{t_e_str:>10} {t_p_str:>8} {correctas_str:>10}")

        print(f"  {'─'*72}")

    # ------------------------------------------------------------------
    def _grafico_ascii(self):
        if not self.datos:
            return

        nombres   = list(self.datos.keys())
        acc_vals  = [d["accuracy"]  for d in self.datos.values()]
        fps_vals  = [d["fps"]       for d in self.datos.values()]

        print(f"\n  GRAFICO DE PRECISION (%):")
        print(f"  {'─'*50}")
        max_acc = max(acc_vals) if max(acc_vals) > 0 else 100
        for nombre, acc in zip(nombres, acc_vals):
            barras = int((acc / 100) * 40)
            barra  = "█" * barras + "░" * (40 - barras)
            print(f"  {nombre:<14} [{barra}] {acc:.1f}%")

        if any(fps_vals):
            print(f"\n  GRAFICO DE VELOCIDAD (FPS):")
            print(f"  {'─'*50}")
            max_fps = max(fps_vals) if max(fps_vals) > 0 else 1
            for nombre, fps in zip(nombres, fps_vals):
                barras = int((fps / max_fps) * 40) if max_fps else 0
                barra  = "█" * barras + "░" * (40 - barras)
                print(f"  {nombre:<14} [{barra}] {fps} FPS")

    # ------------------------------------------------------------------
    def _recomendaciones(self):
        if not self.datos:
            return

        mejor_acc  = max(self.datos.items(), key=lambda x: x[1]["accuracy"])
        mejor_fps  = max(self.datos.items(), key=lambda x: x[1]["fps"])

        print(f"\n  RECOMENDACIONES:")
        print(f"  ├─ Mayor precisión  : {mejor_acc[0]} ({mejor_acc[1]['accuracy']}%)")
        print(f"  ├─ Mayor velocidad  : {mejor_fps[0]} ({mejor_fps[1]['fps']} FPS)")
        print(f"  └─ Mejor balance    : FisherFaces (si está validado)")

    # ------------------------------------------------------------------
    def _guardar_reporte(self):
        reporte = {
            "fecha"   : datetime.now().isoformat(),
            "modelos" : self.datos,
        }
        ruta = CARPETA_REPORTES / "comparacion_modelos.json"
        with open(str(ruta), "w", encoding="utf-8") as f:
            json.dump(reporte, f, indent=2, ensure_ascii=False)
        print(f"\n  Reporte guardado: {ruta}")

        # Intentar generar gráfico con matplotlib si está disponible
        try:
            self._grafico_matplotlib()
        except Exception:
            pass

    # ------------------------------------------------------------------
    def _grafico_matplotlib(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        nombres  = list(self.datos.keys())
        acc_vals = [d["accuracy"] for d in self.datos.values()]
        fps_vals = [d["fps"]      for d in self.datos.values()]

        colores  = ["#4CAF50", "#2196F3", "#FF5722"]
        x        = np.arange(len(nombres))
        ancho    = 0.35

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Comparación de Modelos de Reconocimiento Facial", fontsize=14)

        bars1 = ax1.bar(x, acc_vals, color=colores[:len(nombres)])
        ax1.set_title("Precisión (%)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(nombres)
        ax1.set_ylim(0, 105)
        ax1.set_ylabel("Accuracy (%)")
        for bar, val in zip(bars1, acc_vals):
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 1, f"{val:.1f}%",
                     ha="center", va="bottom", fontweight="bold")

        fps_plot = [f for f in fps_vals if f > 0]
        nom_plot = [n for n, f in zip(nombres, fps_vals) if f > 0]
        if fps_plot:
            bars2 = ax2.bar(range(len(nom_plot)), fps_plot,
                            color=colores[:len(nom_plot)])
            ax2.set_title("Velocidad (FPS)")
            ax2.set_xticks(range(len(nom_plot)))
            ax2.set_xticklabels(nom_plot)
            ax2.set_ylabel("FPS (estimado)")
            for bar, val in zip(bars2, fps_plot):
                ax2.text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() + 0.5, f"{val}",
                         ha="center", va="bottom", fontweight="bold")

        plt.tight_layout()
        ruta_png = CARPETA_REPORTES / "grafico_comparacion.png"
        plt.savefig(str(ruta_png), dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Gráfico guardado  : {ruta_png}")
