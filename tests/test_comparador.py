"""
test_comparador.py - Tests para comparador.py
"""
import json
import pytest
from pathlib import Path


# ─────────────────────────────────────────────────────────────────
class TestComparadorSinDatos:

    def test_comparar_sin_modelos_no_lanza_excepcion(self, tmp_project):
        from comparador import Comparador
        comp = Comparador()
        # Sin archivos de métricas no debe lanzar excepción
        comp.comparar_todos()

    def test_datos_vacio_sin_archivos(self, tmp_project):
        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        assert comp.datos == {}

    def test_reportes_se_crea(self, tmp_project):
        from comparador import Comparador
        comp = Comparador()
        comp.comparar_todos()
        assert (tmp_project / "reportes").exists()


# ─────────────────────────────────────────────────────────────────
class TestComparadorConUnModelo:

    def _crear_metricas_validacion(self, tmp_project, modelo, accuracy, fps, t_entrena):
        carpeta = tmp_project / "modelos_entrenados" / modelo
        carpeta.mkdir(parents=True, exist_ok=True)

        validacion = {
            "modelo"          : modelo,
            "accuracy_total"  : accuracy,
            "correctas"       : 8,
            "total_test"      : 10,
            "tiempo_entrenamiento_s": t_entrena,
            "tiempo_prediccion_ms" : 1.5,
            "por_persona"     : {},
            "matriz_confusion": [],
            "nombres"         : ["Ana", "Luis"],
        }
        with open(str(carpeta / "metricas_validacion.json"), "w", encoding="utf-8") as f:
            json.dump(validacion, f)

        metricas = {"modelo": modelo, "fps_estimado": fps, "tiempo_total": t_entrena}
        with open(str(carpeta / "metricas.json"), "w", encoding="utf-8") as f:
            json.dump(metricas, f)

        return carpeta

    def test_carga_datos_con_un_modelo(self, tmp_project):
        self._crear_metricas_validacion(tmp_project, "lbph", 76.0, 45, 15.0)
        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        assert "LBPH" in comp.datos

    def test_datos_tienen_accuracy(self, tmp_project):
        self._crear_metricas_validacion(tmp_project, "lbph", 76.0, 45, 15.0)
        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        assert comp.datos["LBPH"]["accuracy"] == 76.0

    def test_datos_tienen_fps(self, tmp_project):
        self._crear_metricas_validacion(tmp_project, "lbph", 76.0, 45, 15.0)
        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        assert comp.datos["LBPH"]["fps"] == 45

    def test_comparar_todos_genera_json(self, tmp_project):
        self._crear_metricas_validacion(tmp_project, "lbph", 76.0, 45, 15.0)
        from comparador import Comparador
        comp = Comparador()
        comp.comparar_todos()
        assert (tmp_project / "reportes" / "comparacion_modelos.json").exists()

    def test_json_tiene_campo_modelos(self, tmp_project):
        self._crear_metricas_validacion(tmp_project, "lbph", 76.0, 45, 15.0)
        from comparador import Comparador
        comp = Comparador()
        comp.comparar_todos()
        with open(str(tmp_project / "reportes" / "comparacion_modelos.json"), encoding="utf-8") as f:
            r = json.load(f)
        assert "modelos" in r
        assert "fecha"   in r

    def test_tres_modelos_en_datos(self, tmp_project):
        for mod, acc, fps, t in [
            ("lbph",            76.0, 45, 15.0),
            ("fisherfaces",     87.0, 38, 45.0),
            ("facerecognition", 99.0, 28, 90.0),
        ]:
            self._crear_metricas_validacion(tmp_project, mod, acc, fps, t)

        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        assert len(comp.datos) == 3

    def test_recomendaciones_no_lanza_excepcion(self, tmp_project):
        self._crear_metricas_validacion(tmp_project, "lbph", 76.0, 45, 15.0)
        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        comp._recomendaciones()  # No debe lanzar excepción


# ─────────────────────────────────────────────────────────────────
class TestComparadorGraficos:

    def test_grafico_ascii_no_lanza_excepcion(self, tmp_project, capsys):
        carpeta = tmp_project / "modelos_entrenados" / "lbph"
        carpeta.mkdir(parents=True)
        import json
        json.dump(
            {"modelo": "lbph", "accuracy_total": 76.0, "correctas": 8,
             "total_test": 10, "tiempo_entrenamiento_s": 15.0,
             "tiempo_prediccion_ms": 1.5, "por_persona": {},
             "matriz_confusion": [], "nombres": []},
            open(str(carpeta / "metricas_validacion.json"), "w")
        )
        json.dump(
            {"modelo": "lbph", "fps_estimado": 45, "tiempo_total": 15.0},
            open(str(carpeta / "metricas.json"), "w")
        )
        from comparador import Comparador
        comp = Comparador()
        comp._cargar_datos()
        comp._grafico_ascii()  # No debe lanzar excepción
        captured = capsys.readouterr()
        assert "LBPH" in captured.out
