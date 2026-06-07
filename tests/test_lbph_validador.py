"""
test_lbph_validador.py - Tests para modelos/lbph/validador.py
"""
import json
import pytest
from pathlib import Path


# ─────────────────────────────────────────────────────────────────
class TestValidadorLBPHValidaciones:

    def test_falla_sin_personas(self, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        with pytest.raises((ValueError, Exception)):
            v.validar_precision()


# ─────────────────────────────────────────────────────────────────
class TestValidadorLBPHExitoso:

    def test_retorna_dict(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        resultado = v.validar_precision()
        assert isinstance(resultado, dict)

    def test_accuracy_en_rango_valido(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        assert 0.0 <= r["accuracy_total"] <= 100.0

    def test_correctas_no_supera_total(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        assert r["correctas"] <= r["total_test"]

    def test_total_test_positivo(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        assert r["total_test"] > 0

    def test_genera_json_validacion(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        salida = tmp_project / "modelos_entrenados" / "lbph"
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        v.validar_precision()
        assert (salida / "metricas_validacion.json").exists()

    def test_json_tiene_campos_requeridos(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        salida = tmp_project / "modelos_entrenados" / "lbph"
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        v.validar_precision()
        with open(str(salida / "metricas_validacion.json"), encoding="utf-8") as f:
            m = json.load(f)
        for campo in ("modelo", "accuracy_total", "correctas", "total_test",
                      "por_persona", "matriz_confusion", "nombres"):
            assert campo in m, f"Falta '{campo}' en metricas_validacion.json"

    def test_json_modelo_es_lbph(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        salida = tmp_project / "modelos_entrenados" / "lbph"
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        v.validar_precision()
        with open(str(salida / "metricas_validacion.json"), encoding="utf-8") as f:
            m = json.load(f)
        assert m["modelo"] == "lbph"

    def test_por_persona_contiene_todas(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        _, personas, _ = datos_entrenamiento
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        for nombre in personas:
            assert nombre in r["por_persona"]

    def test_metricas_por_persona_tienen_campos(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        for nombre, m in r["por_persona"].items():
            for campo in ("accuracy", "precision", "recall", "f1"):
                assert campo in m, f"Falta '{campo}' en persona {nombre}"

    def test_precision_recall_f1_en_rango_0_1(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        for _, m in r["por_persona"].items():
            assert 0.0 <= m["precision"] <= 1.0
            assert 0.0 <= m["recall"]    <= 1.0
            assert 0.0 <= m["f1"]        <= 1.0

    def test_matriz_confusion_cuadrada(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        _, personas, _ = datos_entrenamiento
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        n = len(personas)
        assert len(r["matriz_confusion"]) == n
        for fila in r["matriz_confusion"]:
            assert len(fila) == n

    def test_tiempo_prediccion_positivo(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.validador import ValidadorLBPH
        v = ValidadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        r = v.validar_precision()
        assert r["tiempo_prediccion_ms"] >= 0
