"""
test_fisherfaces_validador.py - Tests para modelos/fisherfaces/validador.py
"""
import json
import pytest

import cv2

from tests.conftest import crear_imagen_rostro


# ─────────────────────────────────────────────────────────────────
class TestValidadorFisherFacesValidaciones:

    def test_falla_con_una_persona(self, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        carpeta = tmp_project / "datos_rostros" / "Solo"
        carpeta.mkdir(parents=True)
        for i in range(5):
            img = crear_imagen_rostro(seed=i)
            cv2.imwrite(str(carpeta / f"{i}.jpg"), img)
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        with pytest.raises(ValueError, match="mínimo 2"):
            v.validar_precision()

    def test_falla_sin_datos(self, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        with pytest.raises(ValueError):
            v.validar_precision()


# ─────────────────────────────────────────────────────────────────
class TestValidadorFisherFacesExitoso:

    def test_retorna_dict(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        assert isinstance(v.validar_precision(), dict)

    def test_accuracy_en_rango(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        r = v.validar_precision()
        assert 0.0 <= r["accuracy_total"] <= 100.0

    def test_correctas_no_supera_total(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        r = v.validar_precision()
        assert r["correctas"] <= r["total_test"]

    def test_genera_json(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        salida = tmp_project / "modelos_entrenados" / "fisherfaces"
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        v.validar_precision()
        assert (salida / "metricas_validacion.json").exists()

    def test_json_modelo_es_fisherfaces(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        salida = tmp_project / "modelos_entrenados" / "fisherfaces"
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        v.validar_precision()
        with open(str(salida / "metricas_validacion.json"), encoding="utf-8") as f:
            m = json.load(f)
        assert m["modelo"] == "fisherfaces"

    def test_json_campos_requeridos(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        salida = tmp_project / "modelos_entrenados" / "fisherfaces"
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        v.validar_precision()
        with open(str(salida / "metricas_validacion.json"), encoding="utf-8") as f:
            m = json.load(f)
        for campo in ("modelo", "accuracy_total", "correctas", "total_test",
                      "por_persona", "matriz_confusion"):
            assert campo in m

    def test_por_persona_contiene_todas(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        _, personas, _ = datos_entrenamiento
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        r = v.validar_precision()
        for nombre in personas:
            assert nombre in r["por_persona"]

    def test_metricas_por_persona_tienen_campos(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        r = v.validar_precision()
        for nombre, m in r["por_persona"].items():
            for campo in ("accuracy", "precision", "recall", "f1"):
                assert campo in m

    def test_matriz_confusion_cuadrada(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        _, personas, _ = datos_entrenamiento
        v = ValidadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        r = v.validar_precision()
        n = len(personas)
        assert len(r["matriz_confusion"]) == n
        assert all(len(fila) == n for fila in r["matriz_confusion"])
