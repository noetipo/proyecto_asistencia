"""
test_fisherfaces_entrenador.py - Tests para modelos/fisherfaces/entrenador.py
"""
import json
import pickle
import pytest

import cv2

from tests.conftest import crear_imagen_rostro


# ─────────────────────────────────────────────────────────────────
class TestEntrenadorFisherFacesValidaciones:

    def test_falla_con_una_sola_persona(self, tmp_project):
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        carpeta = tmp_project / "datos_rostros" / "Solo"
        carpeta.mkdir(parents=True)
        for i in range(5):
            img = crear_imagen_rostro(seed=i)
            cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

        ent = EntrenadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        with pytest.raises(ValueError, match="mínimo 2"):
            ent.entrenar()

    def test_falla_sin_datos(self, tmp_project):
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        ent = EntrenadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        with pytest.raises(ValueError):
            ent.entrenar()

    def test_carpeta_salida_se_crea(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        salida = tmp_project / "nueva" / "fisherfaces"
        assert not salida.exists()
        ent = EntrenadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        ent.entrenar()
        assert salida.exists()


# ─────────────────────────────────────────────────────────────────
class TestEntrenadorFisherFacesExitoso:

    def test_retorna_true(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        ent = EntrenadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        assert ent.entrenar() is True

    def test_genera_modelo_yml(self, modelo_fisherfaces_entrenado):
        assert (modelo_fisherfaces_entrenado / "modelo_rostros.yml").exists()

    def test_genera_label_map_pkl(self, modelo_fisherfaces_entrenado):
        assert (modelo_fisherfaces_entrenado / "label_map.pkl").exists()

    def test_genera_metricas_json(self, modelo_fisherfaces_entrenado):
        assert (modelo_fisherfaces_entrenado / "metricas.json").exists()

    def test_label_map_personas_correctas(self, modelo_fisherfaces_entrenado):
        with open(str(modelo_fisherfaces_entrenado / "label_map.pkl"), "rb") as f:
            lm = pickle.load(f)
        assert "Ana" in lm.values()
        assert "Luis" in lm.values()

    def test_metricas_modelo_es_fisherfaces(self, modelo_fisherfaces_entrenado):
        with open(str(modelo_fisherfaces_entrenado / "metricas.json"), encoding="utf-8") as f:
            m = json.load(f)
        assert m["modelo"] == "fisherfaces"

    def test_metricas_campos_requeridos(self, modelo_fisherfaces_entrenado):
        with open(str(modelo_fisherfaces_entrenado / "metricas.json"), encoding="utf-8") as f:
            m = json.load(f)
        for campo in ("modelo", "fecha_entrenamiento", "tiempo_total", "personas"):
            assert campo in m

    def test_modelo_yml_es_cargable(self, modelo_fisherfaces_entrenado):
        rec = cv2.face.FisherFaceRecognizer_create()
        rec.read(str(modelo_fisherfaces_entrenado / "modelo_rostros.yml"))

    def test_modelo_puede_predecir(self, modelo_fisherfaces_entrenado):
        rec = cv2.face.FisherFaceRecognizer_create()
        rec.read(str(modelo_fisherfaces_entrenado / "modelo_rostros.yml"))
        import numpy as np
        img = crear_imagen_rostro(seed=0)
        label_id, distancia = rec.predict(img)
        assert distancia >= 0

    def test_tiempo_entrenamiento_positivo(self, datos_entrenamiento, tmp_project):
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        ent = EntrenadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        ent.entrenar()
        assert ent.tiempo_entrenamiento >= 0.0

    def test_tres_personas(self, tmp_project):
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        for seed_base, nombre in enumerate(["X", "Y", "Z"]):
            carpeta = tmp_project / "datos_rostros" / nombre
            carpeta.mkdir(parents=True)
            for i in range(6):
                img = crear_imagen_rostro(seed=seed_base * 50 + i)
                cv2.imwrite(str(carpeta / f"{i}.jpg"), img)
        ent = EntrenadorFisherFaces(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "fisherfaces"),
        )
        assert ent.entrenar() is True
        assert len(ent.label_map) == 3
