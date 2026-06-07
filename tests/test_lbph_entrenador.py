"""
test_lbph_entrenador.py - Tests para modelos/lbph/entrenador.py
"""
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.conftest import crear_imagen_rostro


# ─────────────────────────────────────────────────────────────────
class TestEntrenadorLBPHValidaciones:

    def test_falla_sin_personas(self, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        with pytest.raises(ValueError, match="No hay personas"):
            ent.entrenar()

    def test_falla_si_carpeta_datos_vacia(self, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        (tmp_project / "datos_rostros" / "Vacía").mkdir(parents=True)
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        # Carpeta sin imágenes → total_imagenes = 0 → ValueError
        with pytest.raises(ValueError):
            ent.entrenar()

    def test_carpeta_salida_se_crea_automaticamente(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        salida = tmp_project / "nueva_salida" / "lbph"
        assert not salida.exists()
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        ent.entrenar()
        assert salida.exists()


# ─────────────────────────────────────────────────────────────────
class TestEntrenadorLBPHExitoso:

    def test_retorna_true(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        assert ent.entrenar() is True

    def test_genera_modelo_yml(self, modelo_lbph_entrenado):
        assert (modelo_lbph_entrenado / "modelo_rostros.yml").exists()

    def test_genera_label_map_pkl(self, modelo_lbph_entrenado):
        assert (modelo_lbph_entrenado / "label_map.pkl").exists()

    def test_genera_metricas_json(self, modelo_lbph_entrenado):
        assert (modelo_lbph_entrenado / "metricas.json").exists()

    def test_label_map_contiene_personas(self, modelo_lbph_entrenado):
        with open(str(modelo_lbph_entrenado / "label_map.pkl"), "rb") as f:
            lm = pickle.load(f)
        assert "Ana" in lm.values()
        assert "Luis" in lm.values()

    def test_label_map_ids_son_enteros(self, modelo_lbph_entrenado):
        with open(str(modelo_lbph_entrenado / "label_map.pkl"), "rb") as f:
            lm = pickle.load(f)
        assert all(isinstance(k, (int, np.integer)) for k in lm.keys())

    def test_metricas_json_campos_requeridos(self, modelo_lbph_entrenado):
        with open(str(modelo_lbph_entrenado / "metricas.json"), encoding="utf-8") as f:
            m = json.load(f)
        for campo in ("modelo", "fecha_entrenamiento", "tiempo_total",
                      "total_imagenes", "personas", "fps_estimado"):
            assert campo in m, f"Falta campo '{campo}' en metricas.json"

    def test_metricas_json_modelo_es_lbph(self, modelo_lbph_entrenado):
        with open(str(modelo_lbph_entrenado / "metricas.json"), encoding="utf-8") as f:
            m = json.load(f)
        assert m["modelo"] == "lbph"

    def test_modelo_yml_es_cargable(self, modelo_lbph_entrenado):
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(str(modelo_lbph_entrenado / "modelo_rostros.yml"))

    def test_modelo_puede_predecir(self, modelo_lbph_entrenado):
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(str(modelo_lbph_entrenado / "modelo_rostros.yml"))
        img = crear_imagen_rostro(seed=0)
        label_id, distancia = rec.predict(img)
        assert isinstance(distancia, float) and distancia >= 0

    def test_total_imagenes_correcto(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        _, personas, fotos_por_persona = datos_entrenamiento
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        ent.entrenar()
        assert ent.total_imagenes == len(personas) * fotos_por_persona

    def test_label_map_cantidad_correcta(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        _, personas, _ = datos_entrenamiento
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        ent.entrenar()
        assert len(ent.label_map) == len(personas)

    def test_tiempo_entrenamiento_es_positivo(self, datos_entrenamiento, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        ent.entrenar()
        assert ent.tiempo_entrenamiento >= 0.0

    def test_una_sola_persona_es_valida(self, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        carpeta = tmp_project / "datos_rostros" / "Solo"
        carpeta.mkdir(parents=True)
        for i in range(5):
            img = crear_imagen_rostro(seed=i)
            cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        assert ent.entrenar() is True

    def test_cinco_personas_distintas(self, tmp_project):
        from modelos.lbph.entrenador import EntrenadorLBPH
        for seed_base, nombre in enumerate(["A", "B", "C", "D", "E"]):
            carpeta = tmp_project / "datos_rostros" / nombre
            carpeta.mkdir(parents=True)
            for i in range(4):
                img = crear_imagen_rostro(seed=seed_base * 50 + i)
                cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

        ent = EntrenadorLBPH(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "lbph"),
        )
        ent.entrenar()
        assert len(ent.label_map) == 5
