"""
test_facerecognition_entrenador.py - Tests para modelos/facerecognition/entrenador.py
face_recognition no está instalada → se mockea completamente.
"""
import json
import pickle
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2

from tests.conftest import crear_imagen_rostro


def _mock_face_recognition(n_encodings_por_imagen=1):
    """Crea un mock del módulo face_recognition."""
    fr = MagicMock()
    enc_fake = np.random.default_rng(42).random(128)
    fr.face_encodings.return_value = [enc_fake] * n_encodings_por_imagen
    fr.face_locations.return_value = [(0, 100, 100, 0)]
    return fr


# ─────────────────────────────────────────────────────────────────
class TestEntrenadorFaceRecognitionImport:

    def test_error_si_libreria_no_instalada(self, datos_entrenamiento, tmp_project):
        from modelos.facerecognition.entrenador import EntrenadorFaceRecognition
        ent = EntrenadorFaceRecognition(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "facerecognition"),
        )
        with patch("builtins.__import__", side_effect=ImportError("face_recognition")):
            with pytest.raises(ImportError, match="face_recognition"):
                ent._verificar_libreria()

    def test_verificar_libreria_retorna_modulo(self, datos_entrenamiento, tmp_project):
        """Si face_recognition está disponible (mockeado), devuelve el módulo."""
        from modelos.facerecognition.entrenador import EntrenadorFaceRecognition
        fr_mock = _mock_face_recognition()
        ent = EntrenadorFaceRecognition(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "facerecognition"),
        )
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            resultado = ent._verificar_libreria()
            assert resultado is fr_mock


# ─────────────────────────────────────────────────────────────────
class TestEntrenadorFaceRecognitionExitoso:

    def _entrenar_con_mock(self, tmp_project, datos_entrenamiento):
        from modelos.facerecognition.entrenador import EntrenadorFaceRecognition
        fr_mock = _mock_face_recognition(n_encodings_por_imagen=1)
        salida = tmp_project / "modelos_entrenados" / "facerecognition"
        ent = EntrenadorFaceRecognition(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(salida),
        )
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            ok = ent.entrenar()
        return ok, ent, salida

    def test_retorna_true(self, datos_entrenamiento, tmp_project):
        ok, _, _ = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        assert ok is True

    def test_genera_encodings_pkl(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        assert (salida / "encodings.pkl").exists()

    def test_genera_label_map_pkl(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        assert (salida / "label_map.pkl").exists()

    def test_genera_metricas_json(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        assert (salida / "metricas.json").exists()

    def test_encodings_pkl_tiene_campos(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        with open(str(salida / "encodings.pkl"), "rb") as f:
            datos = pickle.load(f)
        assert "encodings" in datos
        assert "etiquetas" in datos
        assert "label_map" in datos

    def test_encodings_son_128d(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        with open(str(salida / "encodings.pkl"), "rb") as f:
            datos = pickle.load(f)
        for enc in datos["encodings"]:
            assert enc.shape == (128,)

    def test_label_map_contiene_personas(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        with open(str(salida / "label_map.pkl"), "rb") as f:
            lm = pickle.load(f)
        assert "Ana" in lm.values()
        assert "Luis" in lm.values()

    def test_metricas_json_modelo_es_facerecognition(self, datos_entrenamiento, tmp_project):
        _, _, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        with open(str(salida / "metricas.json"), encoding="utf-8") as f:
            m = json.load(f)
        assert m["modelo"] == "facerecognition"

    def test_cantidad_encodings_igual_a_imagenes(self, datos_entrenamiento, tmp_project):
        _, personas, fotos = datos_entrenamiento
        _, ent, salida = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        with open(str(salida / "encodings.pkl"), "rb") as f:
            datos = pickle.load(f)
        # Un encoding por foto, para cada persona
        assert len(datos["encodings"]) == len(personas) * fotos

    def test_falla_sin_personas(self, tmp_project):
        from modelos.facerecognition.entrenador import EntrenadorFaceRecognition
        fr_mock = _mock_face_recognition()
        ent = EntrenadorFaceRecognition(
            carpeta_datos=str(tmp_project / "datos_rostros"),
            carpeta_salida=str(tmp_project / "modelos_entrenados" / "facerecognition"),
        )
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            with pytest.raises(ValueError):
                ent.entrenar()

    def test_tiempo_entrenamiento_positivo(self, datos_entrenamiento, tmp_project):
        _, ent, _ = self._entrenar_con_mock(tmp_project, datos_entrenamiento)
        assert ent.tiempo_entrenamiento >= 0.0
