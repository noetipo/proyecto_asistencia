"""
test_facerecognition_validador.py - Tests para modelos/facerecognition/validador.py
Mockea face_recognition para no requerir su instalación.
"""
import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

import cv2

from tests.conftest import crear_imagen_rostro


def _make_fr_mock(n_personas=2, n_fotos=5):
    """
    Mock de face_recognition que genera encodings únicos por persona
    para que el validador pueda funcionar de forma determinista.
    """
    fr = MagicMock()
    rng = np.random.default_rng(0)

    # Cada persona tiene un "cluster" de encodings cercanos entre sí
    centroides = [rng.random(128) for _ in range(n_personas)]

    call_count = [0]

    def face_encodings_side_effect(img_rgb, known_face_locations=None):
        # Determinar de qué persona es esta imagen según el orden de llamada
        idx = call_count[0] % (n_personas * n_fotos)
        persona_idx = idx // n_fotos
        call_count[0] += 1
        # Pequeña variación alrededor del centroide de la persona
        enc = centroides[persona_idx] + rng.normal(0, 0.05, 128)
        return [enc]

    def face_distance_side_effect(encodings, enc_test):
        # Calcula distancias reales entre el encoding test y todos los de entrenamiento
        dists = np.array([np.linalg.norm(e - enc_test) for e in encodings])
        return dists

    fr.face_encodings.side_effect = face_encodings_side_effect
    fr.face_distance.side_effect  = face_distance_side_effect
    return fr


# ─────────────────────────────────────────────────────────────────
class TestValidadorFaceRecognitionValidaciones:

    def test_falla_sin_datos(self, tmp_project):
        fr_mock = _make_fr_mock()
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.validador import ValidadorFaceRecognition
            v = ValidadorFaceRecognition(
                carpeta_datos=str(tmp_project / "datos_rostros"),
                carpeta_salida=str(tmp_project / "modelos_entrenados" / "facerecognition"),
            )
            with pytest.raises(ValueError):
                v.validar_precision()

    def test_error_si_libreria_no_disponible(self, datos_entrenamiento, tmp_project):
        with patch.dict("sys.modules", {"face_recognition": None}):
            from modelos.facerecognition.validador import ValidadorFaceRecognition
            v = ValidadorFaceRecognition(
                carpeta_datos=str(tmp_project / "datos_rostros"),
                carpeta_salida=str(tmp_project / "modelos_entrenados" / "facerecognition"),
            )
            with pytest.raises((ImportError, Exception)):
                v.validar_precision()


# ─────────────────────────────────────────────────────────────────
class TestValidadorFaceRecognitionExitoso:

    def _validar(self, datos_entrenamiento, tmp_project):
        _, personas, fotos = datos_entrenamiento
        fr_mock = _make_fr_mock(n_personas=len(personas), n_fotos=fotos)
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.validador import ValidadorFaceRecognition
            v = ValidadorFaceRecognition(
                carpeta_datos=str(tmp_project / "datos_rostros"),
                carpeta_salida=str(tmp_project / "modelos_entrenados" / "facerecognition"),
            )
            r = v.validar_precision()
        return r, tmp_project / "modelos_entrenados" / "facerecognition"

    def test_retorna_dict(self, datos_entrenamiento, tmp_project):
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        assert isinstance(r, dict)

    def test_accuracy_en_rango(self, datos_entrenamiento, tmp_project):
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        assert 0.0 <= r["accuracy_total"] <= 100.0

    def test_correctas_no_supera_total(self, datos_entrenamiento, tmp_project):
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        assert r["correctas"] <= r["total_test"]

    def test_total_test_positivo(self, datos_entrenamiento, tmp_project):
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        assert r["total_test"] > 0

    def test_genera_json(self, datos_entrenamiento, tmp_project):
        _, salida = self._validar(datos_entrenamiento, tmp_project)
        assert (salida / "metricas_validacion.json").exists()

    def test_json_modelo_es_facerecognition(self, datos_entrenamiento, tmp_project):
        _, salida = self._validar(datos_entrenamiento, tmp_project)
        with open(str(salida / "metricas_validacion.json"), encoding="utf-8") as f:
            m = json.load(f)
        assert m["modelo"] == "facerecognition"

    def test_json_campos_requeridos(self, datos_entrenamiento, tmp_project):
        _, salida = self._validar(datos_entrenamiento, tmp_project)
        with open(str(salida / "metricas_validacion.json"), encoding="utf-8") as f:
            m = json.load(f)
        for campo in ("modelo", "accuracy_total", "correctas", "total_test",
                      "por_persona", "matriz_confusion", "threshold"):
            assert campo in m

    def test_threshold_en_json(self, datos_entrenamiento, tmp_project):
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        assert r["threshold"] == 0.6

    def test_por_persona_contiene_personas(self, datos_entrenamiento, tmp_project):
        _, personas, _ = datos_entrenamiento
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        for nombre in personas:
            assert nombre in r["por_persona"]

    def test_metricas_persona_tienen_confianza_promedio(self, datos_entrenamiento, tmp_project):
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        for nombre, m in r["por_persona"].items():
            assert "confianza_promedio" in m

    def test_matriz_confusion_cuadrada(self, datos_entrenamiento, tmp_project):
        _, personas, _ = datos_entrenamiento
        r, _ = self._validar(datos_entrenamiento, tmp_project)
        n = len(personas)
        assert len(r["matriz_confusion"]) == n
        assert all(len(fila) == n for fila in r["matriz_confusion"])
