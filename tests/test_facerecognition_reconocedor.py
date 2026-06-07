"""
test_facerecognition_reconocedor.py - Tests para modelos/facerecognition/reconocedor.py
Mockea el módulo face_recognition para evitar depender de la instalación.
"""
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

import cv2

from tests.conftest import crear_imagen_bgr


def _mock_fr(distancias=None, face_locs=None, face_encs=None):
    """Crea mock de face_recognition con respuestas configurables."""
    fr = MagicMock()
    if distancias is None:
        distancias = np.array([0.3])
    if face_locs is None:
        face_locs = [(10, 90, 90, 10)]
    if face_encs is None:
        face_encs = [np.random.default_rng(0).random(128)]

    fr.face_locations.return_value = face_locs
    fr.face_encodings.return_value = face_encs
    fr.face_distance.return_value  = distancias
    return fr


# ─────────────────────────────────────────────────────────────────
class TestCargaReconocedorFaceRecognition:

    def test_carga_exitosa(self, encodings_facerecognition):
        fr_mock = _mock_fr()
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            rec = ReconocedorFaceRecognition(
                carpeta_modelos=str(encodings_facerecognition)
            )
        assert len(rec.encodings) > 0
        assert len(rec.label_map) == 2

    def test_label_map_tiene_personas(self, encodings_facerecognition):
        fr_mock = _mock_fr()
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            rec = ReconocedorFaceRecognition(
                carpeta_modelos=str(encodings_facerecognition)
            )
        assert "Ana" in rec.label_map.values()
        assert "Luis" in rec.label_map.values()

    def test_error_sin_encodings(self, tmp_project):
        fr_mock = _mock_fr()
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            with pytest.raises(FileNotFoundError, match="Encodings"):
                ReconocedorFaceRecognition(
                    carpeta_modelos=str(tmp_project / "no_existe")
                )

    def test_error_si_libreria_no_instalada(self, tmp_project):
        with patch.dict("sys.modules", {"face_recognition": None}):
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            with pytest.raises((ImportError, Exception)):
                ReconocedorFaceRecognition(
                    carpeta_modelos=str(tmp_project / "no_existe")
                )


# ─────────────────────────────────────────────────────────────────
class TestIdentificacionFaceRecognition:

    def _rec(self, encodings_facerecognition, fr_mock):
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            rec = ReconocedorFaceRecognition(
                carpeta_modelos=str(encodings_facerecognition)
            )
        rec.fr = fr_mock
        return rec

    def test_conocido_distancia_baja(self, encodings_facerecognition):
        fr_mock = _mock_fr(distancias=np.array([0.1] * 10))
        rec = self._rec(encodings_facerecognition, fr_mock)
        img_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        resultados = rec._identificar(img_rgb)
        if resultados:
            nombre, confianza, distancia, _ = resultados[0]
            assert nombre != "Desconocido"
            assert confianza > 0

    def test_desconocido_distancia_alta(self, encodings_facerecognition):
        fr_mock = _mock_fr(distancias=np.array([0.9] * 10))
        rec = self._rec(encodings_facerecognition, fr_mock)
        img_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        resultados = rec._identificar(img_rgb)
        if resultados:
            nombre, _, _, _ = resultados[0]
            assert nombre == "Desconocido"

    def test_confianza_en_rango_0_100(self, encodings_facerecognition):
        fr_mock = _mock_fr(distancias=np.array([0.3] * 10))
        rec = self._rec(encodings_facerecognition, fr_mock)
        img_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        for nombre, confianza, _, _ in rec._identificar(img_rgb):
            assert 0.0 <= confianza <= 100.0

    def test_sin_rostros_lista_vacia(self, encodings_facerecognition):
        fr_mock = _mock_fr(face_locs=[], face_encs=[])
        rec = self._rec(encodings_facerecognition, fr_mock)
        img_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        assert rec._identificar(img_rgb) == []

    def test_threshold_configurable(self, encodings_facerecognition):
        fr_mock = _mock_fr(distancias=np.array([0.5] * 10))
        with patch.dict("sys.modules", {"face_recognition": fr_mock}):
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            rec = ReconocedorFaceRecognition(
                carpeta_modelos=str(encodings_facerecognition),
                threshold=0.4,   # Distancia 0.5 > 0.4 → Desconocido
            )
        rec.fr = fr_mock
        img_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        for nombre, _, _, _ in rec._identificar(img_rgb):
            assert nombre == "Desconocido"

    def test_reconocer_imagen_retorna_lista(self, encodings_facerecognition, tmp_project):
        fr_mock = _mock_fr(face_locs=[], face_encs=[])
        rec = self._rec(encodings_facerecognition, fr_mock)
        ruta = tmp_project / "img.jpg"
        cv2.imwrite(str(ruta), crear_imagen_bgr())
        resultado = rec.reconocer_imagen(str(ruta))
        assert isinstance(resultado, list)

    def test_reconocer_imagen_error_archivo_inexistente(self, encodings_facerecognition):
        fr_mock = _mock_fr()
        rec = self._rec(encodings_facerecognition, fr_mock)
        with pytest.raises(FileNotFoundError):
            rec.reconocer_imagen("/no/existe.jpg")
