"""
test_fisherfaces_reconocedor.py - Tests para modelos/fisherfaces/reconocedor.py
"""
import numpy as np
import pytest
from unittest.mock import MagicMock

import cv2

from tests.conftest import crear_imagen_bgr

UN_ROSTRO  = np.array([[10, 10, 80, 80]])
SIN_ROSTRO = np.array([]).reshape(0, 4)


def _mock_detector(faces):
    m = MagicMock()
    m.detectMultiScale.return_value = faces
    return m


def _mock_modelo_ff(label_id, distancia):
    m = MagicMock()
    m.predict.return_value = (label_id, float(distancia))
    return m


# ─────────────────────────────────────────────────────────────────
class TestCargaReconocedorFisherFaces:

    def test_carga_exitosa(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        assert rec.modelo   is not None
        assert rec.label_map is not None
        assert rec.detector  is not None

    def test_label_map_tiene_personas(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        assert "Ana" in rec.label_map.values()
        assert "Luis" in rec.label_map.values()

    def test_error_sin_modelo(self, tmp_project):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        with pytest.raises(FileNotFoundError, match="FisherFaces"):
            ReconocedorFisherFaces(carpeta_modelos=str(tmp_project / "no_existe"))

    def test_detecciones_inicialmente_vacias(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        assert rec.detecciones == {}


# ─────────────────────────────────────────────────────────────────
class TestPrediccionFisherFaces:

    def test_conocido_distancia_baja(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        rec.modelo = _mock_modelo_ff(label_id=0, distancia=100.0)
        roi = np.zeros((100, 100), dtype=np.uint8)
        nombre, confianza, _ = rec._predecir(roi)
        assert nombre != "Desconocido"
        assert confianza > 0

    def test_desconocido_distancia_muy_alta(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        rec.modelo = _mock_modelo_ff(label_id=0, distancia=99999.0)
        roi = np.zeros((100, 100), dtype=np.uint8)
        nombre, _, _ = rec._predecir(roi)
        assert nombre == "Desconocido"

    def test_confianza_en_rango_0_100(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        for distancia in [50.0, 500.0, 1499.0, 1500.0, 5000.0]:
            rec.modelo = _mock_modelo_ff(label_id=0, distancia=distancia)
            _, confianza, _ = rec._predecir(np.zeros((100, 100), dtype=np.uint8))
            assert 0.0 <= confianza <= 100.0, f"confianza fuera de rango con dist={distancia}"

    def test_preprocesar_produce_imagen_100x100(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        roi = np.random.randint(0, 255, (80, 60), dtype=np.uint8)
        out = rec._preprocesar(roi)
        assert out.shape == (100, 100)

    def test_preprocesar_retorna_uint8(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        roi = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        out = rec._preprocesar(roi)
        assert out.dtype == np.uint8


# ─────────────────────────────────────────────────────────────────
class TestReconocerImagenFisherFaces:

    def test_retorna_lista(self, modelo_fisherfaces_entrenado, tmp_project):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        ruta = tmp_project / "img.jpg"
        cv2.imwrite(str(ruta), crear_imagen_bgr())
        assert isinstance(rec.reconocer_imagen(str(ruta)), list)

    def test_error_archivo_inexistente(self, modelo_fisherfaces_entrenado):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        with pytest.raises(FileNotFoundError):
            rec.reconocer_imagen("/no/existe.jpg")

    def test_con_rostro_mockeado_resultado_tiene_campos(self, modelo_fisherfaces_entrenado, tmp_project):
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = ReconocedorFisherFaces(carpeta_modelos=str(modelo_fisherfaces_entrenado))
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo   = _mock_modelo_ff(label_id=0, distancia=100.0)
        ruta = tmp_project / "img.jpg"
        cv2.imwrite(str(ruta), crear_imagen_bgr())
        resultados = rec.reconocer_imagen(str(ruta))
        if resultados:
            assert "nombre"    in resultados[0]
            assert "confianza" in resultados[0]
            assert "distancia" in resultados[0]
            assert "posicion"  in resultados[0]
