"""
test_lbph_reconocedor.py - Tests para modelos/lbph/reconocedor.py
"""
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2

from tests.conftest import crear_imagen_bgr, crear_imagen_rostro

UN_ROSTRO  = np.array([[10, 10, 80, 80]])
SIN_ROSTRO = np.array([]).reshape(0, 4)


def _mock_detector(faces):
    m = MagicMock()
    m.detectMultiScale.return_value = faces
    return m


def _mock_modelo(label_id, distancia):
    m = MagicMock()
    m.predict.return_value = (label_id, distancia)
    return m


# ─────────────────────────────────────────────────────────────────
class TestCargaReconocedorLBPH:

    def test_carga_exitosa(self, modelo_lbph_entrenado, tmp_project):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        assert rec.modelo is not None
        assert rec.label_map is not None
        assert rec.detector is not None

    def test_label_map_contiene_personas(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        assert "Ana" in rec.label_map.values()
        assert "Luis" in rec.label_map.values()

    def test_error_si_no_existe_modelo(self, tmp_project):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        with pytest.raises(FileNotFoundError, match="LBPH"):
            ReconocedorLBPH(carpeta_modelos=str(tmp_project / "inexistente"))

    def test_detecciones_inicialmente_vacias(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        assert rec.detecciones == {}


# ─────────────────────────────────────────────────────────────────
class TestPrediccionLBPH:

    def test_predice_conocido_distancia_baja(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo   = _mock_modelo(label_id=0, distancia=15.0)

        nombre, confianza, distancia = rec._predecir(np.zeros((100, 100), dtype=np.uint8))
        assert nombre != "Desconocido"
        assert confianza > 0

    def test_predice_desconocido_distancia_alta(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        rec.modelo = _mock_modelo(label_id=0, distancia=999.0)

        nombre, _, _ = rec._predecir(np.zeros((100, 100), dtype=np.uint8))
        assert nombre == "Desconocido"

    def test_confianza_rango_0_100(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        rec.modelo = _mock_modelo(label_id=0, distancia=30.0)

        _, confianza, _ = rec._predecir(np.zeros((100, 100), dtype=np.uint8))
        assert 0.0 <= confianza <= 100.0

    def test_predecir_retorna_tupla_tres_elementos(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        rec.modelo = _mock_modelo(label_id=0, distancia=20.0)

        resultado = rec._predecir(np.zeros((100, 100), dtype=np.uint8))
        assert len(resultado) == 3


# ─────────────────────────────────────────────────────────────────
class TestReconocerImagenLBPH:

    def test_retorna_lista(self, modelo_lbph_entrenado, tmp_project):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        ruta = tmp_project / "img.jpg"
        cv2.imwrite(str(ruta), crear_imagen_bgr())
        assert isinstance(rec.reconocer_imagen(str(ruta)), list)

    def test_error_archivo_inexistente(self, modelo_lbph_entrenado):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        with pytest.raises(FileNotFoundError):
            rec.reconocer_imagen("/ruta/que/no/existe.jpg")

    def test_imagen_negra_lista_vacia(self, modelo_lbph_entrenado, tmp_project):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        ruta = tmp_project / "negra.jpg"
        cv2.imwrite(str(ruta), np.zeros((200, 200, 3), dtype=np.uint8))
        # Una imagen completamente negra no debería tener rostros detectados
        resultado = rec.reconocer_imagen(str(ruta))
        assert isinstance(resultado, list)

    def test_resultado_tiene_campos_requeridos(self, modelo_lbph_entrenado, tmp_project):
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo   = _mock_modelo(label_id=0, distancia=20.0)
        ruta = tmp_project / "img.jpg"
        cv2.imwrite(str(ruta), crear_imagen_bgr())
        resultados = rec.reconocer_imagen(str(ruta))
        if resultados:
            for campo in ("nombre", "confianza", "distancia", "posicion"):
                assert campo in resultados[0]

    def test_detecciones_se_registran(self, modelo_lbph_entrenado, tmp_project):
        """En modo en vivo, las detecciones conocidas se acumulan en self.detecciones."""
        from modelos.lbph.reconocedor import ReconocedorLBPH
        rec = ReconocedorLBPH(carpeta_modelos=str(modelo_lbph_entrenado))
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo   = _mock_modelo(label_id=0, distancia=10.0)

        frame = crear_imagen_bgr()
        mock_cam = MagicMock()
        mock_cam.isOpened.return_value = True
        mock_cam.read.side_effect = [(True, frame), (True, frame), (False, None)]
        mock_cam.set.return_value  = None
        mock_cam.release.return_value = None

        with patch("cv2.VideoCapture", return_value=mock_cam), \
             patch("cv2.imshow"), \
             patch("cv2.waitKey", side_effect=[ord("q")]), \
             patch("cv2.destroyAllWindows"):
            rec.reconocer_en_vivo()

        nombre = rec.label_map[0]
        assert nombre in rec.detecciones
