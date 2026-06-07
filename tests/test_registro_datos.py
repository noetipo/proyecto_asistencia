"""
test_registro_datos.py - Tests para registro_datos.py (CapturaProfesional)
Mockea la cámara y el detector para no requerir hardware.
"""
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2

from tests.conftest import crear_imagen_bgr, crear_imagen_rostro


UN_ROSTRO  = np.array([[270, 190, 100, 100]])
SIN_ROSTRO = np.array([]).reshape(0, 4)


def _mock_captura(tmp_project, nombre, cantidad, teclas, faces,
                  abrir_camara=True, modo_auto=False):
    """
    Instancia CapturaProfesional con cámara y detector mockeados.
    Retorna la cantidad de fotos capturadas.
    """
    frame = crear_imagen_bgr(seed=0)
    mock_cam = MagicMock()
    mock_cam.isOpened.return_value = abrir_camara
    respuestas = [(True, frame)] * (len(teclas) + 10) + [(False, None)] * 5
    mock_cam.read.side_effect = respuestas
    mock_cam.set.return_value = None
    mock_cam.release.return_value = None

    mock_det = MagicMock()
    mock_det.empty.return_value = False
    mock_det.detectMultiScale.return_value = faces

    with patch("cv2.VideoCapture", return_value=mock_cam), \
         patch("cv2.imshow"), \
         patch("cv2.waitKey", side_effect=teclas + [ord("q")] * 20), \
         patch("cv2.destroyAllWindows"), \
         patch("cv2.imwrite", return_value=True):

        from registro_datos import CapturaProfesional
        with patch.object(
            CapturaProfesional, "_cargar_detector", return_value=mock_det
        ):
            cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
            return cap.capturar(nombre, cantidad=cantidad, modo_auto=modo_auto)


# ─────────────────────────────────────────────────────────────────
class TestCapturaProfesionalInit:

    def test_inicializa_con_detector(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        assert cap.detector is not None

    def test_carpeta_datos_configurada(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        assert str(cap.carpeta_datos) == str(tmp_project / "datos_rostros")


# ─────────────────────────────────────────────────────────────────
class TestCapturarNombre:

    def test_nombre_vacio_retorna_0(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        assert cap.capturar("", cantidad=5) == 0

    def test_nombre_solo_espacios_retorna_0(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        assert cap.capturar("   ", cantidad=5) == 0

    def test_nombre_normalizado_title_case(self, tmp_project):
        _mock_captura(tmp_project, "JUAN", cantidad=1,
                      teclas=[ord(" ")], faces=UN_ROSTRO, modo_auto=False)
        assert (tmp_project / "datos_rostros" / "Juan").exists()


# ─────────────────────────────────────────────────────────────────
class TestCapturarCamara:

    def test_camara_no_abre_retorna_0(self, tmp_project):
        n = _mock_captura(tmp_project, "Test", cantidad=5,
                          teclas=[], faces=UN_ROSTRO, abrir_camara=False)
        assert n == 0

    def test_salida_con_q(self, tmp_project):
        n = _mock_captura(tmp_project, "Test", cantidad=10,
                          teclas=[ord("q")], faces=UN_ROSTRO, modo_auto=False)
        assert n == 0

    def test_salida_con_esc(self, tmp_project):
        n = _mock_captura(tmp_project, "Test", cantidad=10,
                          teclas=[27], faces=UN_ROSTRO, modo_auto=False)
        assert n == 0


# ─────────────────────────────────────────────────────────────────
class TestCapturarManual:

    def test_una_foto_manual(self, tmp_project):
        n = _mock_captura(tmp_project, "Ana", cantidad=5,
                          teclas=[ord(" ")], faces=UN_ROSTRO, modo_auto=False)
        assert n >= 1

    def test_varias_fotos_manual(self, tmp_project):
        espacios = [ord(" ")] * 3
        n = _mock_captura(tmp_project, "Luis", cantidad=10,
                          teclas=espacios, faces=UN_ROSTRO, modo_auto=False)
        assert n == 3

    def test_sin_rostro_no_captura(self, tmp_project):
        n = _mock_captura(tmp_project, "Sin", cantidad=5,
                          teclas=[ord(" ")] * 5, faces=SIN_ROSTRO, modo_auto=False)
        assert n == 0

    def test_carpeta_creada_cuando_hay_fotos(self, tmp_project):
        _mock_captura(tmp_project, "Pedro", cantidad=1,
                      teclas=[ord(" ")], faces=UN_ROSTRO, modo_auto=False)
        assert (tmp_project / "datos_rostros" / "Pedro").exists()


# ─────────────────────────────────────────────────────────────────
class TestValidarCalidad:

    def test_imagen_buena_es_valida(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        # Imagen 100×100 con variación (no plana)
        roi = crear_imagen_rostro(seed=0)
        valido, _ = cap._validar_calidad(roi)
        assert valido is True

    def test_imagen_muy_pequena_invalida(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        roi = np.zeros((40, 40), dtype=np.uint8)
        valido, msg = cap._validar_calidad(roi)
        assert valido is False
        assert msg != ""

    def test_imagen_oscura_invalida(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        roi = np.zeros((100, 100), dtype=np.uint8)  # Completamente negra
        valido, _ = cap._validar_calidad(roi)
        assert valido is False

    def test_imagen_sobreexpuesta_invalida(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        roi = np.full((100, 100), 255, dtype=np.uint8)  # Completamente blanca
        valido, _ = cap._validar_calidad(roi)
        assert valido is False

    def test_valido_retorna_ok(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        roi = crear_imagen_rostro(seed=0)  # seed=0 → mean ≈ 88, pasa todos los filtros
        _, msg = cap._validar_calidad(roi)
        assert msg == "OK"


# ─────────────────────────────────────────────────────────────────
class TestListarPersonas:

    def test_lista_vacia_sin_datos(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        assert cap.listar_personas() == []

    def test_lista_con_personas(self, datos_entrenamiento, tmp_project):
        from registro_datos import CapturaProfesional
        _, personas, fotos = datos_entrenamiento
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        lista = cap.listar_personas()
        assert len(lista) == len(personas)
        nombres = [p["nombre"] for p in lista]
        for nombre in personas:
            assert nombre in nombres

    def test_lista_tiene_fotos_count(self, datos_entrenamiento, tmp_project):
        from registro_datos import CapturaProfesional
        _, personas, fotos_por_persona = datos_entrenamiento
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "datos_rostros"))
        lista = cap.listar_personas()
        for p in lista:
            assert p["fotos"] == fotos_por_persona

    def test_carpeta_no_existe_lista_vacia(self, tmp_project):
        from registro_datos import CapturaProfesional
        cap = CapturaProfesional(carpeta_datos=str(tmp_project / "no_existe"))
        assert cap.listar_personas() == []
