"""
test_registro.py - Tests unitarios para registro.py
=====================================================
Prueba la lógica de captura sin abrir la cámara física.

Estrategia de mocking:
- cv2.VideoCapture → devuelve frames sintéticos
- cv2.CascadeClassifier → devuelve rostros ficticios
- cv2.imshow / waitKey / destroyAllWindows → sin-op
- cv2.imwrite → retorna True sin escribir disco
"""

import cv2
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.conftest import crear_imagen_bgr


# ============================================================
# HELPER: construye los mocks de cámara y detector en un solo lugar
# ============================================================

def _mocks_camara_detector(n_frames: int, faces, abrir_camara: bool = True):
    """
    Devuelve (mock_camara, mock_detector) configurados.

    Parámetros:
        n_frames    : cuántos frames válidos devuelve la cámara
        faces       : array numpy de rostros (ej. [[x,y,w,h]]) o np.array([])
        abrir_camara: si la cámara puede abrirse
    """
    # --- Cámara ---
    frame = crear_imagen_bgr(seed=0)
    mock_cam = MagicMock()
    mock_cam.isOpened.return_value = abrir_camara
    respuestas = [(True, frame)] * n_frames + [(False, None)] * 5
    mock_cam.read.side_effect = respuestas
    mock_cam.set.return_value = None
    mock_cam.release.return_value = None

    # --- Detector Haar ---
    mock_det = MagicMock()
    mock_det.empty.return_value = False
    mock_det.detectMultiScale.return_value = faces

    return mock_cam, mock_det


def _ejecutar_registro(nombre, cantidad_fotos, teclas, faces, abrir_camara=True):
    """
    Ejecuta registrar_persona con todos los cv2 mockeados.

    'teclas' es una lista que se agota en orden (side_effect).
    """
    mock_cam, mock_det = _mocks_camara_detector(
        n_frames=len(teclas) + 2,
        faces=faces,
        abrir_camara=abrir_camara,
    )

    with patch("cv2.VideoCapture", return_value=mock_cam), \
         patch("cv2.CascadeClassifier", return_value=mock_det), \
         patch("cv2.imshow"), \
         patch("cv2.waitKey", side_effect=teclas + [ord("q")] * 10), \
         patch("cv2.destroyAllWindows"), \
         patch("cv2.imwrite", return_value=True):

        import registro
        return registro.registrar_persona(nombre, cantidad_fotos=cantidad_fotos)


# Rostro único en el centro del frame (coordenadas dentro de la imagen 640×480)
UN_ROSTRO = np.array([[270, 190, 100, 100]])
SIN_ROSTRO = np.array([]).reshape(0, 4)


# ============================================================
# TEST: normalización del nombre
# ============================================================

class TestNormalizacionNombre:

    def test_nombre_title_case(self, tmp_project):
        """'juan' se convierte en 'Juan' al crear la carpeta."""
        # Presiona ESPACIO (32) una vez para capturar, luego Q
        _ejecutar_registro("juan", cantidad_fotos=1, teclas=[32], faces=UN_ROSTRO)
        assert (tmp_project / "datos_rostros" / "Juan").exists()

    def test_nombre_mayusculas(self, tmp_project):
        """'MARIA' se convierte en 'Maria'."""
        _ejecutar_registro("MARIA", cantidad_fotos=1, teclas=[32], faces=UN_ROSTRO)
        assert (tmp_project / "datos_rostros" / "Maria").exists()

    def test_nombre_multipalabra(self, tmp_project):
        """'JUAN PEREZ' se convierte en 'Juan Perez'."""
        _ejecutar_registro("JUAN PEREZ", cantidad_fotos=1, teclas=[32], faces=UN_ROSTRO)
        assert (tmp_project / "datos_rostros" / "Juan Perez").exists()

    def test_nombre_vacio_retorna_false(self, tmp_project):
        """Nombre vacío retorna False sin abrir la cámara."""
        import registro
        assert registro.registrar_persona("   ") is False

    def test_nombre_vacio_no_crea_carpeta(self, tmp_project):
        """Nombre vacío no crea ninguna carpeta."""
        import registro
        registro.registrar_persona("")
        # datos_rostros/ existe (creado en tmp_project) pero sin subcarpetas
        subcarpetas = list((tmp_project / "datos_rostros").iterdir())
        assert subcarpetas == []


# ============================================================
# TEST: creación de carpeta
# ============================================================

class TestCreacionCarpeta:

    def test_crea_carpeta_si_no_existe(self, tmp_project):
        """Se crea datos_rostros/{Nombre}/ si no existía."""
        carpeta = tmp_project / "datos_rostros" / "Carlos"
        assert not carpeta.exists()
        _ejecutar_registro("Carlos", cantidad_fotos=1, teclas=[32], faces=UN_ROSTRO)
        assert carpeta.exists()

    def test_no_falla_si_carpeta_ya_existe(self, tmp_project):
        """No lanza error si la carpeta ya existe (exist_ok=True)."""
        carpeta = tmp_project / "datos_rostros" / "Sofia"
        carpeta.mkdir(parents=True)
        # No debe lanzar excepción
        _ejecutar_registro("Sofia", cantidad_fotos=1, teclas=[32], faces=UN_ROSTRO)

    def test_carpeta_vacia_se_elimina_si_no_hubo_fotos(self, tmp_project):
        """Si no se captura ninguna foto, la carpeta vacía se elimina."""
        # Solo Q → sin fotos
        _ejecutar_registro("Vacío", cantidad_fotos=5, teclas=[], faces=SIN_ROSTRO)
        assert not (tmp_project / "datos_rostros" / "Vacío").exists()

    def test_carpeta_persiste_si_hay_fotos(self, tmp_project):
        """La carpeta NO se elimina cuando hay al menos 1 foto capturada."""
        _ejecutar_registro("Diego", cantidad_fotos=1, teclas=[32], faces=UN_ROSTRO)
        assert (tmp_project / "datos_rostros" / "Diego").exists()


# ============================================================
# TEST: errores de hardware
# ============================================================

class TestErrorHardware:

    def test_camara_no_disponible_retorna_false(self, tmp_project):
        """Si la cámara no abre, retorna False."""
        resultado = _ejecutar_registro(
            "Test", cantidad_fotos=5, teclas=[], faces=SIN_ROSTRO, abrir_camara=False
        )
        assert resultado is False

    def test_cascade_vacio_retorna_false(self, tmp_project):
        """Si el detector Haar no carga (empty=True), retorna False."""
        mock_det = MagicMock()
        mock_det.empty.return_value = True  # Cascada rota

        with patch("cv2.VideoCapture"), \
             patch("cv2.CascadeClassifier", return_value=mock_det):
            import registro
            resultado = registro.registrar_persona("Test", cantidad_fotos=5)

        assert resultado is False


# ============================================================
# TEST: guardado de fotos
# ============================================================

class TestGuardadoFotos:

    def test_imwrite_llamado_por_cada_foto(self, tmp_project):
        """cv2.imwrite se llama exactamente n veces (una por foto)."""
        n = 4
        mock_cam, mock_det = _mocks_camara_detector(n_frames=n + 2, faces=UN_ROSTRO)

        with patch("cv2.VideoCapture", return_value=mock_cam), \
             patch("cv2.CascadeClassifier", return_value=mock_det), \
             patch("cv2.imshow"), \
             patch("cv2.waitKey", side_effect=[32] * n + [ord("q")] * 10), \
             patch("cv2.destroyAllWindows"), \
             patch("cv2.imwrite", return_value=True) as mock_write:

            import registro
            registro.registrar_persona("Fotos", cantidad_fotos=n)

        assert mock_write.call_count == n

    def test_retorna_true_al_completar_todas_las_fotos(self, tmp_project):
        """Retorna True cuando se capturan todas las fotos solicitadas."""
        resultado = _ejecutar_registro(
            "Completo", cantidad_fotos=3, teclas=[32, 32, 32], faces=UN_ROSTRO
        )
        assert resultado is True

    def test_retorna_false_si_cero_fotos(self, tmp_project):
        """Retorna False si no se captura ninguna foto."""
        resultado = _ejecutar_registro(
            "Cero", cantidad_fotos=5, teclas=[], faces=SIN_ROSTRO
        )
        assert resultado is False

    def test_no_guarda_con_multiples_rostros(self, tmp_project):
        """No se guarda foto si hay más de 1 rostro en el frame."""
        dos_rostros = np.array([[100, 100, 80, 80], [300, 100, 80, 80]])

        with patch("cv2.imwrite", return_value=True) as mock_write:
            _ejecutar_registro(
                "MultiRostro", cantidad_fotos=5,
                teclas=[32, 32], faces=dos_rostros
            )

        mock_write.assert_not_called()

    def test_no_guarda_sin_rostro_detectado(self, tmp_project):
        """No se guarda foto si no hay ningún rostro en el frame."""
        with patch("cv2.imwrite", return_value=True) as mock_write:
            _ejecutar_registro(
                "SinRostro", cantidad_fotos=5,
                teclas=[32, 32], faces=SIN_ROSTRO
            )

        mock_write.assert_not_called()

    def test_salida_con_tecla_esc(self, tmp_project):
        """ESC (27) interrumpe la captura sin error."""
        mock_cam, mock_det = _mocks_camara_detector(n_frames=5, faces=UN_ROSTRO)

        with patch("cv2.VideoCapture", return_value=mock_cam), \
             patch("cv2.CascadeClassifier", return_value=mock_det), \
             patch("cv2.imshow"), \
             patch("cv2.waitKey", side_effect=[27] + [ord("q")] * 10), \
             patch("cv2.destroyAllWindows"), \
             patch("cv2.imwrite", return_value=True):

            import registro
            # No debe lanzar excepción
            registro.registrar_persona("Esc", cantidad_fotos=5)

    def test_libera_camara_al_terminar(self, tmp_project):
        """release() se llama en la cámara al finalizar."""
        mock_cam, mock_det = _mocks_camara_detector(n_frames=3, faces=UN_ROSTRO)

        with patch("cv2.VideoCapture", return_value=mock_cam), \
             patch("cv2.CascadeClassifier", return_value=mock_det), \
             patch("cv2.imshow"), \
             patch("cv2.waitKey", side_effect=[32, ord("q")] + [ord("q")] * 10), \
             patch("cv2.destroyAllWindows"), \
             patch("cv2.imwrite", return_value=True):

            import registro
            registro.registrar_persona("Release", cantidad_fotos=5)

        mock_cam.release.assert_called_once()
