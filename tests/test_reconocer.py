"""
test_reconocer.py - Tests unitarios para reconocer.py / ReconocedorFacial
==========================================================================
Estrategia de mocking:
- cv2.CascadeClassifier es un tipo C con atributos read-only,
  por lo que se sustituye rec.detector con un MagicMock completo
  en lugar de usar patch.object sobre métodos individuales.
"""

import pickle
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from tests.conftest import crear_imagen_bgr, crear_imagen_rostro


# ============================================================
# HELPERS
# ============================================================

def _mock_detector(faces: np.ndarray) -> MagicMock:
    """Crea un CascadeClassifier mockeado que devuelve los rostros dados."""
    det = MagicMock()
    det.detectMultiScale.return_value = faces
    return det


def _mock_modelo(label_id: int, distancia: float) -> MagicMock:
    """Crea un LBPH mockeado que predice siempre el mismo resultado."""
    m = MagicMock()
    m.predict.return_value = (label_id, distancia)
    return m


UN_ROSTRO = np.array([[10, 10, 80, 80]])
SIN_ROSTRO = np.array([]).reshape(0, 4)


# ============================================================
# TEST: __init__ — carga de recursos
# ============================================================

class TestCargaRecursos:

    def test_carga_exitosa_con_modelo_valido(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        assert rec.modelo is not None
        assert rec.detector is not None
        assert len(rec.label_map) > 0

    def test_label_map_contiene_personas(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        assert "Ana" in rec.label_map.values()
        assert "Luis" in rec.label_map.values()

    def test_error_si_no_existe_modelo_yml(self, tmp_project):
        from reconocer import ReconocedorFacial
        with pytest.raises(FileNotFoundError, match="modelo_rostros.yml"):
            ReconocedorFacial()

    def test_error_si_no_existe_label_map(self, tmp_project, modelo_entrenado):
        (tmp_project / "modelos" / "label_map.pkl").unlink()
        from reconocer import ReconocedorFacial
        with pytest.raises(FileNotFoundError, match="label_map.pkl"):
            ReconocedorFacial()

    def test_detecciones_sesion_inicia_vacia(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        assert rec.detecciones_sesion == {}

    def test_activo_inicia_en_false(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        assert rec.activo is False


# ============================================================
# TEST: procesar_frame
# ============================================================

class TestProcesarFrame:

    def test_retorna_tupla_frame_y_lista(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        frame = crear_imagen_bgr()
        resultado = rec.procesar_frame(frame)
        assert isinstance(resultado, tuple) and len(resultado) == 2
        assert isinstance(resultado[1], list)

    def test_frame_none_retorna_none_y_lista_vacia(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        frame_out, lista = rec.procesar_frame(None)
        assert frame_out is None
        assert lista == []

    def test_frame_sin_rostros_retorna_lista_vacia(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        # Sustituir detector con mock que no detecta nada
        rec.detector = _mock_detector(SIN_ROSTRO)
        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        assert resultados == []

    def test_resultado_tiene_campos_requeridos(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        rec.detector = _mock_detector(UN_ROSTRO)
        # Predicción: persona conocida (label 0, distancia baja)
        rec.modelo = _mock_modelo(label_id=0, distancia=20.0)

        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        assert len(resultados) == 1
        r = resultados[0]
        for campo in ("nombre", "confianza", "distancia", "posicion", "hora"):
            assert campo in r, f"Falta campo '{campo}' en el resultado"

    def test_confianza_en_rango_0_100(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo = _mock_modelo(label_id=0, distancia=30.0)

        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        for r in resultados:
            assert 0.0 <= r["confianza"] <= 100.0

    def test_posicion_tiene_4_enteros(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo = _mock_modelo(label_id=0, distancia=20.0)

        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        for r in resultados:
            assert len(r["posicion"]) == 4
            assert all(isinstance(v, int) for v in r["posicion"])

    def test_desconocido_cuando_distancia_supera_umbral(self, modelo_entrenado):
        """Distancia > UMBRAL_CONFIANZA (80) → nombre = 'Desconocido'."""
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo = _mock_modelo(label_id=0, distancia=999.0)

        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        assert resultados[0]["nombre"] == "Desconocido"

    def test_conocido_cuando_distancia_baja(self, modelo_entrenado):
        """Distancia < UMBRAL_CONFIANZA → el nombre viene del label_map."""
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        rec.detector = _mock_detector(UN_ROSTRO)
        label_id = 0
        rec.modelo = _mock_modelo(label_id=label_id, distancia=10.0)

        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        nombre_esperado = rec.label_map[label_id]
        assert resultados[0]["nombre"] == nombre_esperado

    def test_frame_no_cambia_dimensiones(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        rec.detector = _mock_detector(SIN_ROSTRO)
        frame = crear_imagen_bgr()
        h, w = frame.shape[:2]
        frame_out, _ = rec.procesar_frame(frame)
        assert frame_out.shape[:2] == (h, w)

    def test_multiples_rostros_en_frame(self, modelo_entrenado):
        """Cuando hay N rostros, el resultado tiene N entradas."""
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        dos_rostros = np.array([[10, 10, 80, 80], [200, 10, 80, 80]])
        rec.detector = _mock_detector(dos_rostros)
        rec.modelo = _mock_modelo(label_id=0, distancia=20.0)

        _, resultados = rec.procesar_frame(crear_imagen_bgr())
        assert len(resultados) == 2


# ============================================================
# TEST: historial de detecciones
# ============================================================

class TestHistorialDetecciones:

    def _procesar(self, rec, label_id: int, distancia: float):
        """Ejecuta un frame con la predicción indicada."""
        rec.detector = _mock_detector(UN_ROSTRO)
        rec.modelo = _mock_modelo(label_id=label_id, distancia=distancia)
        rec.procesar_frame(crear_imagen_bgr())

    def test_deteccion_conocida_se_registra(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        self._procesar(rec, label_id=0, distancia=10.0)
        persona = rec.label_map[0]
        assert persona in rec.detecciones_sesion

    def test_historial_tiene_campos_correctos(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        self._procesar(rec, label_id=0, distancia=10.0)
        datos = rec.detecciones_sesion[rec.label_map[0]]
        assert "confianza" in datos
        assert "hora" in datos
        assert "conteo" in datos

    def test_conteo_incrementa_con_repeticiones(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        for _ in range(3):
            self._procesar(rec, label_id=0, distancia=10.0)
        assert rec.detecciones_sesion[rec.label_map[0]]["conteo"] == 3

    def test_desconocido_no_se_registra(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        self._procesar(rec, label_id=0, distancia=999.0)  # Desconocido
        assert "Desconocido" not in rec.detecciones_sesion
        assert len(rec.detecciones_sesion) == 0

    def test_limpiar_vacia_el_historial(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        self._procesar(rec, label_id=0, distancia=10.0)
        rec.limpiar_detecciones()
        assert rec.detecciones_sesion == {}

    def test_obtener_detecciones_retorna_copia(self, modelo_entrenado):
        """Modificar la copia no afecta el historial interno."""
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        self._procesar(rec, label_id=0, distancia=10.0)
        copia = rec.obtener_detecciones()
        copia["Intruso"] = {}
        assert "Intruso" not in rec.detecciones_sesion

    def test_multiples_personas_en_historial(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        self._procesar(rec, label_id=0, distancia=10.0)
        self._procesar(rec, label_id=1, distancia=15.0)
        assert len(rec.detecciones_sesion) == 2


# ============================================================
# TEST: reconocer_desde_imagen
# ============================================================

class TestReconocerDesdeImagen:

    def test_error_si_archivo_no_existe(self, modelo_entrenado):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        with pytest.raises(FileNotFoundError):
            rec.reconocer_desde_imagen("/ruta/inexistente.jpg")

    def test_retorna_lista(self, modelo_entrenado, tmp_project):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        ruta = tmp_project / "test.jpg"
        cv2.imwrite(str(ruta), crear_imagen_bgr())
        resultado = rec.reconocer_desde_imagen(str(ruta))
        assert isinstance(resultado, list)

    def test_imagen_negra_sin_rostros(self, modelo_entrenado, tmp_project):
        from reconocer import ReconocedorFacial
        rec = ReconocedorFacial()
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        ruta = tmp_project / "negra.jpg"
        cv2.imwrite(str(ruta), img)
        assert rec.reconocer_desde_imagen(str(ruta)) == []
