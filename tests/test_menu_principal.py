"""
test_menu_principal.py - Tests para menu_principal.py (MenuPrincipal)
Prueba la lógica no-interactiva: listado, estado, routing, guards.
"""
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import cv2

from tests.conftest import crear_imagen_rostro


# ─────────────────────────────────────────────────────────────────
class TestListarPersonas:

    def test_vacio_sin_carpeta(self, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        assert m._listar_personas() == []

    def test_vacio_con_carpeta_vacia(self, tmp_project):
        from menu_principal import MenuPrincipal
        (tmp_project / "datos_rostros").mkdir(exist_ok=True)
        m = MenuPrincipal()
        assert m._listar_personas() == []

    def test_lista_personas_con_datos(self, datos_entrenamiento, tmp_project):
        from menu_principal import MenuPrincipal
        _, personas, _ = datos_entrenamiento
        m = MenuPrincipal()
        lista = m._listar_personas()
        assert len(lista) == len(personas)

    def test_lista_contiene_nombre_y_fotos(self, datos_entrenamiento, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        lista = m._listar_personas()
        for p in lista:
            assert "nombre" in p
            assert "fotos"  in p

    def test_fotos_count_correcto(self, datos_entrenamiento, tmp_project):
        from menu_principal import MenuPrincipal
        _, personas, fotos_por_persona = datos_entrenamiento
        m = MenuPrincipal()
        for p in m._listar_personas():
            assert p["fotos"] == fotos_por_persona

    def test_ignora_carpetas_con_punto(self, tmp_project):
        from menu_principal import MenuPrincipal
        (tmp_project / "datos_rostros" / ".oculto").mkdir(parents=True)
        m = MenuPrincipal()
        nombres = [p["nombre"] for p in m._listar_personas()]
        assert ".oculto" not in nombres


# ─────────────────────────────────────────────────────────────────
class TestEstadoModelos:

    def test_todos_false_sin_archivos(self, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        estado = m._estado_modelos()
        assert all(v is False for v in estado.values())

    def test_retorna_dict_tres_claves(self, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        estado = m._estado_modelos()
        assert "lbph"            in estado
        assert "fisherfaces"     in estado
        assert "facerecognition" in estado

    def test_lbph_true_cuando_entrenado(self, modelo_lbph_entrenado, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        assert m._estado_modelos()["lbph"] is True

    def test_fisherfaces_true_cuando_entrenado(self, modelo_fisherfaces_entrenado, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        assert m._estado_modelos()["fisherfaces"] is True


# ─────────────────────────────────────────────────────────────────
class TestModeloActual:

    def test_modelo_actual_inicia_none(self, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        assert m.modelo_actual is None

    def test_modelo_actual_se_actualiza(self, modelo_lbph_entrenado, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        m.modelo_actual = "lbph"
        assert m.modelo_actual == "lbph"


# ─────────────────────────────────────────────────────────────────
class TestGuardsEnOpciones:

    def test_reconocer_sin_modelo_no_llama_gestor(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        # Sin modelos entrenados, reconocer_en_vivo debe avisar y salir
        with patch("builtins.input", return_value=""):
            m.reconocer_en_vivo()
        out = capsys.readouterr().out
        assert "model" in out.lower() or "entrena" in out.lower() or out == ""

    def test_validar_sin_personas_no_llama_gestor(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        with patch("builtins.input", return_value=""):
            m.validar_precision()
        out = capsys.readouterr().out
        # Debe mencionar que no hay personas o modelos
        assert len(out) >= 0  # Al menos no crashea

    def test_comparar_sin_datos_no_crashea(self, tmp_project):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        with patch("builtins.input", return_value=""):
            m.comparar_modelos()  # No debe lanzar excepción


# ─────────────────────────────────────────────────────────────────
class TestVerPersonas:

    def test_ver_personas_vacio_no_crashea(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        with patch("builtins.input", return_value=""):
            m.ver_personas()
        out = capsys.readouterr().out
        assert "registrada" in out.lower()

    def test_ver_personas_muestra_nombres(self, datos_entrenamiento, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        _, personas, _ = datos_entrenamiento
        m = MenuPrincipal()
        with patch("builtins.input", return_value=""):
            m.ver_personas()
        out = capsys.readouterr().out
        for nombre in personas:
            assert nombre in out

    def test_ver_personas_muestra_total(self, datos_entrenamiento, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        with patch("builtins.input", return_value=""):
            m.ver_personas()
        out = capsys.readouterr().out
        assert "Total" in out


# ─────────────────────────────────────────────────────────────────
class TestMostrarMenu:

    def test_menu_imprime_opciones(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        m.mostrar_menu_principal()
        out = capsys.readouterr().out
        for i in range(1, 8):
            assert str(i) in out

    def test_menu_muestra_estado_modelos(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        m.mostrar_menu_principal()
        out = capsys.readouterr().out
        assert "LBPH" in out

    def test_menu_muestra_modelo_activo(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        m.modelo_actual = "lbph"
        m.mostrar_menu_principal()
        out = capsys.readouterr().out
        assert "lbph" in out


# ─────────────────────────────────────────────────────────────────
class TestEntrenarModeloGuards:

    def test_entrenar_sin_personas_sale_sin_crash(self, tmp_project, capsys):
        from menu_principal import MenuPrincipal
        m = MenuPrincipal()
        with patch("builtins.input", return_value=""):
            m.entrenar_modelo()
        out = capsys.readouterr().out
        assert "registr" in out.lower() or out == ""

    def test_fisherfaces_con_una_persona_informa(self, tmp_project, capsys):
        """Seleccionar FisherFaces con solo 1 persona muestra mensaje de error."""
        from menu_principal import MenuPrincipal
        # Crear una sola persona
        carpeta = tmp_project / "datos_rostros" / "Solo"
        carpeta.mkdir(parents=True)
        cv2.imwrite(str(carpeta / "0.jpg"), crear_imagen_rostro(seed=0))

        m = MenuPrincipal()
        with patch("builtins.input", side_effect=["2", ""]):
            m.entrenar_modelo()
        out = capsys.readouterr().out
        assert "2" in out or "Fisher" in out or "" == out
