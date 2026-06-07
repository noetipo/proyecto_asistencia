"""
test_gestor_modelos.py - Tests para gestor_modelos.py (Factory Pattern)
"""
import pytest
from pathlib import Path
from unittest.mock import patch


# ─────────────────────────────────────────────────────────────────
class TestCrearEntrenador:

    def test_lbph_retorna_instancia_correcta(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.lbph.entrenador import EntrenadorLBPH
        ent = GestorModelos.crear_entrenador("lbph")
        assert isinstance(ent, EntrenadorLBPH)

    def test_fisherfaces_retorna_instancia_correcta(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
        ent = GestorModelos.crear_entrenador("fisherfaces")
        assert isinstance(ent, EntrenadorFisherFaces)

    def test_facerecognition_retorna_instancia_correcta(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.facerecognition.entrenador import EntrenadorFaceRecognition
        ent = GestorModelos.crear_entrenador("facerecognition")
        assert isinstance(ent, EntrenadorFaceRecognition)

    def test_tipo_invalido_lanza_error(self, tmp_project):
        from gestor_modelos import GestorModelos
        with pytest.raises(ValueError, match="inválido"):
            GestorModelos.crear_entrenador("modelo_inexistente")

    def test_mayusculas_aceptadas(self, tmp_project):
        """El tipo se normaliza a minúsculas."""
        from gestor_modelos import GestorModelos
        from modelos.lbph.entrenador import EntrenadorLBPH
        assert isinstance(GestorModelos.crear_entrenador("LBPH"), EntrenadorLBPH)

    def test_espacios_aceptados(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.lbph.entrenador import EntrenadorLBPH
        assert isinstance(GestorModelos.crear_entrenador("  lbph  "), EntrenadorLBPH)


# ─────────────────────────────────────────────────────────────────
class TestCrearReconocedor:

    def test_lbph_retorna_instancia(self, modelo_lbph_entrenado, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.lbph.reconocedor import ReconocedorLBPH
        # El reconocedor por defecto busca en modelos_entrenados/lbph/ → hay que tener el modelo
        rec = GestorModelos.crear_reconocedor("lbph")
        assert isinstance(rec, ReconocedorLBPH)

    def test_fisherfaces_retorna_instancia(self, modelo_fisherfaces_entrenado, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
        rec = GestorModelos.crear_reconocedor("fisherfaces")
        assert isinstance(rec, ReconocedorFisherFaces)

    def test_tipo_invalido_lanza_error(self, tmp_project):
        from gestor_modelos import GestorModelos
        with pytest.raises(ValueError):
            GestorModelos.crear_reconocedor("desconocido")

    def test_facerecognition_sin_libreria_lanza_error(self, encodings_facerecognition, tmp_project):
        """Si face_recognition no está instalada, lanza ImportError o similar."""
        from gestor_modelos import GestorModelos
        with patch.dict("sys.modules", {"face_recognition": None}):
            with pytest.raises((ImportError, Exception)):
                GestorModelos.crear_reconocedor("facerecognition")


# ─────────────────────────────────────────────────────────────────
class TestCrearValidador:

    def test_lbph_retorna_instancia(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.lbph.validador import ValidadorLBPH
        assert isinstance(GestorModelos.crear_validador("lbph"), ValidadorLBPH)

    def test_fisherfaces_retorna_instancia(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.fisherfaces.validador import ValidadorFisherFaces
        assert isinstance(GestorModelos.crear_validador("fisherfaces"), ValidadorFisherFaces)

    def test_facerecognition_retorna_instancia(self, tmp_project):
        from gestor_modelos import GestorModelos
        from modelos.facerecognition.validador import ValidadorFaceRecognition
        assert isinstance(GestorModelos.crear_validador("facerecognition"), ValidadorFaceRecognition)

    def test_tipo_invalido_lanza_error(self, tmp_project):
        from gestor_modelos import GestorModelos
        with pytest.raises(ValueError):
            GestorModelos.crear_validador("no_existe")


# ─────────────────────────────────────────────────────────────────
class TestModeloEntrenado:

    def test_false_sin_archivos(self, tmp_project):
        from gestor_modelos import GestorModelos
        assert GestorModelos.modelo_entrenado("lbph") is False
        assert GestorModelos.modelo_entrenado("fisherfaces") is False
        assert GestorModelos.modelo_entrenado("facerecognition") is False

    def test_true_lbph_con_archivo(self, modelo_lbph_entrenado, tmp_project):
        from gestor_modelos import GestorModelos
        assert GestorModelos.modelo_entrenado("lbph") is True

    def test_true_fisherfaces_con_archivo(self, modelo_fisherfaces_entrenado, tmp_project):
        from gestor_modelos import GestorModelos
        assert GestorModelos.modelo_entrenado("fisherfaces") is True

    def test_true_facerecognition_con_encodings(self, encodings_facerecognition, tmp_project):
        from gestor_modelos import GestorModelos
        assert GestorModelos.modelo_entrenado("facerecognition") is True

    def test_tipo_desconocido_retorna_false(self, tmp_project):
        from gestor_modelos import GestorModelos
        assert GestorModelos.modelo_entrenado("no_existe") is False


# ─────────────────────────────────────────────────────────────────
class TestEstadoModelos:

    def test_retorna_dict_con_tres_claves(self, tmp_project):
        from gestor_modelos import GestorModelos
        estado = GestorModelos.estado_modelos()
        assert isinstance(estado, dict)
        assert "lbph"            in estado
        assert "fisherfaces"     in estado
        assert "facerecognition" in estado

    def test_todos_false_sin_archivos(self, tmp_project):
        from gestor_modelos import GestorModelos
        estado = GestorModelos.estado_modelos()
        assert all(v is False for v in estado.values())

    def test_lbph_true_cuando_entrenado(self, modelo_lbph_entrenado, tmp_project):
        from gestor_modelos import GestorModelos
        estado = GestorModelos.estado_modelos()
        assert estado["lbph"] is True
        assert estado["fisherfaces"] is False


# ─────────────────────────────────────────────────────────────────
class TestNombreDisplay:

    def test_lbph(self):
        from gestor_modelos import GestorModelos
        assert "LBPH" in GestorModelos.nombre_display("lbph")

    def test_fisherfaces(self):
        from gestor_modelos import GestorModelos
        assert "Fisher" in GestorModelos.nombre_display("fisherfaces")

    def test_facerecognition(self):
        from gestor_modelos import GestorModelos
        assert "Face" in GestorModelos.nombre_display("facerecognition")

    def test_desconocido_retorna_el_mismo(self):
        from gestor_modelos import GestorModelos
        assert GestorModelos.nombre_display("raro") == "raro"
