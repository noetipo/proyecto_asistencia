"""
gestor_modelos.py - Factory Pattern para los 3 modelos de reconocimiento
Carga dinámicamente entrenadores, reconocedores y validadores.
"""
import logging

log = logging.getLogger(__name__)

TIPOS_VALIDOS = ("lbph", "fisherfaces", "facerecognition")

NOMBRES_DISPLAY = {
    "lbph"           : "LBPH (Local Binary Patterns)",
    "fisherfaces"    : "FisherFaces (LDA)",
    "facerecognition": "Face Recognition (Deep Learning)",
}


class GestorModelos:

    # ------------------------------------------------------------------
    @staticmethod
    def crear_entrenador(tipo: str):
        tipo = tipo.lower().strip()
        if tipo not in TIPOS_VALIDOS:
            raise ValueError(f"Tipo inválido: '{tipo}'. Válidos: {TIPOS_VALIDOS}")

        if tipo == "lbph":
            from modelos.lbph.entrenador import EntrenadorLBPH
            return EntrenadorLBPH()

        if tipo == "fisherfaces":
            from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
            return EntrenadorFisherFaces()

        if tipo == "facerecognition":
            from modelos.facerecognition.entrenador import EntrenadorFaceRecognition
            return EntrenadorFaceRecognition()

    # ------------------------------------------------------------------
    @staticmethod
    def crear_reconocedor(tipo: str):
        tipo = tipo.lower().strip()
        if tipo not in TIPOS_VALIDOS:
            raise ValueError(f"Tipo inválido: '{tipo}'.")

        if tipo == "lbph":
            from modelos.lbph.reconocedor import ReconocedorLBPH
            return ReconocedorLBPH()

        if tipo == "fisherfaces":
            from modelos.fisherfaces.reconocedor import ReconocedorFisherFaces
            return ReconocedorFisherFaces()

        if tipo == "facerecognition":
            from modelos.facerecognition.reconocedor import ReconocedorFaceRecognition
            return ReconocedorFaceRecognition()

    # ------------------------------------------------------------------
    @staticmethod
    def crear_validador(tipo: str):
        tipo = tipo.lower().strip()
        if tipo not in TIPOS_VALIDOS:
            raise ValueError(f"Tipo inválido: '{tipo}'.")

        if tipo == "lbph":
            from modelos.lbph.validador import ValidadorLBPH
            return ValidadorLBPH()

        if tipo == "fisherfaces":
            from modelos.fisherfaces.validador import ValidadorFisherFaces
            return ValidadorFisherFaces()

        if tipo == "facerecognition":
            from modelos.facerecognition.validador import ValidadorFaceRecognition
            return ValidadorFaceRecognition()

    # ------------------------------------------------------------------
    @staticmethod
    def modelo_entrenado(tipo: str) -> bool:
        from pathlib import Path
        tipo = tipo.lower().strip()

        rutas = {
            "lbph"           : "modelos_entrenados/lbph/modelo_rostros.yml",
            "fisherfaces"    : "modelos_entrenados/fisherfaces/modelo_rostros.yml",
            "facerecognition": "modelos_entrenados/facerecognition/encodings.pkl",
        }
        ruta = rutas.get(tipo)
        return Path(ruta).exists() if ruta else False

    # ------------------------------------------------------------------
    @staticmethod
    def nombre_display(tipo: str) -> str:
        return NOMBRES_DISPLAY.get(tipo.lower(), tipo)

    # ------------------------------------------------------------------
    @staticmethod
    def estado_modelos() -> dict:
        return {
            t: GestorModelos.modelo_entrenado(t)
            for t in TIPOS_VALIDOS
        }
