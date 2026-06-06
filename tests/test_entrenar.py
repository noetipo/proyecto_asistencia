"""
test_entrenar.py - Tests unitarios para entrenar.py
====================================================
Prueba el proceso de entrenamiento usando imágenes sintéticas
en un directorio temporal, sin tocar datos reales.
"""

import pickle
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.conftest import crear_imagen_rostro


# ============================================================
# TEST: validaciones previas al entrenamiento
# ============================================================

class TestValidaciones:

    def test_falla_si_no_existe_carpeta_datos(self, tmp_project):
        """Retorna False si datos_rostros/ no existe."""
        (tmp_project / "datos_rostros").rmdir()

        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is False

    def test_falla_si_carpeta_datos_vacia(self, tmp_project):
        """Retorna False si datos_rostros/ existe pero no tiene subcarpetas."""
        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is False

    def test_falla_si_personas_sin_imagenes(self, tmp_project):
        """Retorna False si las carpetas de personas están vacías."""
        (tmp_project / "datos_rostros" / "Vacía").mkdir(parents=True)

        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is False


# ============================================================
# TEST: flujo exitoso de entrenamiento
# ============================================================

class TestEntrenamientoExitoso:

    def test_retorna_true_con_datos_validos(self, datos_entrenamiento):
        """Retorna True cuando hay imágenes válidas para entrenar."""
        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is True

    def test_genera_archivo_modelo_yml(self, datos_entrenamiento):
        """Se crea el archivo modelos/modelo_rostros.yml."""
        carpeta_datos, _, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent

        import entrenar
        entrenar.entrenar_modelo()

        assert (proyecto / "modelos" / "modelo_rostros.yml").exists()

    def test_genera_archivo_label_map_pkl(self, datos_entrenamiento):
        """Se crea el archivo modelos/label_map.pkl."""
        carpeta_datos, _, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent

        import entrenar
        entrenar.entrenar_modelo()

        assert (proyecto / "modelos" / "label_map.pkl").exists()

    def test_label_map_contiene_todas_las_personas(self, datos_entrenamiento):
        """label_map.pkl mapea correctamente los IDs a nombres."""
        carpeta_datos, personas, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent

        import entrenar
        entrenar.entrenar_modelo()

        with open(str(proyecto / "modelos" / "label_map.pkl"), "rb") as f:
            label_map = pickle.load(f)

        assert len(label_map) == len(personas)
        assert set(label_map.values()) == set(personas)

    def test_label_map_ids_son_enteros(self, datos_entrenamiento):
        """Los IDs del label_map son enteros consecutivos desde 0."""
        carpeta_datos, personas, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent

        import entrenar
        entrenar.entrenar_modelo()

        with open(str(proyecto / "modelos" / "label_map.pkl"), "rb") as f:
            label_map = pickle.load(f)

        assert set(label_map.keys()) == set(range(len(personas)))

    def test_modelo_yml_es_cargable(self, datos_entrenamiento):
        """El modelo generado puede cargarse sin errores."""
        carpeta_datos, _, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent

        import entrenar
        entrenar.entrenar_modelo()

        reconocedor = cv2.face.LBPHFaceRecognizer_create()
        ruta_yml = str(proyecto / "modelos" / "modelo_rostros.yml")
        # No debe lanzar excepción
        reconocedor.read(ruta_yml)

    def test_modelo_cargado_puede_predecir(self, datos_entrenamiento):
        """El modelo entrenado puede hacer predicciones sobre imágenes nuevas."""
        carpeta_datos, personas, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent

        import entrenar
        entrenar.entrenar_modelo()

        reconocedor = cv2.face.LBPHFaceRecognizer_create()
        reconocedor.read(str(proyecto / "modelos" / "modelo_rostros.yml"))

        imagen_test = crear_imagen_rostro(seed=0, ruido=0.01)
        label_id, distancia = reconocedor.predict(imagen_test)

        # La predicción debe retornar un ID válido y una distancia numérica
        with open(str(proyecto / "modelos" / "label_map.pkl"), "rb") as f:
            label_map = pickle.load(f)

        assert label_id in label_map
        assert isinstance(distancia, float)
        assert distancia >= 0


# ============================================================
# TEST: robustez con imágenes problemáticas
# ============================================================

class TestRobustez:

    def test_ignora_archivos_no_jpg(self, tmp_project):
        """Archivos no-imagen en las carpetas no rompen el entrenamiento."""
        carpeta = tmp_project / "datos_rostros" / "Roberto"
        carpeta.mkdir(parents=True)

        # Fotos válidas
        for i in range(5):
            img = crear_imagen_rostro(seed=i)
            cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

        # Archivo extraño que no es imagen
        (carpeta / "notas.txt").write_text("esto no es una imagen")

        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is True

    def test_una_sola_persona_es_suficiente(self, tmp_project):
        """El modelo puede entrenarse con una sola persona."""
        carpeta = tmp_project / "datos_rostros" / "Solo"
        carpeta.mkdir(parents=True)

        for i in range(5):
            img = crear_imagen_rostro(seed=i)
            cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is True

    def test_multiples_personas(self, tmp_project):
        """Funciona correctamente con 5 personas distintas."""
        nombres = ["Ana", "Luis", "Carla", "Pedro", "Mia"]
        for seed_base, nombre in enumerate(nombres):
            carpeta = tmp_project / "datos_rostros" / nombre
            carpeta.mkdir(parents=True)
            for i in range(5):
                img = crear_imagen_rostro(seed=seed_base * 50 + i)
                cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

        import entrenar
        resultado = entrenar.entrenar_modelo()
        assert resultado is True

        with open(str(tmp_project / "modelos" / "label_map.pkl"), "rb") as f:
            label_map = pickle.load(f)

        assert len(label_map) == 5

    def test_crea_carpeta_modelos_si_no_existe(self, datos_entrenamiento):
        """Se crea modelos/ automáticamente si no existía."""
        carpeta_datos, _, _ = datos_entrenamiento
        proyecto = carpeta_datos.parent
        import shutil
        shutil.rmtree(str(proyecto / "modelos"))

        import entrenar
        resultado = entrenar.entrenar_modelo()

        assert resultado is True
        assert (proyecto / "modelos").exists()
