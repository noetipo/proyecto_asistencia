"""
conftest.py - Fixtures compartidos entre todos los tests
=========================================================
Proporciona:
  - Imágenes de rostro sintéticas (numpy arrays)
  - Modelo LBPH entrenado con datos ficticios
  - Directorios temporales aislados
  - Cliente HTTP para FastAPI
"""

import pickle
import shutil
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


# ============================================================
# HELPERS PARA GENERAR IMÁGENES SINTÉTICAS
# ============================================================

def crear_imagen_rostro(seed: int = 0, ruido: float = 0.05) -> np.ndarray:
    """
    Crea una imagen en escala de grises de 100x100 que simula un rostro.
    Cada seed genera un patrón diferente (simula personas distintas).
    """
    rng = np.random.default_rng(seed)
    base = np.zeros((100, 100), dtype=np.uint8)

    # Zona del rostro: elipse central más clara
    cv2.ellipse(base, (50, 50), (35, 45), 0, 0, 360, int(180 + seed * 20) % 256, -1)
    # Ojos
    cv2.circle(base, (35, 38), 6, int(60 + seed * 15) % 256, -1)
    cv2.circle(base, (65, 38), 6, int(60 + seed * 15) % 256, -1)
    # Nariz
    cv2.rectangle(base, (46, 50), (54, 62), int(100 + seed * 10) % 256, -1)
    # Boca
    cv2.ellipse(base, (50, 72), (14, 6), 0, 0, 180, int(80 + seed * 12) % 256, -1)

    # Agregar ruido gaussiano para variabilidad entre fotos de la misma persona
    ruido_arr = rng.normal(0, ruido * 255, base.shape).astype(np.int16)
    imagen = np.clip(base.astype(np.int16) + ruido_arr, 0, 255).astype(np.uint8)
    return imagen


def crear_imagen_bgr(seed: int = 0) -> np.ndarray:
    """Devuelve una imagen BGR (3 canales) de 480x640 con un rostro sintético."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rostro = crear_imagen_rostro(seed)
    # Colocar el rostro en el centro
    frame[190:290, 270:370] = cv2.cvtColor(rostro, cv2.COLOR_GRAY2BGR)
    return frame


# ============================================================
# FIXTURE: directorio temporal aislado
# ============================================================

@pytest.fixture
def tmp_project(tmp_path: Path, monkeypatch):
    """
    Cambia el directorio de trabajo a un proyecto temporal vacío
    con las subcarpetas necesarias. Cada test parte desde cero.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datos_rostros").mkdir()
    (tmp_path / "modelos").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "static").mkdir()
    # Copiar index.html real para que GET / pueda servirlo
    src = Path(__file__).parent.parent / "static" / "index.html"
    if src.exists():
        shutil.copy(src, tmp_path / "static" / "index.html")
    return tmp_path


# ============================================================
# FIXTURE: datos de entrenamiento sintéticos
# ============================================================

@pytest.fixture
def datos_entrenamiento(tmp_project: Path):
    """
    Crea 2 personas con 5 fotos cada una en datos_rostros/.
    Retorna (carpeta_datos, nombres, cantidad_fotos).
    """
    personas = ["Ana", "Luis"]
    fotos_por_persona = 5

    for seed_base, nombre in enumerate(personas):
        carpeta = tmp_project / "datos_rostros" / nombre
        carpeta.mkdir(parents=True)
        for i in range(fotos_por_persona):
            img = crear_imagen_rostro(seed=seed_base * 100 + i, ruido=0.03)
            cv2.imwrite(str(carpeta / f"{i}.jpg"), img)

    return tmp_project / "datos_rostros", personas, fotos_por_persona


# ============================================================
# FIXTURE: modelo LBPH pre-entrenado
# ============================================================

@pytest.fixture
def modelo_entrenado(datos_entrenamiento):
    """
    Entrena un modelo LBPH con los datos sintéticos y guarda los archivos
    en modelos/. Retorna la ruta de modelos/.
    """
    carpeta_datos, personas, _ = datos_entrenamiento
    proyecto = carpeta_datos.parent
    carpeta_modelos = proyecto / "modelos"
    carpeta_modelos.mkdir(exist_ok=True)

    imagenes = []
    etiquetas = []
    label_map = {}

    for label_id, nombre in enumerate(personas):
        label_map[label_id] = nombre
        carpeta_persona = carpeta_datos / nombre
        for ruta in sorted(carpeta_persona.glob("*.jpg")):
            img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
            imagenes.append(img)
            etiquetas.append(label_id)

    reconocedor = cv2.face.LBPHFaceRecognizer_create()
    reconocedor.train(imagenes, np.array(etiquetas))
    reconocedor.save(str(carpeta_modelos / "modelo_rostros.yml"))

    with open(str(carpeta_modelos / "label_map.pkl"), "wb") as f:
        pickle.dump(label_map, f)

    return carpeta_modelos


# ============================================================
# FIXTURE: cliente HTTP para FastAPI (sin cámara real)
# ============================================================

@pytest_asyncio.fixture
async def cliente_api(tmp_project: Path, modelo_entrenado):
    """
    Levanta la aplicación FastAPI con cámara mockeada y modelo real.
    Retorna un AsyncClient listo para hacer peticiones.
    """
    # Parchar VideoCapture para evitar la cámara física
    mock_camara = MagicMock()
    mock_camara.isOpened.return_value = True
    mock_camara.read.return_value = (True, crear_imagen_bgr(seed=0))
    mock_camara.set.return_value = None
    mock_camara.release.return_value = None

    with patch("cv2.VideoCapture", return_value=mock_camara):
        # Importar app después de parchear para que el lifespan use el mock
        import importlib
        import main as main_module
        importlib.reload(main_module)

        async with AsyncClient(
            transport=ASGITransport(app=main_module.app),
            base_url="http://test",
        ) as client:
            yield client


@pytest.fixture
def cliente_api_sin_modelo(tmp_project: Path):
    """Cliente API sin modelo entrenado (para probar manejo de errores)."""
    return tmp_project  # Solo provee el directorio; el cliente se crea en el test


# ============================================================
# FIXTURES NUEVOS: módulos lbph / fisherfaces / facerecognition
# ============================================================

@pytest.fixture
def modelo_lbph_entrenado(datos_entrenamiento, tmp_project):
    """
    Entrena EntrenadorLBPH con datos sintéticos y guarda en
    modelos_entrenados/lbph/. Retorna la carpeta de salida.
    """
    from modelos.lbph.entrenador import EntrenadorLBPH
    carpeta_salida = tmp_project / "modelos_entrenados" / "lbph"
    ent = EntrenadorLBPH(
        carpeta_datos=str(tmp_project / "datos_rostros"),
        carpeta_salida=str(carpeta_salida),
    )
    ent.entrenar()
    return carpeta_salida


@pytest.fixture
def modelo_fisherfaces_entrenado(datos_entrenamiento, tmp_project):
    """
    Entrena EntrenadorFisherFaces con 2 personas sintéticas y guarda en
    modelos_entrenados/fisherfaces/. Retorna la carpeta de salida.
    """
    from modelos.fisherfaces.entrenador import EntrenadorFisherFaces
    carpeta_salida = tmp_project / "modelos_entrenados" / "fisherfaces"
    ent = EntrenadorFisherFaces(
        carpeta_datos=str(tmp_project / "datos_rostros"),
        carpeta_salida=str(carpeta_salida),
    )
    ent.entrenar()
    return carpeta_salida


@pytest.fixture
def encodings_facerecognition(datos_entrenamiento, tmp_project):
    """
    Crea encodings sintéticos (sin instalar face_recognition) para probar
    el reconocedor y validador. Retorna la carpeta modelos_entrenados/facerecognition/.
    """
    import numpy as np

    _, personas, _ = datos_entrenamiento
    label_map = {i: nombre for i, nombre in enumerate(personas)}
    encodings, etiquetas = [], []

    rng = np.random.default_rng(42)
    for label_id, _ in enumerate(personas):
        for _ in range(5):
            enc = rng.random(128).astype(np.float64)
            encodings.append(enc)
            etiquetas.append(label_id)

    carpeta = tmp_project / "modelos_entrenados" / "facerecognition"
    carpeta.mkdir(parents=True, exist_ok=True)

    datos = {"encodings": encodings, "etiquetas": etiquetas, "label_map": label_map}
    with open(str(carpeta / "encodings.pkl"), "wb") as f:
        pickle.dump(datos, f)
    with open(str(carpeta / "label_map.pkl"), "wb") as f:
        pickle.dump(label_map, f)

    metricas = {
        "modelo": "facerecognition",
        "fps_estimado": 28,
        "tiempo_total": 90.0,
    }
    import json
    with open(str(carpeta / "metricas.json"), "w") as f:
        json.dump(metricas, f)

    return carpeta
