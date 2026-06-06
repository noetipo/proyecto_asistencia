"""
test_main.py - Tests de integración para main.py (FastAPI)
===========================================================
ASGITransport de httpx no dispara el lifespan automáticamente,
por eso configuramos main.estado directamente en el fixture
en lugar de depender del lifespan.
"""

import cv2
import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from unittest.mock import MagicMock, patch

from tests.conftest import crear_imagen_bgr


# ============================================================
# HELPERS
# ============================================================

def _mock_camara() -> MagicMock:
    cam = MagicMock()
    cam.isOpened.return_value = True
    cam.read.return_value = (True, crear_imagen_bgr(seed=0))
    cam.set.return_value = None
    cam.release.return_value = None
    return cam


def _jpeg_bytes(seed: int = 0) -> bytes:
    frame = crear_imagen_bgr(seed=seed)
    _, buf = cv2.imencode(".jpg", frame)
    return buf.tobytes()


# ============================================================
# FIXTURES
# ============================================================

@pytest_asyncio.fixture
async def app_con_modelo(tmp_project, modelo_entrenado):
    """
    App FastAPI con modelo real y estado configurado manualmente.
    No dependemos del lifespan para garantizar que estado["reconocedor"]
    esté disponible en los tests.
    """
    import main
    from reconocer import ReconocedorFacial

    rec = ReconocedorFacial()  # Usa tmp_project/modelos/ gracias a monkeypatch.chdir
    cam = _mock_camara()

    # Configurar estado global de main antes de cada test
    main.estado["reconocedor"]  = rec
    main.estado["modelo_ok"]    = True
    main.estado["camara"]       = cam
    main.estado["error_modelo"] = ""

    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        yield client, main

    # Limpiar estado para no contaminar otros tests
    main.estado["reconocedor"]  = None
    main.estado["modelo_ok"]    = False
    main.estado["camara"]       = None


@pytest_asyncio.fixture
async def app_sin_modelo(tmp_project):
    """App FastAPI sin modelo entrenado."""
    import main

    main.estado["reconocedor"]  = None
    main.estado["modelo_ok"]    = False
    main.estado["camara"]       = _mock_camara()
    main.estado["error_modelo"] = "Modelo no encontrado"

    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        yield client

    main.estado["camara"] = None


# ============================================================
# TEST: GET /api/estado
# ============================================================

class TestEstado:

    @pytest.mark.asyncio
    async def test_estado_200(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.get("/api/estado")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_servidor_activo_es_true(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/estado")).json()
        assert data["servidor_activo"] is True

    @pytest.mark.asyncio
    async def test_modelo_cargado_con_modelo(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/estado")).json()
        assert data["modelo_cargado"] is True

    @pytest.mark.asyncio
    async def test_modelo_cargado_sin_modelo(self, app_sin_modelo):
        data = (await app_sin_modelo.get("/api/estado")).json()
        assert data["modelo_cargado"] is False

    @pytest.mark.asyncio
    async def test_personas_modelo_lista(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/estado")).json()
        assert isinstance(data["personas_modelo"], list)
        assert "Ana" in data["personas_modelo"]
        assert "Luis" in data["personas_modelo"]

    @pytest.mark.asyncio
    async def test_timestamp_en_respuesta(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/estado")).json()
        assert "timestamp" in data

    @pytest.mark.asyncio
    async def test_camara_activa_es_bool(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/estado")).json()
        assert isinstance(data["camara_activa"], bool)


# ============================================================
# TEST: GET /
# ============================================================

class TestPaginaPrincipal:

    @pytest.mark.asyncio
    async def test_raiz_200(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.get("/")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_raiz_es_html(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.get("/")
        assert "text/html" in resp.headers.get("content-type", "")

    @pytest.mark.asyncio
    async def test_raiz_contiene_titulo(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.get("/")
        assert "Reconocimiento Facial" in resp.text


# ============================================================
# TEST: GET /api/personas
# ============================================================

class TestPersonas:

    @pytest.mark.asyncio
    async def test_personas_200(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.get("/api/personas")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_estructura_respuesta(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/personas")).json()
        for campo in ("personas", "total", "modelo_activo", "timestamp"):
            assert campo in data

    @pytest.mark.asyncio
    async def test_lista_vacia_al_inicio(self, app_con_modelo):
        cliente, mod = app_con_modelo
        mod.estado["reconocedor"].limpiar_detecciones()
        data = (await cliente.get("/api/personas")).json()
        assert data["personas"] == []
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_modelo_activo_true(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.get("/api/personas")).json()
        assert data["modelo_activo"] is True

    @pytest.mark.asyncio
    async def test_sin_modelo_retorna_false(self, app_sin_modelo):
        data = (await app_sin_modelo.get("/api/personas")).json()
        assert data["modelo_activo"] is False
        assert data["personas"] == []

    @pytest.mark.asyncio
    async def test_refleja_detecciones_registradas(self, app_con_modelo):
        cliente, mod = app_con_modelo
        rec = mod.estado["reconocedor"]
        rec.limpiar_detecciones()
        rec._registrar_deteccion("Ana", 88.5)

        data = (await cliente.get("/api/personas")).json()
        nombres = [p["nombre"] for p in data["personas"]]
        assert "Ana" in nombres

    @pytest.mark.asyncio
    async def test_persona_tiene_campos_requeridos(self, app_con_modelo):
        cliente, mod = app_con_modelo
        rec = mod.estado["reconocedor"]
        rec.limpiar_detecciones()
        rec._registrar_deteccion("Luis", 75.0)

        data = (await cliente.get("/api/personas")).json()
        persona = data["personas"][0]
        for campo in ("nombre", "confianza", "hora", "conteo"):
            assert campo in persona

    @pytest.mark.asyncio
    async def test_total_coincide_con_cantidad(self, app_con_modelo):
        cliente, mod = app_con_modelo
        rec = mod.estado["reconocedor"]
        rec.limpiar_detecciones()
        rec._registrar_deteccion("Ana", 90.0)
        rec._registrar_deteccion("Luis", 80.0)

        data = (await cliente.get("/api/personas")).json()
        assert data["total"] == 2
        assert len(data["personas"]) == 2


# ============================================================
# TEST: DELETE /api/personas
# ============================================================

class TestLimpiarPersonas:

    @pytest.mark.asyncio
    async def test_delete_200(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.delete("/api/personas")
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_delete_vacia_historial(self, app_con_modelo):
        cliente, mod = app_con_modelo
        mod.estado["reconocedor"]._registrar_deteccion("Ana", 90.0)

        await cliente.delete("/api/personas")

        data = (await cliente.get("/api/personas")).json()
        assert data["total"] == 0

    @pytest.mark.asyncio
    async def test_delete_incluye_mensaje(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.delete("/api/personas")).json()
        assert "mensaje" in data


# ============================================================
# TEST: POST /api/subir-imagen
# ============================================================

class TestSubirImagen:

    @pytest.mark.asyncio
    async def test_jpeg_valido_200(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("foto.jpg", _jpeg_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_estructura_respuesta(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("foto.jpg", _jpeg_bytes(), "image/jpeg")},
        )).json()
        for campo in ("rostros_detectados", "resultados", "archivo", "timestamp"):
            assert campo in data

    @pytest.mark.asyncio
    async def test_nombre_archivo_en_respuesta(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("mi_foto.jpg", _jpeg_bytes(), "image/jpeg")},
        )).json()
        assert data["archivo"] == "mi_foto.jpg"

    @pytest.mark.asyncio
    async def test_resultados_es_lista(self, app_con_modelo):
        cliente, _ = app_con_modelo
        data = (await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("foto.jpg", _jpeg_bytes(), "image/jpeg")},
        )).json()
        assert isinstance(data["resultados"], list)

    @pytest.mark.asyncio
    async def test_tipo_invalido_400(self, app_con_modelo):
        cliente, _ = app_con_modelo
        resp = await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("doc.pdf", b"%PDF content", "application/pdf")},
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_archivo_muy_grande_400(self, app_con_modelo):
        cliente, _ = app_con_modelo
        datos_grandes = b"\xff\xd8\xff" + b"0" * (11 * 1024 * 1024)
        resp = await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("enorme.jpg", datos_grandes, "image/jpeg")},
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_sin_modelo_503(self, app_sin_modelo):
        resp = await app_sin_modelo.post(
            "/api/subir-imagen",
            files={"archivo": ("foto.jpg", _jpeg_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 503

    @pytest.mark.asyncio
    async def test_imagen_negra_cero_rostros(self, app_con_modelo):
        cliente, _ = app_con_modelo
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        data = (await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("negra.jpg", buf.tobytes(), "image/jpeg")},
        )).json()
        assert data["rostros_detectados"] == 0
        assert data["resultados"] == []

    @pytest.mark.asyncio
    async def test_png_valido_200(self, app_con_modelo):
        cliente, _ = app_con_modelo
        _, buf = cv2.imencode(".png", crear_imagen_bgr())
        resp = await cliente.post(
            "/api/subir-imagen",
            files={"archivo": ("foto.png", buf.tobytes(), "image/png")},
        )
        assert resp.status_code == 200


# ============================================================
# TEST: GET /api/video
# ============================================================

def _fake_stream_generator():
    """Generador MJPEG finito (2 frames) para tests."""
    frame = crear_imagen_bgr()
    _, jpeg = cv2.imencode(".jpg", frame)
    payload = jpeg.tobytes()
    for _ in range(2):
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + payload +
            b"\r\n"
        )


class TestStreamVideo:

    @pytest.mark.asyncio
    async def test_video_content_type_mjpeg(self, app_con_modelo):
        """El endpoint /api/video responde con Content-Type MJPEG."""
        cliente, mod = app_con_modelo
        with patch("main._stream_video", return_value=_fake_stream_generator()):
            async with cliente.stream("GET", "/api/video") as resp:
                assert resp.status_code == 200
                ct = resp.headers.get("content-type", "")
                assert "multipart/x-mixed-replace" in ct

    @pytest.mark.asyncio
    async def test_video_contiene_boundary_frame(self, app_con_modelo):
        """El stream incluye el boundary '--frame' en el cuerpo."""
        cliente, mod = app_con_modelo
        chunks = []
        with patch("main._stream_video", return_value=_fake_stream_generator()):
            async with cliente.stream("GET", "/api/video") as resp:
                async for chunk in resp.aiter_bytes():
                    chunks.append(chunk)
        cuerpo = b"".join(chunks)
        assert b"--frame" in cuerpo

    @pytest.mark.asyncio
    async def test_video_contiene_jpeg_header(self, app_con_modelo):
        """Cada parte del stream tiene cabecera Content-Type: image/jpeg."""
        cliente, mod = app_con_modelo
        chunks = []
        with patch("main._stream_video", return_value=_fake_stream_generator()):
            async with cliente.stream("GET", "/api/video") as resp:
                async for chunk in resp.aiter_bytes():
                    chunks.append(chunk)
        cuerpo = b"".join(chunks)
        assert b"Content-Type: image/jpeg" in cuerpo
