"""
main.py - Servidor FastAPI para el sistema de reconocimiento facial
===================================================================
Endpoints:
  GET  /                          Interfaz web
  GET  /api/video                 Stream MJPEG en vivo
  GET  /api/estado                Estado del sistema
  GET  /api/personas              Personas detectadas en la sesión
  DELETE /api/personas            Limpiar historial

  POST /api/registrar/iniciar     Iniciar sesión de registro
  POST /api/registrar/capturar    Capturar una foto del rostro actual
  GET  /api/registrar/estado      Progreso del registro activo
  POST /api/registrar/cancelar    Cancelar registro en curso

  POST /api/entrenar              Lanzar entrenamiento del modelo
  GET  /api/entrenar/estado       Estado del entrenamiento

  GET  /api/personas-registradas          Lista de personas con fotos
  DELETE /api/personas-registradas/{n}   Eliminar persona
  POST /api/subir-imagen          Analizar imagen subida
"""

import asyncio
import cv2
import io
import logging
import os
import shutil
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reconocer import ReconocedorFacial
from gestor_modelos import GestorModelos, TIPOS_VALIDOS as MODELOS_TIPOS_VALIDOS

# ============================================================
# CONFIGURACIÓN
# ============================================================
HOST             = "0.0.0.0"
PORT             = 8000
CARPETA_DATOS    = "datos_rostros"
CARPETA_MODELOS  = "modelos"
CARPETA_LOGS     = "logs"
STATIC_DIR       = "static"
INDEX_HTML       = "static/index.html"
MAX_UPLOAD_MB    = 10
JPEG_CALIDAD     = 85
FOTOS_REGISTRO   = 30       # Fotos por persona
SCALE_FACTOR     = 1.3
MIN_VECINOS      = 5
MIN_TAMANO       = (60, 60)
TAMANO_ROI       = (100, 100)

# ============================================================
# LOGGING
# ============================================================
os.makedirs(CARPETA_LOGS, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(f"{CARPETA_LOGS}/servidor.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ============================================================
# ESTADO GLOBAL
# ============================================================
estado = {
    "reconocedor"   : None,
    "camara"        : None,
    "detector"      : None,   # Haar Cascade compartido
    "modelo_ok"     : False,
    "modelo_tipo"   : "lbph", # lbph | fisherfaces | facerecognition
    "error_modelo"  : "",
    "inicio"        : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    # --- Registro ---
    "registro": {
        "activo"          : False,
        "nombre"          : "",
        "fotos_capturadas": 0,
        "fotos_objetivo"  : FOTOS_REGISTRO,
        "ultimo_error"    : "",
    },
    # --- Entrenamiento ---
    "entrenamiento": {
        "en_progreso": False,
        "completado"  : False,
        "error"       : "",
        "timestamp"   : "",
        "tipo"        : "",
    },
}

# Lock para serializar lecturas de cámara entre threads (asyncio.to_thread)
_camara_lock = threading.Lock()


# ============================================================
# LIFESPAN
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Iniciando servidor...")
    _inicializar_detector()
    _inicializar_reconocedor()
    _inicializar_camara()
    yield
    log.info("Deteniendo servidor...")
    _liberar_recursos()


def _inicializar_detector():
    ruta = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    det = cv2.CascadeClassifier(ruta)
    if det.empty():
        log.error("No se pudo cargar Haar Cascade.")
        return
    estado["detector"] = det
    log.info("Detector Haar Cascade listo.")


def _inicializar_reconocedor(tipo: str = None):
    """Carga el reconocedor para el tipo indicado (lbph|fisherfaces) o el activo."""
    tipo = (tipo or estado.get("modelo_tipo", "lbph")).strip().lower()
    estado["modelo_tipo"] = tipo
    try:
        rec = GestorModelos.crear_reconocedor(tipo)
        estado["reconocedor"] = rec
        estado["modelo_ok"]   = True
        log.info(f"Reconocedor {tipo} cargado.")
    except FileNotFoundError as e:
        # Intentar fallback al modelo original (modelos/modelo_rostros.yml)
        try:
            estado["reconocedor"] = ReconocedorFacial()
            estado["modelo_ok"]   = True
            estado["modelo_tipo"] = "lbph"
            log.info("Reconocedor original cargado (fallback).")
        except Exception:
            estado["modelo_ok"]    = False
            estado["error_modelo"] = str(e)
            log.warning(f"Modelo no encontrado: {e}")
    except Exception as e:
        estado["modelo_ok"]    = False
        estado["error_modelo"] = str(e)
        log.error(f"Error al cargar reconocedor: {e}")


def _inicializar_camara():
    cam = cv2.VideoCapture(0)
    if cam.isOpened():
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cam.set(cv2.CAP_PROP_FPS, 30)
        estado["camara"] = cam
        log.info("Cámara lista.")
    else:
        estado["camara"] = None
        log.warning("No se pudo abrir la cámara.")


def _liberar_recursos():
    if estado["camara"] and estado["camara"].isOpened():
        estado["camara"].release()
    if estado["reconocedor"]:
        estado["reconocedor"].liberar()


# ============================================================
# FASTAPI APP
# ============================================================
app = FastAPI(
    title    = "Sistema de Reconocimiento Facial",
    version  = "2.0.0",
    lifespan = lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
if Path(STATIC_DIR).exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ============================================================
# HELPERS INTERNOS
# ============================================================

def _leer_frame():
    """Lectura síncrona de la cámara (usar solo desde threads)."""
    cam = estado["camara"]
    if not cam or not cam.isOpened():
        return None
    with _camara_lock:
        ok, frame = cam.read()
    return frame if ok else None


async def _leer_frame_async():
    """Lectura de cámara no-bloqueante para el event loop de asyncio."""
    cam = estado["camara"]
    if not cam or not cam.isOpened():
        return None

    def _read():
        with _camara_lock:
            ok, frame = cam.read()
        return frame if ok else None

    return await asyncio.to_thread(_read)


def _detectar_rostro_en_frame(frame):
    """
    Aplica Haar Cascade al frame y retorna (roi_gris, coordenadas) del
    primer rostro encontrado, o (None, None) si no hay ninguno.
    El ROI se preprocesa con CLAHE — mismo pipeline que usa reconocer.py.
    """
    det = estado["detector"]
    if det is None or frame is None:
        return None, None

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = cv2.equalizeHist(gris)

    rostros = det.detectMultiScale(
        gris, scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_VECINOS, minSize=MIN_TAMANO,
    )

    if len(rostros) == 0:
        return None, None
    if len(rostros) > 1:
        return None, "multiples"

    x, y, w, h = rostros[0]
    roi = cv2.resize(gris[y:y+h, x:x+w], TAMANO_ROI)
    return roi, (x, y, w, h)


def _crear_imagen_error(msg: str):
    import numpy as np
    img = np.zeros((480, 640, 3), dtype="uint8")
    cv2.putText(img, msg, (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return img


# ============================================================
# STREAM DE VIDEO
# ============================================================

STREAM_FPS = 20          # Máximo FPS por cliente de stream
STREAM_INTERVALO = 1.0 / STREAM_FPS


async def _stream_video():
    cam = estado["camara"]
    if cam is None or not cam.isOpened():
        img = _crear_imagen_error("Camara no disponible")
        _, jpeg = cv2.imencode(".jpg", img)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        return

    loop = asyncio.get_event_loop()
    while True:
        try:
            t0 = loop.time()

            # Lectura no-bloqueante: cede el event loop mientras espera el frame
            frame = await _leer_frame_async()
            if frame is None:
                await asyncio.sleep(0.1)
                continue

            # Anotar según el modo activo
            if estado["registro"]["activo"]:
                frame = _anotar_modo_registro(frame)
            elif estado["modelo_ok"] and estado["reconocedor"]:
                frame, _ = estado["reconocedor"].procesar_frame(frame)
                nombre_modelo = estado.get("modelo_tipo", "lbph").upper()
                cv2.rectangle(frame, (0, 0), (200, 22), (20, 20, 60), -1)
                cv2.putText(frame, f"Modelo: {nombre_modelo}",
                    (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 220, 255), 1)
            else:
                cv2.putText(frame,
                    "Sin modelo - Registra personas y entrena",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)

            _, jpeg = cv2.imencode(".jpg", frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, JPEG_CALIDAD])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + jpeg.tobytes() + b"\r\n")

            # Pausa controlada para ceder el event loop entre frames
            elapsed = loop.time() - t0
            await asyncio.sleep(max(0.0, STREAM_INTERVALO - elapsed))

        except Exception as e:
            log.error(f"Error en stream: {e}")
            await asyncio.sleep(0.5)


def _anotar_modo_registro(frame):
    """Dibuja indicadores del modo registro en el frame."""
    det = estado["detector"]
    reg = estado["registro"]

    if det:
        gris = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        rostros = det.detectMultiScale(
            gris, scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_VECINOS, minSize=MIN_TAMANO,
        )
        for (x, y, w, h) in rostros:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 100), 2)

    n     = reg["fotos_capturadas"]
    total = reg["fotos_objetivo"]
    nombre = reg["nombre"]

    # Banner superior
    cv2.rectangle(frame, (0, 0), (640, 40), (20, 20, 60), -1)
    cv2.putText(frame,
        f"REGISTRO: {nombre}  |  {n}/{total} fotos",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 220, 255), 2)

    # Barra de progreso
    pct = int((n / max(total, 1)) * 620)
    cv2.rectangle(frame, (10, 455), (630, 468), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, 455), (10 + pct, 468), (0, 200, 80), -1)

    return frame


# ============================================================
# RUTAS: SISTEMA
# ============================================================

@app.get("/")
async def pagina_principal():
    if Path(INDEX_HTML).exists():
        return FileResponse(INDEX_HTML, media_type="text/html")
    from fastapi.responses import HTMLResponse
    return HTMLResponse("<h1>index.html no encontrado</h1>")


@app.get("/api/video")
async def stream_video():
    return StreamingResponse(
        _stream_video(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/estado")
async def obtener_estado():
    cam_ok = estado["camara"] is not None and estado["camara"].isOpened()
    personas = list(estado["reconocedor"].label_map.values()) \
               if estado["modelo_ok"] and estado["reconocedor"] else []
    return JSONResponse({
        "servidor_activo" : True,
        "modelo_cargado"  : estado["modelo_ok"],
        "modelo_tipo"     : estado.get("modelo_tipo", "lbph"),
        "camara_activa"   : cam_ok,
        "personas_modelo" : personas,
        "inicio_servidor" : estado["inicio"],
        "error_modelo"    : estado.get("error_modelo", ""),
        "timestamp"       : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.get("/api/modelos")
async def listar_modelos():
    """Retorna el estado (entrenado o no) de los 3 modelos."""
    modelos_info = []
    for tipo in ("lbph", "fisherfaces", "facerecognition"):
        entrenado = GestorModelos.modelo_entrenado(tipo)
        modelos_info.append({
            "tipo"     : tipo,
            "nombre"   : GestorModelos.nombre_display(tipo),
            "entrenado": entrenado,
            "activo"   : tipo == estado.get("modelo_tipo", "lbph") and estado["modelo_ok"],
        })
    return JSONResponse({"modelos": modelos_info})


@app.post("/api/modelo-activo")
async def cambiar_modelo_activo(body: dict):
    """Cambia el modelo de reconocimiento activo (lbph | fisherfaces)."""
    tipo = body.get("tipo", "lbph").strip().lower()
    if not GestorModelos.modelo_entrenado(tipo):
        raise HTTPException(400, f"El modelo '{tipo}' no está entrenado todavía.")
    _inicializar_reconocedor(tipo)
    return JSONResponse({
        "ok"   : True,
        "tipo" : estado["modelo_tipo"],
        "nombre": GestorModelos.nombre_display(estado["modelo_tipo"]),
    })


@app.get("/api/personas")
async def obtener_personas():
    if not estado["modelo_ok"] or not estado["reconocedor"]:
        return JSONResponse({
            "personas": [], "total": 0, "modelo_activo": False,
            "error": estado.get("error_modelo", "Modelo no cargado"),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
    det = estado["reconocedor"].obtener_detecciones()
    lista = sorted([
        {"nombre": n, "confianza": d["confianza"],
         "hora": d["hora"], "conteo": d["conteo"]}
        for n, d in det.items()
    ], key=lambda x: x["hora"], reverse=True)
    return JSONResponse({
        "personas": lista, "total": len(lista),
        "modelo_activo": True,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


@app.delete("/api/personas")
async def limpiar_detecciones():
    if estado["reconocedor"]:
        estado["reconocedor"].limpiar_detecciones()
    return JSONResponse({"mensaje": "Historial limpiado."})


@app.post("/api/subir-imagen")
async def analizar_imagen(archivo: UploadFile = File(...)):
    tipos_validos = {"image/jpeg", "image/jpg", "image/png", "image/bmp", "image/webp"}
    if archivo.content_type not in tipos_validos:
        raise HTTPException(400, f"Tipo no soportado: {archivo.content_type}")
    contenido = await archivo.read()
    if len(contenido) / (1024 * 1024) > MAX_UPLOAD_MB:
        raise HTTPException(400, f"Archivo demasiado grande (max {MAX_UPLOAD_MB} MB)")
    if not estado["modelo_ok"] or not estado["reconocedor"]:
        raise HTTPException(503, "Modelo no disponible. Registra personas y entrena.")
    import numpy as np
    arr = np.frombuffer(contenido, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "No se pudo decodificar la imagen.")
    try:
        _, resultados = estado["reconocedor"].procesar_frame(frame)
    except Exception as e:
        raise HTTPException(500, str(e))
    return JSONResponse({
        "rostros_detectados": len(resultados),
        "resultados": [
            {"nombre": r["nombre"], "confianza": r["confianza"],
             "posicion": list(r["posicion"]), "hora": r["hora"]}
            for r in resultados
        ],
        "archivo": archivo.filename,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })


# ============================================================
# RUTAS: REGISTRO DESDE NAVEGADOR
# ============================================================

class IniciarRegistroBody(BaseModel):
    nombre: str
    cantidad: int = FOTOS_REGISTRO


@app.post("/api/registrar/iniciar")
async def iniciar_registro(body: IniciarRegistroBody):
    """Prepara una sesión de registro para la persona indicada."""
    nombre = body.nombre.strip().title()
    if not nombre:
        raise HTTPException(400, "El nombre no puede estar vacío.")
    if estado["registro"]["activo"]:
        raise HTTPException(409,
            f"Ya hay un registro activo para '{estado['registro']['nombre']}'. Cancélalo primero.")
    if estado["detector"] is None:
        raise HTTPException(503, "Detector de rostros no disponible.")
    if estado["camara"] is None or not estado["camara"].isOpened():
        raise HTTPException(503, "Cámara no disponible.")

    # Crear carpeta destino
    carpeta = Path(CARPETA_DATOS) / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    estado["registro"].update({
        "activo"          : True,
        "nombre"          : nombre,
        "fotos_capturadas": len(list(carpeta.glob("*.jpg"))),  # Retomar si ya había fotos
        "fotos_objetivo"  : max(1, body.cantidad),
        "ultimo_error"    : "",
    })
    log.info(f"Registro iniciado: {nombre} (objetivo: {body.cantidad} fotos)")
    return JSONResponse({
        "ok": True, "nombre": nombre,
        "fotos_ya_existentes": estado["registro"]["fotos_capturadas"],
        "fotos_objetivo": estado["registro"]["fotos_objetivo"],
    })


@app.post("/api/registrar/capturar")
async def capturar_foto():
    """
    Captura el frame actual de la cámara, detecta el rostro y lo guarda.
    Llamar repetidamente hasta completar el registro.
    """
    reg = estado["registro"]
    if not reg["activo"]:
        raise HTTPException(409, "No hay registro activo. Llama primero a /api/registrar/iniciar.")

    frame = await _leer_frame_async()
    if frame is None:
        raise HTTPException(503, "No se pudo leer la cámara.")

    roi, coords = _detectar_rostro_en_frame(frame)

    if coords == "multiples":
        reg["ultimo_error"] = "Se detectaron múltiples rostros. Asegúrate de estar solo."
        return JSONResponse({
            "ok": False,
            "error": reg["ultimo_error"],
            "fotos_capturadas": reg["fotos_capturadas"],
            "fotos_objetivo"  : reg["fotos_objetivo"],
        })

    if roi is None:
        reg["ultimo_error"] = "No se detectó ningún rostro. Acércate más a la cámara."
        return JSONResponse({
            "ok": False,
            "error": reg["ultimo_error"],
            "fotos_capturadas": reg["fotos_capturadas"],
            "fotos_objetivo"  : reg["fotos_objetivo"],
        })

    # Guardar imagen del rostro
    carpeta  = Path(CARPETA_DATOS) / reg["nombre"]
    idx      = reg["fotos_capturadas"]
    ruta_img = carpeta / f"{idx}.jpg"
    cv2.imwrite(str(ruta_img), roi)

    reg["fotos_capturadas"] += 1
    reg["ultimo_error"]      = ""

    completado = reg["fotos_capturadas"] >= reg["fotos_objetivo"]
    if completado:
        log.info(f"Registro completado: {reg['nombre']} ({reg['fotos_capturadas']} fotos)")
        estado["registro"]["activo"] = False

    return JSONResponse({
        "ok"             : True,
        "fotos_capturadas": reg["fotos_capturadas"],
        "fotos_objetivo"  : reg["fotos_objetivo"],
        "completado"      : completado,
        "nombre"          : reg["nombre"],
    })


@app.get("/api/registrar/estado")
async def estado_registro():
    reg = estado["registro"]
    return JSONResponse({
        "activo"          : reg["activo"],
        "nombre"          : reg["nombre"],
        "fotos_capturadas": reg["fotos_capturadas"],
        "fotos_objetivo"  : reg["fotos_objetivo"],
        "ultimo_error"    : reg["ultimo_error"],
        "porcentaje"      : round(
            reg["fotos_capturadas"] / max(reg["fotos_objetivo"], 1) * 100, 1
        ),
    })


@app.post("/api/registrar/cancelar")
async def cancelar_registro():
    reg = estado["registro"]
    nombre = reg.get("nombre", "")
    estado["registro"].update({
        "activo": False, "nombre": "", "fotos_capturadas": 0, "ultimo_error": ""
    })
    log.info(f"Registro cancelado: {nombre}")
    return JSONResponse({"ok": True, "mensaje": f"Registro de '{nombre}' cancelado."})


# ============================================================
# RUTAS: ENTRENAMIENTO DESDE NAVEGADOR
# ============================================================

def _ejecutar_entrenamiento(tipo: str = "lbph"):
    """Corre el entrenamiento en un hilo separado para no bloquear el servidor."""
    ent = estado["entrenamiento"]
    ent.update({"en_progreso": True, "completado": False, "error": "", "tipo": tipo})

    try:
        log.info(f"Entrenamiento {tipo} iniciado desde navegador.")
        entrenador = GestorModelos.crear_entrenador(tipo)
        exito = entrenador.entrenar()
        if exito:
            ent.update({
                "en_progreso": False,
                "completado" : True,
                "error"      : "",
                "timestamp"  : datetime.now().strftime("%H:%M:%S"),
            })
            log.info(f"Entrenamiento {tipo} completado. Recargando modelo...")
            # Recargar reconocedor si el tipo entrenado es compatible con el servidor web
            if tipo in ("lbph", "fisherfaces"):
                _inicializar_reconocedor(tipo)
        else:
            ent.update({
                "en_progreso": False,
                "completado" : False,
                "error"      : "El entrenamiento falló. Verifica que haya fotos registradas.",
            })
    except Exception as e:
        log.error(f"Error en entrenamiento {tipo}: {e}")
        ent.update({
            "en_progreso": False,
            "completado" : False,
            "error"      : str(e),
        })


class EntrenarBody(BaseModel):
    modelo: str = "lbph"


@app.post("/api/entrenar")
async def lanzar_entrenamiento(body: EntrenarBody = EntrenarBody()):
    """Inicia el entrenamiento del modelo en un hilo de fondo."""
    if estado["entrenamiento"]["en_progreso"]:
        raise HTTPException(409, "El entrenamiento ya está en curso.")

    tipo = body.modelo.strip().lower()
    if tipo not in MODELOS_TIPOS_VALIDOS:
        raise HTTPException(400, f"Modelo '{tipo}' no válido. Use: lbph, fisherfaces, facerecognition")

    # Verificar que hay datos para entrenar
    carpeta_datos = Path(CARPETA_DATOS)
    if not carpeta_datos.exists():
        raise HTTPException(400, f"No existe la carpeta '{CARPETA_DATOS}'. Registra personas primero.")

    personas = [d for d in carpeta_datos.iterdir()
                if d.is_dir() and any(d.glob("*.jpg"))]
    if not personas:
        raise HTTPException(400, "No hay fotos de entrenamiento. Registra al menos una persona.")

    # FisherFaces necesita mínimo 2 personas
    if tipo == "fisherfaces" and len(personas) < 2:
        raise HTTPException(400,
            "FisherFaces necesita mínimo 2 personas registradas. "
            f"Solo hay {len(personas)}.")

    hilo = threading.Thread(target=_ejecutar_entrenamiento, args=(tipo,), daemon=True)
    hilo.start()
    log.info(f"Hilo de entrenamiento {tipo} lanzado.")

    return JSONResponse({
        "ok"    : True,
        "modelo": tipo,
        "nombre": GestorModelos.nombre_display(tipo),
        "mensaje": f"Entrenamiento {GestorModelos.nombre_display(tipo)} iniciado en segundo plano.",
        "personas_a_entrenar": [d.name for d in personas],
    })


@app.get("/api/entrenar/estado")
async def estado_entrenamiento():
    ent = estado["entrenamiento"]
    return JSONResponse({
        "en_progreso": ent["en_progreso"],
        "completado" : ent["completado"],
        "error"      : ent["error"],
        "timestamp"  : ent.get("timestamp", ""),
        "modelo_activo": estado["modelo_ok"],
    })


# ============================================================
# RUTAS: GESTIÓN DE PERSONAS REGISTRADAS
# ============================================================

@app.get("/api/personas-registradas")
async def listar_personas_registradas():
    """Lista todas las personas con fotos en datos_rostros/."""
    carpeta_datos = Path(CARPETA_DATOS)
    if not carpeta_datos.exists():
        return JSONResponse({"personas": []})

    personas = []
    for carpeta in sorted(carpeta_datos.iterdir()):
        if carpeta.is_dir() and not carpeta.name.startswith("."):
            fotos = list(carpeta.glob("*.jpg"))
            personas.append({
                "nombre": carpeta.name,
                "fotos" : len(fotos),
                "en_modelo": estado["modelo_ok"] and
                             estado["reconocedor"] is not None and
                             carpeta.name in estado["reconocedor"].label_map.values(),
            })

    return JSONResponse({"personas": personas})


@app.delete("/api/personas-registradas/{nombre}")
async def eliminar_persona_registrada(nombre: str):
    """Elimina todas las fotos de una persona registrada."""
    carpeta = Path(CARPETA_DATOS) / nombre
    if not carpeta.exists():
        raise HTTPException(404, f"Persona '{nombre}' no encontrada.")

    shutil.rmtree(str(carpeta))
    log.info(f"Persona eliminada: {nombre}")
    return JSONResponse({"ok": True, "mensaje": f"'{nombre}' eliminado correctamente."})


# ============================================================
# PUNTO DE ENTRADA
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 52)
    print("  SISTEMA DE RECONOCIMIENTO FACIAL")
    print("  Servidor FastAPI v2")
    print("=" * 52)
    print(f"\n  Abre en tu navegador: http://localhost:{PORT}")
    print("  Presiona Ctrl+C para detener\n")

    uvicorn.run("main:app", host=HOST, port=PORT, reload=False, log_level="info")
