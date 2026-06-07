"""
menu_principal.py - Sistema de Selección y Prueba de Modelos de Reconocimiento Facial
Educativo: compara LBPH vs FisherFaces vs Face Recognition
"""
import os
import sys
import logging
from pathlib import Path

# ─────────────────────────────────────────────────────────────────
# LOGGING (solo a archivo, no al terminal)
# ─────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("logs/menu.log", encoding="utf-8")],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# HELPERS DE PRESENTACIÓN
# ─────────────────────────────────────────────────────────────────
def limpiar():
    os.system("cls" if os.name == "nt" else "clear")


def pausar():
    input("\n  Presiona ENTER para continuar...")


def titulo(texto: str, ancho: int = 70):
    print("\n" + "═" * ancho)
    print(f"  {texto}")
    print("═" * ancho)


def separador(ancho: int = 70):
    print("─" * ancho)


# ─────────────────────────────────────────────────────────────────
# CLASE PRINCIPAL
# ─────────────────────────────────────────────────────────────────
class MenuPrincipal:

    MODELOS = {
        "1": ("lbph",            "LBPH",         "70-80%", "10-20s",  "40-50 FPS"),
        "2": ("fisherfaces",     "FisherFaces",  "85-90%", "30-60s",  "35-40 FPS"),
        "3": ("facerecognition", "Face Rec",     "99%+",   "1-2 min", "25-30 FPS"),
    }

    def __init__(self):
        self.modelo_actual = None   # tipo seleccionado ('lbph' | 'fisherfaces' | 'facerecognition')

    # ──────────────────────────────────────────────────────────────
    def _estado_modelos(self) -> dict:
        from gestor_modelos import GestorModelos
        return GestorModelos.estado_modelos()

    # ──────────────────────────────────────────────────────────────
    def _banner_estado(self):
        estado = self._estado_modelos()

        def marca(tipo): return "✓" if estado.get(tipo) else "·"

        actual = self.modelo_actual or "ninguno"
        print(f"\n  Modelo activo : {actual}")
        print(f"  Entrenados    : LBPH[{marca('lbph')}]  "
              f"FisherFaces[{marca('fisherfaces')}]  "
              f"FaceRec[{marca('facerecognition')}]")

    # ──────────────────────────────────────────────────────────────
    def mostrar_menu_principal(self):
        limpiar()
        print("┌" + "─" * 70 + "┐")
        print("│" + " " * 70 + "│")
        print("│   SISTEMA DE RECONOCIMIENTO FACIAL - SELECCION DE MODELOS       │")
        print("│   MacBook Pro M3  |  Uso educativo - Algoritmos comparados        │")
        print("│" + " " * 70 + "│")
        print("│   MENU PRINCIPAL:                                                 │")
        print("│   " + "═" * 64 + "   │")
        print("│                                                                    │")
        print("│   1.  REGISTRAR PERSONAS                                          │")
        print("│       Capturar fotos con validacion de calidad                    │")
        print("│                                                                    │")
        print("│   2.  ENTRENAR MODELO (elegir algoritmo)                          │")
        print("│       LBPH / FisherFaces / Face Recognition                       │")
        print("│                                                                    │")
        print("│   3.  RECONOCER EN VIVO                                           │")
        print("│       Usa el modelo que hayas entrenado                           │")
        print("│                                                                    │")
        print("│   4.  VALIDAR PRECISION DEL MODELO                                │")
        print("│       Split 80/20, accuracy, precision, recall, F1                │")
        print("│                                                                    │")
        print("│   5.  COMPARAR TODOS LOS MODELOS                                  │")
        print("│       Tabla comparativa + graficos                                │")
        print("│                                                                    │")
        print("│   6.  VER PERSONAS REGISTRADAS                                    │")
        print("│                                                                    │")
        print("│   7.  SALIR                                                       │")
        print("│                                                                    │")
        print("└" + "─" * 70 + "┘")

        self._banner_estado()

    # ──────────────────────────────────────────────────────────────
    def _menu_seleccion_modelo(self, verbo: str = "usar"):
        estado = self._estado_modelos()

        print(f"\n  ¿QUE MODELO QUIERES {verbo.upper()}?")
        separador()

        for key, (tipo, nombre, prec, tiempo, fps) in self.MODELOS.items():
            marca = "✓ entrenado" if estado.get(tipo) else "· no entrenado"
            print(f"\n  {key}.  {nombre}")
            print(f"      Precision: {prec}  |  Tiempo: {tiempo}  |  FPS: {fps}")
            print(f"      Estado: {marca}")

        print("\n  0.  Volver al menu principal")
        separador()
        return input("  Selecciona (0-3): ").strip()

    # ──────────────────────────────────────────────────────────────
    # OPCION 1 - REGISTRAR
    # ──────────────────────────────────────────────────────────────
    def registrar_personas(self):
        titulo("REGISTRAR NUEVA PERSONA")

        personas = self._listar_personas()
        if personas:
            print("\n  Personas ya registradas:")
            for p in personas:
                print(f"  ├─ {p['nombre']}: {p['fotos']} fotos")

        print()
        nombre = input("  Nombre de la persona (o ENTER para cancelar): ").strip()
        if not nombre:
            return

        try:
            cantidad = int(input(f"  Cantidad de fotos [default 100]: ").strip() or "100")
        except ValueError:
            cantidad = 100
        cantidad = max(10, min(cantidad, 500))

        print(f"\n  Modo de captura:")
        print("  1. Automatico (captura sola, 5 FPS) [recomendado]")
        print("  2. Manual (presiona ESPACIO para cada foto)")
        modo = input("  Selecciona [1]: ").strip()
        modo_auto = (modo != "2")

        print(f"\n  Preparando captura de '{nombre}' ({cantidad} fotos)...")
        print("  Se abrira la camara. Sigue las instrucciones en pantalla.")
        input("  Presiona ENTER para comenzar...")

        try:
            from registro_datos import CapturaProfesional
            cap = CapturaProfesional()
            n = cap.capturar(nombre, cantidad=cantidad, modo_auto=modo_auto)
            print(f"\n  Registro finalizado: {n} fotos capturadas.")
            log.info(f"Registro: {nombre} - {n} fotos")
        except Exception as e:
            print(f"\n  Error al registrar: {e}")
            log.error(f"Error registro: {e}")

        pausar()

    # ──────────────────────────────────────────────────────────────
    # OPCION 2 - ENTRENAR
    # ──────────────────────────────────────────────────────────────
    def entrenar_modelo(self):
        titulo("ENTRENAR MODELO")
        personas = self._listar_personas()
        if not personas:
            print("\n  No hay personas registradas. Ve a la opcion 1 primero.")
            pausar()
            return

        print(f"\n  Personas disponibles: {[p['nombre'] for p in personas]}")

        sel = self._menu_seleccion_modelo("entrenar")
        if sel == "0" or sel not in self.MODELOS:
            return

        tipo, nombre_m, _, _, _ = self.MODELOS[sel]

        if tipo == "fisherfaces" and len(personas) < 2:
            print("\n  FisherFaces requiere minimo 2 personas. Registra otra primero.")
            pausar()
            return

        print(f"\n  Entrenando {nombre_m}...")
        print("  (No cierres la terminal, el proceso puede tardar varios minutos)\n")

        try:
            from gestor_modelos import GestorModelos
            entrenador = GestorModelos.crear_entrenador(tipo)
            ok = entrenador.entrenar()
            if ok:
                self.modelo_actual = tipo
                log.info(f"Entrenamiento exitoso: {tipo}")
        except ImportError as e:
            print(f"\n  Error de libreria: {e}")
        except ValueError as e:
            print(f"\n  Error de datos: {e}")
        except Exception as e:
            print(f"\n  Error inesperado: {e}")
            log.error(f"Error entrenamiento {tipo}: {e}")

        pausar()

    # ──────────────────────────────────────────────────────────────
    # OPCION 3 - RECONOCER EN VIVO
    # ──────────────────────────────────────────────────────────────
    def reconocer_en_vivo(self):
        titulo("RECONOCIMIENTO EN VIVO")

        estado = self._estado_modelos()
        entrenados = [t for t, ok in estado.items() if ok]

        if not entrenados:
            print("\n  No hay modelos entrenados. Ve a la opcion 2 primero.")
            pausar()
            return

        # Si hay un modelo activo y esta entrenado, usarlo directamente
        if self.modelo_actual and estado.get(self.modelo_actual):
            tipo = self.modelo_actual
            print(f"\n  Usando modelo activo: {tipo}")
        else:
            sel = self._menu_seleccion_modelo("reconocer")
            if sel == "0" or sel not in self.MODELOS:
                return
            tipo, _, _, _, _ = self.MODELOS[sel]
            if not estado.get(tipo):
                print(f"\n  El modelo '{tipo}' no esta entrenado.")
                pausar()
                return
            self.modelo_actual = tipo

        print(f"\n  Abriendo camara con modelo {tipo}...")
        print("  (Presiona Q en la ventana de video para salir)\n")

        try:
            from gestor_modelos import GestorModelos
            reconocedor = GestorModelos.crear_reconocedor(tipo)
            reconocedor.reconocer_en_vivo()
        except FileNotFoundError as e:
            print(f"\n  Error: {e}")
        except Exception as e:
            print(f"\n  Error: {e}")
            log.error(f"Error reconocimiento {tipo}: {e}")

        pausar()

    # ──────────────────────────────────────────────────────────────
    # OPCION 4 - VALIDAR
    # ──────────────────────────────────────────────────────────────
    def validar_precision(self):
        titulo("VALIDAR PRECISION DEL MODELO")

        estado   = self._estado_modelos()
        personas = self._listar_personas()

        if not personas:
            print("\n  No hay personas registradas.")
            pausar()
            return

        if not any(estado.values()):
            print("\n  No hay modelos entrenados. Entrena primero (opcion 2).")
            pausar()
            return

        sel = self._menu_seleccion_modelo("validar")
        if sel == "0" or sel not in self.MODELOS:
            return

        tipo, nombre_m, prec_est, _, _ = self.MODELOS[sel]

        print(f"\n  Validando {nombre_m}...")
        print(f"  Precision esperada: {prec_est}")
        print("  (El proceso puede tardar unos minutos)\n")

        try:
            from gestor_modelos import GestorModelos
            validador = GestorModelos.crear_validador(tipo)
            validador.validar_precision()
        except ValueError as e:
            print(f"\n  Error: {e}")
        except ImportError as e:
            print(f"\n  Error de libreria: {e}")
        except Exception as e:
            print(f"\n  Error: {e}")
            log.error(f"Error validacion {tipo}: {e}")

        pausar()

    # ──────────────────────────────────────────────────────────────
    # OPCION 5 - COMPARAR
    # ──────────────────────────────────────────────────────────────
    def comparar_modelos(self):
        titulo("COMPARAR TODOS LOS MODELOS")

        try:
            from comparador import Comparador
            comp = Comparador()
            comp.comparar_todos()
        except Exception as e:
            print(f"\n  Error al comparar: {e}")
            log.error(f"Error comparacion: {e}")

        pausar()

    # ──────────────────────────────────────────────────────────────
    # OPCION 6 - VER PERSONAS
    # ──────────────────────────────────────────────────────────────
    def ver_personas(self):
        titulo("PERSONAS REGISTRADAS")
        personas = self._listar_personas()

        if not personas:
            print("\n  No hay personas registradas todavia.")
            print("  Ve a la opcion 1 para registrar personas.")
        else:
            print(f"\n  {'Nombre':<20} {'Fotos':>8}")
            separador(32)
            for p in personas:
                print(f"  {p['nombre']:<20} {p['fotos']:>8}")
            separador(32)
            print(f"  Total personas: {len(personas)}")
            print(f"  Total fotos   : {sum(p['fotos'] for p in personas)}")

        pausar()

    # ──────────────────────────────────────────────────────────────
    def _listar_personas(self) -> list:
        carpeta = Path("datos_rostros")
        if not carpeta.exists():
            return []
        return [
            {"nombre": d.name, "fotos": len(list(d.glob("*.jpg")))}
            for d in sorted(carpeta.iterdir())
            if d.is_dir() and not d.name.startswith(".")
        ]

    # ──────────────────────────────────────────────────────────────
    # LOOP PRINCIPAL
    # ──────────────────────────────────────────────────────────────
    def ejecutar(self):
        acciones = {
            "1": self.registrar_personas,
            "2": self.entrenar_modelo,
            "3": self.reconocer_en_vivo,
            "4": self.validar_precision,
            "5": self.comparar_modelos,
            "6": self.ver_personas,
        }

        while True:
            self.mostrar_menu_principal()
            opcion = input("\n  Selecciona una opcion (1-7): ").strip()

            if opcion == "7":
                print("\n  Hasta luego!\n")
                sys.exit(0)

            if opcion in acciones:
                try:
                    acciones[opcion]()
                except KeyboardInterrupt:
                    print("\n\n  Operacion interrumpida. Volviendo al menu...")
            elif opcion:
                print(f"\n  Opcion '{opcion}' no valida. Elige entre 1 y 7.")
                import time
                time.sleep(1)


# ─────────────────────────────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        menu = MenuPrincipal()
        menu.ejecutar()
    except KeyboardInterrupt:
        print("\n\n  Saliendo...\n")
        sys.exit(0)
