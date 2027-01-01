import argparse
import csv
from datetime import datetime
from pathlib import Path
import cv2


def cargar_clasificador() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    clasificador = cv2.CascadeClassifier(str(cascade_path))
    if clasificador.empty():
        raise RuntimeError("No se pudo cargar el clasificador Haar de OpenCV.")
    return clasificador


def registrar_evento(log_path: Path, origen: str, rostros: int, captura: str = "") -> None:
    nuevo_archivo = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if nuevo_archivo:
            writer.writerow(["timestamp", "origen", "rostros_detectados", "captura"])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            origen,
            rostros,
            captura,
        ])


def procesar_imagen(ruta_imagen: str, salida_dir: Path, log_path: Path) -> None:
    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta_imagen}")

    clasificador = cargar_clasificador()
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    rostros = clasificador.detectMultiScale(
        gris,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    for (x, y, w, h) in rostros:
        cv2.rectangle(imagen, (x, y), (x + w, y + h), (0, 200, 0), 2)

    salida_dir.mkdir(parents=True, exist_ok=True)
    nombre_salida = f"deteccion_{Path(ruta_imagen).stem}.jpg"
    ruta_salida = salida_dir / nombre_salida
    cv2.imwrite(str(ruta_salida), imagen)

    registrar_evento(log_path, ruta_imagen, len(rostros), str(ruta_salida))
    print(f"Rostros detectados: {len(rostros)} | Guardado en: {ruta_salida}")


def procesar_webcam(indice_camara: int, salida_dir: Path, log_path: Path) -> None:
    cap = cv2.VideoCapture(indice_camara)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara con índice {indice_camara}.")

    clasificador = cargar_clasificador()
    salida_dir.mkdir(parents=True, exist_ok=True)
    print("Webcam activa. Pulsa 's' para guardar captura o 'q' para salir.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = clasificador.detectMultiScale(
                gris,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

            for (x, y, w, h) in rostros:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)

            cv2.putText(
                frame,
                f"Rostros: {len(rostros)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 200, 0),
                2,
            )

            cv2.imshow("Detector de Rostros (OpenCV)", frame)
            tecla = cv2.waitKey(1) & 0xFF

            if tecla == ord("s"):
                nombre = f"captura_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                ruta_captura = salida_dir / nombre
                cv2.imwrite(str(ruta_captura), frame)
                registrar_evento(log_path, f"webcam:{indice_camara}", len(rostros), str(ruta_captura))
                print(f"Captura guardada: {ruta_captura}")
            elif tecla == ord("q"):
                registrar_evento(log_path, f"webcam:{indice_camara}", len(rostros), "")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Detector básico de rostros con Python y OpenCV.")
    parser.add_argument("--image", help="Ruta a una imagen para analizar.")
    parser.add_argument("--webcam", action="store_true", help="Activar detección en tiempo real por webcam.")
    parser.add_argument("--camera-index", type=int, default=0, help="Índice de cámara (por defecto: 0).")
    parser.add_argument("--output-dir", default="captures", help="Carpeta para guardar resultados.")
    parser.add_argument("--log", default="detecciones.csv", help="Archivo CSV de registro.")
    args = parser.parse_args()

    salida_dir = Path(args.output_dir)
    log_path = Path(args.log)

    if args.image:
        procesar_imagen(args.image, salida_dir, log_path)
    elif args.webcam:
        procesar_webcam(args.camera_index, salida_dir, log_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
