# Kokoro TTS Demo

Servidor web minimo para sintetizar texto en español con Kokoro TTS desde una interfaz web.
La configuracion de voz y fonemizacion sigue el enfoque del Space `leonelhs/kokoro-tts-spanish`.

## Requisitos

- Python 3.12

## Instalacion

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p models
curl -L -o models/kokoro-v1.0.onnx https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/voices-v1.0.bin
```

## Interfaz web

Arrancar el servidor local:

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

Abrir en el navegador:

```text
http://127.0.0.1:8000
```

![Interfaz web de Kokoro TTS](web-interface.png)

La interfaz permite:

- escribir un texto en español,
- elegir una voz (`ef_dora`, `em_alex`, `em_santa`),
- ajustar la velocidad,
- pulsar `Reproducir en stream` para empezar a escuchar el audio en cuanto llegan los primeros chunks,
- pulsar `Exportar WAV` para generar y descargar un archivo `kokoro-export.wav`,
- ver el estado y el progreso de la exportacion en el panel inferior mientras se sintetiza el audio.

## Notas

- La dependencia instalada es `kokoro-tts`, pero el script usa `kokoro_onnx` directamente y `misaki` para seguir el enfoque de fonemizacion en espanol del Space de referencia.
- Si falta el modelo o el archivo de voces, la aplicacion falla con instrucciones de descarga.
- La voz por defecto es `em_santa`, una de las voces espanolas presentes en `voices-v1.0.bin`.
