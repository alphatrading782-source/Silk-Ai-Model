# Local model setup

SILK v0.2 defaults to local inference through Ollama. The repository does not bundle model weights; the user installs and selects a local model.

## 1. Install and start Ollama

Install Ollama for your operating system using its official installation instructions. Start the Ollama service.

## 2. Download a local model

Choose a model that fits your available RAM or VRAM, then pull it with Ollama:

    ollama pull YOUR_MODEL_NAME

Model size and speed depend on the model and your machine. Start with a model that fits comfortably; benchmark before increasing size.

## 3. Configure SILK

On macOS/Linux:

    export SILK_MODEL_BACKEND=ollama
    export SILK_LOCAL_MODEL=YOUR_MODEL_NAME
    export SILK_LOCAL_BASE_URL=http://127.0.0.1:11434

On Windows PowerShell:

    $env:SILK_MODEL_BACKEND = "ollama"
    $env:SILK_LOCAL_MODEL = "YOUR_MODEL_NAME"
    $env:SILK_LOCAL_BASE_URL = "http://127.0.0.1:11434"

SILK's Ollama adapter only accepts loopback addresses such as 127.0.0.1, localhost, and ::1. It does not connect to a remote host or an arbitrary LAN address.

## 4. Run the reasoning pipeline

    silk reason "Explain how to organize a small research project."

The command runs analysis, critique, and synthesis, then prints a JSON result. silk think is an alias.

## 5. Run the persistent agent runtime locally

    silk run "Read the project notes and summarize what is known about SILK."

The existing approval gate and runtime bounds remain active.

## Optional hosted compatibility backend

Local inference is the default. To explicitly use an OpenAI-compatible server instead, set SILK_MODEL_BACKEND=openai-compatible, SILK_API_KEY, SILK_BASE_URL, and SILK_MODEL. That mode may send prompts to the configured server; do not use it when a task must remain strictly local.

## Limitations

- This adapter does not install Ollama or download model weights automatically.
- The quality of results depends on the selected model and available hardware.
- A local endpoint reduces external data transfer but is not a complete security boundary. Protect the machine, local model server, and database.
- SILK does not yet train its own language-model weights. Its reasoning controller is project-owned; model training is a later research milestone.
