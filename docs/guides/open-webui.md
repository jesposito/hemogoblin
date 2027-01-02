# Connect Open WebUI to a local GGUF model

Add hemogoblin as an OpenAI-compatible connection in Open WebUI. The connection comes from the WebUI backend, so that process must be able to reach the engine on loopback.

1. Follow the [quick start](../../README.md#quick-start) and leave the server running.
2. In Open WebUI's connection settings, add the base URL `http://127.0.0.1:49385/v1`. The engine requires no API key.
3. Choose the served model, such as `small`, and send a message.

If the model list is empty, check where the WebUI backend is running. Inside a container with its own network namespace, 127.0.0.1 points back to the container. Run the backend in the engine's network namespace to use the local address.
