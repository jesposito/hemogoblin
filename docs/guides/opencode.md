# Use hemogoblin with OpenCode

Connect OpenCode to hemogoblin as an OpenAI-compatible provider. Use the engine's local address and the exact name you gave your coding model at startup.

1. Start the server from the [quick start](../../README.md#quick-start) and check that its sample question gets a reply.
2. In your OpenCode provider configuration, set the OpenAI-compatible base URL to `http://127.0.0.1:49385/v1`. Register the served model ID, such as `small`, under that provider.
   For example, merge this provider into the project's `opencode.json`. Use a different model ID if you named yours differently.

   ```json
   {
     "provider": {
       "hemogoblin": {
         "npm": "@ai-sdk/openai-compatible",
         "name": "hemogoblin",
         "options": { "baseURL": "http://127.0.0.1:49385/v1" },
         "models": { "small": { "name": "small" } }
       }
     }
   }
   ```

3. Select the provider and model in OpenCode and ask a short question. For coding tasks that use tools, choose a model with a supported tool-call template. The [server guide](../../engine/server/README.md) lists the formats it understands.

Run OpenCode on the same host as the engine so its loopback address reaches the server.
