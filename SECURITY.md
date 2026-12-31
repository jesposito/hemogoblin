# Security

## Reporting

Report a vulnerability privately through GitHub: on this repository, open **Security**, then
**Report a vulnerability**. Please do not open a public issue for it.

## What hemogoblin does and does not protect

- **No authentication.** Anyone who can reach the listening port can send requests, load and unload
  models, and read the model list. Listen on `127.0.0.1`, or on a network where every client is trusted.
- **It runs the commands in its config.** The config file is trusted input. Protect it like a shell script.
- **Headers it forwards.** `Authorization`, `x-api-key`, `anthropic-version`, `anthropic-beta`,
  `Content-Type` and `Accept` go to the model server. A key your client sends is therefore visible
  to the model server you configured, and to nothing else.
- **No TLS.** Upstreams are plain `http://`, and so is hemogoblin's own listener.
- hemogoblin is written in Blood, which is pre-alpha. Its ownership checker has known gaps, listed
  in Blood's own security notes.
