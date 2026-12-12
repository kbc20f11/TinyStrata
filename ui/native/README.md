# TinyStrata for Windows with WebView2

The optional desktop window displays the installed TinyStrata web UI, including its startup page, chats, tools, attachments, model management, and monitoring. The desktop uses the same local API, model files, profiles, and SQLite chat history as the browser shortcut. WebView2 stores its own per-origin preferences and recovery data under `TinyStrata-work/webview2`. It does not import the browser's local storage, cookies or API key.

## Developer build

Use MSVC x64, the Windows SDK and a current Microsoft Edge WebView2 Evergreen Runtime. The first build downloads the pinned WebView2 SDK from NuGet and checks its SHA-256. The loader is linked statically.

```powershell
.\scripts\build-native-ui.ps1 -OutputDirectory .\build\desktop -Test
```

Use a Windows UI installation built from the same revision. Place `build/desktop/TinyStrataNative.exe` beside the installation's `python`, `TinyStrata` and `TinyStrata-work` directories. The UI package includes the desktop launch script. The host executable is a separate developer build. When replacing the old RichEdit prototype, update the executable and UI files together.

## Running the desktop

Stop a running browser session for this installation from the Start menu before launching `TinyStrataNative.exe`. A second launch focuses the existing window. The desktop chooses free loopback ports and verifies its UI and API listeners. Clicking an external web link opens the system browser. Host objects and WebView2 messaging are disabled.

Use the header's unload control to free GPU memory while keeping the chat open. Closing the window disconnects an active reply and unloads its own model and image encoder. The window's private Windows job also terminates its process tree on startup cancellation, a crash or a shutdown timeout. It never uses a saved PID to unload another API. An external client connected to this desktop's API will lose its connection when the window closes.

Diagnostics are in `TinyStrata-work/runtime/native.stderr.log` and the existing UI log directory. Run `python -m unittest discover -s tests -p test_native_desktop.py` for the launcher tests. The build's `-Test` switch exercises process cleanup with stand-in children. On hardware, verify the engine and encoder PIDs and GPU memory after closing while idle, loading and generating. For memory comparisons, include the host, its WebView2 processes and the Python services. Report model processes separately.
