# Windows native chat

This optional client uses Win32 controls and RichEdit. The window owns an embedded Python child that runs the existing TinyStrata service over private pipes. It opens no browser, WebView or HTTP listener. Use the regular installer and model manager to get the GPU runtime and models first.

## Developer build

Run the following from the repository root with MSVC x64 and the Windows SDK installed.

```powershell
.\scripts\build-native-ui.ps1 -OutputDirectory .\build\desktop -Test
```

Use a Windows UI installation built from this revision, including `serve/server.py` with local session support. Stop it from the Start menu before switching clients. Place the build output and the Python entry point as shown below. The regular browser ZIP excludes these files.

```text
<install root>/
    TinyStrataNative.exe             (from build/desktop)
    python/python.exe               (installed)
    TinyStrata/
        portable_ui.py              (installed)
        serve/                      (installed)
        ui/native/desktop.py        (from this directory)
    TinyStrata-work/runtime/         (installed profiles and models)
```

Launch `TinyStrataNative.exe`. It loads the saved model if available. Select an installed model from the top left. Press Enter to send and Shift+Enter for a new line. Stop interrupts the current response. Only completed turns are included in subsequent requests. Model selection and conversation history last for this window only. The client currently supports text chat, with no attachments, tools or saved conversations.

## Process lifetime

Close the window to cancel generation and shut down its model and image encoder. An in-progress model load may need to finish first. A private Windows job guards against orphaned children if the client crashes or shutdown hangs. The client does not attach to a running API or stop other installations. Diagnostic messages go to `TinyStrata-work/runtime/native.stderr.log`.

Run `python -m unittest discover -s tests -p test_native_desktop.py` for service and pipe tests. The build script's `-Test` also exercises process cleanup with stand-in children. For GPU verification, check the engine and encoder PIDs and available GPU memory before launch and after closing while idle, loading and generating. Compare private bytes of the client and service separately from the model processes.
