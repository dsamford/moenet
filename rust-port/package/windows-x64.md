# Start on Windows

Windows 11 on a 64-bit Intel or AMD processor, and a recent NVIDIA driver. You need no compiler, Node, CUDA toolkit or administrator rights.

`moenet-net` connects computers, `moenet-gpu` calculates, and `moenet-check` tests `moenet-net` on this computer without a card or model.

## 1. Check

In PowerShell, in this folder:

```powershell
foreach ($l in Get-Content SHA256SUMS) { $h, $f = $l -split '  '; if ((Get-FileHash $f).Hash -ne $h) { "CHANGED: $f" } }
.\moenet-check.exe
.\moenet-gpu.exe probe cuda 0
```

The first line prints nothing if every file is right. Compare the hash of `SHA256SUMS` with the one that the sender gives you elsewhere. The check takes about a minute and ends with `ALL PASSED`. The last command shows your card.

The programs aren't signed, so Windows may warn you. If the hashes are right, `Get-ChildItem *.exe | Unblock-File` removes the mark of the download.

## 2. Be the coordinator

Keep the state folder on an NTFS disk, outside of folders that you share or synchronize. It contains your keys.

```powershell
.\moenet-net.exe serve --state "$env:LOCALAPPDATA\moenet" --listen 0.0.0.0:18442
```

If you already coordinate with the older moenet program, end it and use its `--state` folder and port here. The workers then move by themselves, and you can skip the three commands below.

Windows asks once whether `moenet-net` may be reached. Your router has to pass TCP port 18442 to this computer. In a second window:

```powershell
.\moenet-net.exe enrol --state "$env:LOCALAPPDATA\moenet" --minutes 10
.\moenet-net.exe approve --state "$env:LOCALAPPDATA\moenet" --worker CODE
.\moenet-net.exe list --state "$env:LOCALAPPDATA\moenet"
```

Give the worker's owner your address and the pin that `serve` prints. Approve a code only if the owner sees the same one.

When a worker is `ready` in the list, start the model. The section "Live plans" in the README describes `session.json`:

```powershell
.\moenet-net.exe session --state "$env:LOCALAPPDATA\moenet" --plan session.json
```

`moenet_serving,ADDRESS` means that all machines are ready for requests at this address, on your computer only.

## 3. Stop

Press Ctrl-C once and wait. A card finishes its batch first. Don't end `moenet-gpu` in the Task Manager, because that can reset the display driver. If `moenet-net` says that the engine still works, it ends by itself.

More: `rust-port/controller/README.md` at the commit in `VERSION.txt`.
