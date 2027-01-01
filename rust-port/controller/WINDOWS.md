# Windows test of the network controller

`moenet-net` was built for Windows with MinGW and tested under Wine, with a stand-in engine. Of the Windows `moenet-gpu.exe`, only `version` and a refused `probe` ran there. **Nobody has built it with Microsoft's compiler, or run it on a real Windows or with a card.** These steps do that on a PC with an NVIDIA card. The values are for an RTX 5090.

Use one PowerShell 7 window for steps 1 to 3, in the root of the checkout, and a normal account, not an administrator. The checkout and your temporary folder have to be on NTFS disks.

## 1. Build and test without a card

```powershell
$target = Join-Path (Get-Location) '.cache\net'
cargo +1.97.1 build --release --locked --manifest-path rust-port/controller/Cargo.toml --target-dir $target
cargo +1.97.1 test --release --locked --manifest-path rust-port/transport/Cargo.toml --target-dir $target
cargo +1.97.1 test --release --locked --manifest-path rust-port/windows/Cargo.toml --target-dir $target
cargo +1.97.1 test --release --locked --manifest-path rust-port/controller/Cargo.toml --target-dir $target
$net = Join-Path $target 'release\moenet-net.exe'
```

Expected: no failure. The last test is `moenet-check`. It takes about two minutes and ends with `ALL PASSED`. It checks:

- Only you can read the keys, and `moenet-net` refuses a folder after `icacls` lets others read it.
- The local pipe works, and so does a session after its coordinator or worker was ended by force.
- Ctrl-Break stops it in order, while it waits and during a session.
- An engine that exceeds the time limit isn't killed, and no second one starts beside it, also after a restart.

No line may say `SKIPPED`. Please send the whole output if one does, or if a test fails.

## 2. Build the engine

Follow the build commands in [DEVICE.md](../DEVICE.md#build-or-use-the-handoff), with this checkout instead of the commit named there. They set `$gpu`. Then, in the same window:

```powershell
& $gpu version
& $gpu probe cuda 0
```

Expected: `{"session":2}` or a higher number, then your card with its `product` and `pci`. A worker's engine needs the same number.

## 3. Stop the engine while the card computes

Close other programs that use the card. Put in your file, and `product` and `pci` from step 2:

```powershell
$model = 'D:\models\NANO.gguf'
$plan = @{
  family = 'nano'; capacity = 4096; tile = 256
  tokens = @(0..4095 | ForEach-Object { 1000 + $_ })
  shards = @(@{ file = $model; sha256 = (Get-FileHash $model).Hash.ToLower() })
  stages = @(@{ first = 0; end = 16; device = @{ backend = 'cuda'; index = 0; path = 'matrix'; product = 'PRODUCT'; pci = 'PCI'; budget_mib = 26000 } })
}
$file = Join-Path $target 'stop-plan.json'
$plan | ConvertTo-Json -Depth 6 | Set-Content $file
cargo +1.97.1 test --release --locked --manifest-path rust-port/controller/Cargo.toml --target-dir $target --test check -- card $gpu $file 20
```

The test stops the engine 20 times in a prompt and 20 times in an answer. It loads the model for each one. The plan needs about 19.6 GiB on the card (calculated). If it doesn't fit, lower `end`. If the work is too short, lower `tile`.

Expected: two lines `ok  20 stops during the ...` (a few may come too late), the same result as before the stops, `ok  no message from the display driver`, and `ALL PASSED`. The longest stop should take about as long as one batch.

If a stop takes longer than 60 s, the test fails but leaves the engine alone. **Don't end `moenet-gpu` in the Task Manager while it computes, and don't close the window.** That can reset the display driver.

## 4. Firewall and port

Stop the older moenet program first if it uses port 18442.

```powershell
& $net serve --state "$env:LOCALAPPDATA\moenet" --listen 0.0.0.0:18442
```

Expected: it prints its pin and waits. Once, in a window with administrator rights, allow only the worker's public address:

```powershell
New-NetFirewallRule -DisplayName moenet -Direction Inbound -Protocol TCP -LocalPort 18442 -Program 'FULL PATH OF moenet-net.exe' -RemoteAddress ADDRESS -Action Allow
```

Your router has to pass TCP port 18442 to this computer. If Windows asked about `moenet-net` and you declined, remove the blocking rule that this made, because it wins over the new one.

## 5. Join, and a first session

Leave `serve` running and use a second window. Set `$net` there again.

If you already coordinate with the older moenet program, end it and give `serve` its `--state` folder and port. Use that folder below too. Its workers then move by themselves, and you only need `session`. With a new folder:

```powershell
& $net enrol --state "$env:LOCALAPPDATA\moenet" --minutes 10
& $net list --state "$env:LOCALAPPDATA\moenet"
& $net approve --state "$env:LOCALAPPDATA\moenet" --worker CODE
```

Give the worker's owner the pin privately, and compare the code with them before you approve it. When the worker is `ready` in the list:

```powershell
& $net session --state "$env:LOCALAPPDATA\moenet" --plan session.json
```

[The README](README.md) describes `session.json` under "Live plans". Both sides need the model file with the same SHA-256. Expected: `moenet_serving,ADDRESS`. Then ask for one short answer at this address.

## 6. Sleep, a lost network and a closed window

Do each one during an answer:

- **Sleep:** put the PC to sleep for a minute and wake it. Expected: this answer fails with an error, `moenet_connected` appears again for the worker, and the next request works.
- **Network:** disable the network adapter for 10 s. Same expectation.
- **Window:** close the window of `session` with its X. Windows then allows only a few seconds. Expected: `moenet-gpu` ends, and this command prints nothing:

```powershell
Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = (Get-Date).AddMinutes(-10) } -ErrorAction SilentlyContinue |
  Where-Object { $_.ProviderName -eq 'nvlddmkm' -or $_.Id -eq 4101 }
```

## 7. Memory and speed beside a normal desktop

Run these before loading, after loading and during an answer:

```powershell
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,clocks.sm,power.draw --format=csv
(Get-Counter '\GPU Adapter Memory(*)\Shared Usage').CounterSamples | Select-Object InstanceName, CookedValue
```

Expected: the shared usage stays almost the same. If it grows by gigabytes, the driver has moved weights into system memory, and the card becomes several times slower. Then lower `budget_mib` of the device in `session.json`. On a Windows in another language, the counter in the second command has another name.

## What to send back

The commit, the output of steps 1 to 3, the longest stop, the figures of step 7, and the first error if there is one. Don't post the state folder, `session.json`, the pin or an address in public places.
