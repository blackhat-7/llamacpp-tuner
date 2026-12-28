# ComfyUI setup and troubleshooting

Use the CLI. The terminal UI hides ComfyUI profiles. Check `lct profiles --json` if `video` conflicts with an existing profile or stack. Preserve it. For a separate deployment, set both `LCT_PROFILES` and `LCT_HOME` to independent paths before setup. The `video` profile must use the managed `comfyui/data` directory.

## Missing installation, profile or models

After download approval, run `lct setup --backend comfyui`. Use a PyTorch index compatible with the GPU. The RX 7900 XTX tests used this command.

```bash
lct setup --backend comfyui --torch-index https://download.pytorch.org/whl/rocm7.2
```

Check `lct video status` again. Confirm the installation, profile and model files. The memory check covers the first AMD card on Linux. On mixed systems, verify free memory on the card running ComfyUI.

## Render failures

- **Low memory**. Wait for other workloads. If the brief allows it, try a shorter draft.
- **Workflow refused**. Check `lct video status` and the error for a bad file or setting.
- **Server exited or crashed**. Read the log named in the error. Fix the cause before retrying. On ROCm, compare the profile with the tested RX 7900 XTX flags below. Disabling pinned memory avoided crashes during model swaps. Disabling smart memory freed space for frame encoding.

```text
--extra-args '--disable-pinned-memory --disable-smart-memory --reserve-vram 4'
```
