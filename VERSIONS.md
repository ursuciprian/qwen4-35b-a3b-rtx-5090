# Versions & Provenance

| Component | Version / Revision | Source |
|---|---|---|
| Base Engine | `ashhart/TensorFold` `1.3.8` (`c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0`) + `qwen4-base` + `carbon-v1..v4` (`2135bbf43`) | [ashhart/TensorFold](https://github.com/ashhart/TensorFold) / [qwen4-35b-a3b-dgx-spark](https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark) |
| RTX 5090 Patch Stack (`v5`) | `carbon-v5-rtx` (`0001-carbon-v5-rtx-sm120.patch`, 8 files, `+123/-15` lines) | `patches/carbon-v5-rtx/` |
| RTX 5090 Patch Stack (`v6`) | `carbon-v6-rtx` (`0001-carbon-v6-rtx-wy-gdn-and-fp8-paged-kv.patch`, 14 files, `+722/-52` lines) | `patches/carbon-v6-rtx/` |
| Target Architecture | `x86_64-linux`, NVIDIA Blackwell `sm_120a` (`-Dsm=120 -Dnative-fp-decode=true -Dflashnext-shape=a3b`) | Built with Zig `0.17.0` + `nvcc 13.2.86` |
| Model Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7` (`47.0 GB` on disk; `~22.0–23.3 GiB` VRAM with `DENSE_Q8=4`) | [Hugging Face](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) |
| DFlash2 Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (`754 MB`) | [Hugging Face](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| Validation Hardware | ASUS TUF Gaming RTX 5090 32 GB GDDR7 (`sm_120a`, 170 SMs, 1,792 GB/s), AMD Ryzen 9 9950X3D, 61 GB RAM, Windows 11 + WSL2 Ubuntu 24.04 (Driver `621.47`, CUDA `13.5`) | Verified 2026-12-10 |
