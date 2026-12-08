# External code

Third-party repositories as git submodules, **unmodified** (spec §2). Add them with:

```bash
git submodule add https://github.com/QwenLM/Qwen-Drive-1.0 external/Qwen-Drive-1.0
```

```bash
git submodule add https://github.com/SpaceTimeLab/360_object_tracking external/360_object_tracking
```

Any change that cannot be avoided goes into `patches/` (one file per change, with a header
explaining why).
