"""
perception

Thin wrapper around the official Qwen-Drive-1.0 perception code (external/Qwen-Drive-1.0)
and Stage 1 / 1b training (spec §10, §16). The official code is never copied or edited
here; we locate its modules by path (configs/perception/qwen_drive.yaml) and replace or
hook them at run time.
"""
