# Iroha (酒寄彩叶) 3D Model Assets

Place the extracted `.vrm` file for **「水色の描」版酒寄彩叶** (or another VRM 0.x / 1.0 character model) in this directory, e.g.:

```
avatar-godot/assets/models/iroha.vrm
```

- Download sources:
  - [BOOTH](https://booth.pm/ja/items/8085834)
  - [ニコニ立体](https://3d.nicovideo.jp/works/td96599)
- Please review and comply with the original creator's **personal non-commercial redistribution terms** (`*.vrm` and `*.pmx` are explicitly excluded in `.gitignore`).
- At runtime, `IrohaController.gd` checks `IROHA_VRM_PATH` first, then auto-discovers the first `*.vrm` in `res://assets/models/`. If none is present, a stylized 3D placeholder avatar is shown so you can still test lip-sync, 3-state transitions, and WebSocket control.
