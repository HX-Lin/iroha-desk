# **Arch Linux 本地 LFM3 与彩叶 3D 桌面数字人实施任务文档**

本工程实施文档提供在 Arch Linux 桌面环境下部署以 LiquidAI LFM3 架构为核心的高效多模态底座，并结合 Godot 4 渲染透明 3D 数字人（酒寄彩叶）及多 Agent 协同的工作流落地指南。

# **1\. 项目概览与确定技术栈**

* **运行环境**：Arch Linux，NVIDIA 独立显卡，单显示器。桌面合成器采用 [Denial](https://github.com/denialwm/denial)（基于 Rust \+ Smithay 开发，嵌入 Flutter 引擎）。  
* **推理底座**：采用 `llama.cpp-cuda`（构建版本要求 `>= v0.8.0 / b11960`）。本地主力模型选用 [LiquidAI/LFM3-VL-2B](https://docs.liquid.ai/lfm/models/lfm3-vl-2b)（`Q4_0` QAD 权重），对外暴露 `http://127.0.0.1:8080/v1` OpenAI 兼容接口；针对重度全双工语音需求，按需弹性连接 Google Colab T4 GPU 运行 `LFM3-Omni-2B-GGUF:Q8_0`。  
* **多 Agent 与 MCP 协同**：Pi Coding Agent 与 Google Antigravity 共享本地模型端点与统一 MCP 工具集（提供文件系统管理、带锁任务状态同步、`tmux` 跨终端执行、桌面点击交互以及数字人通知派发）。  
* **桌面数字人前端**：**Godot 4**（原生 Wayland 模式 \+ Mobile Vulkan 渲染器，不限分辨率并吃满显示器原生 DPI）搭配 [VRM Importer & MToon Shader（AzPepoze 维护版）](https://godotengine.org/asset-library/asset/5222)（源自 [V-Sekai/godot-vrm](https://github.com/V-Sekai/godot-vrm) 的 C++ GDExtension 物理优化分支）。  
* **数字人形象**：《超时空辉夜姬！》酒寄彩叶同人 3D 模型——「水色の描」版（内置 `.vrm` 与 `.pmx` 文件，包含 71,881 顶点 / 95,690 多边形，体积约 12.18 MB）。在线模型预览：[VRoid Hub](https://hub.vroid.com/en/characters/3099729932150390362/models/7929209328424968223)；免费下载地址：[BOOTH](https://booth.pm/ja/items/8085834) 与 [ニコニ立体](https://3d.nicovideo.jp/works/td96599)。若需现实制服版本参考，可查阅 [VRoid Hub 制服版预览](https://hub.vroid.com/en/characters/3067848919554257552/models/7038009472686405389)，或在 [模之屋（Aplaybox）](https://www.aplaybox.com/details/model/U9Ncy19egvUR) 检索原作者「一口吃下猪排饭」发布的作品并核对对应配布协议条款。

# **2\. 日常资源占用基线评估（NVIDIA 单屏）**

| 组件 / 状态 | 内存 RAM | 显存 VRAM | GPU 占用 | CPU 占用 |
| :---- | :---- | :---- | :---- | :---- |
| Godot 4 \+ 彩叶 9.6万面 VRM（不限分辨率，60 FPS 播报态） | 80–150 MB | 140–240 MB | 2%–5% | 2%–4% |
| Godot 4 \+ 彩叶 9.6万面 VRM（闲时降帧 15 FPS 待机态） | 80–150 MB | 140–240 MB | \< 1% | \< 1%–2% |
| `llama-server` 运行 `LFM3-VL-2B-GGUF:Q4_0`（32K 上下文 \+ KV 量化） | 300–600 MB | 2.2–3.5 GB | 空闲 0% | 空闲 \< 1% |
| 整套常驻合计（含 MCP 与 `9090` 管家服务） | \~0.5–0.9 GB | \~2.4–3.8 GB | 空闲 \< 1% | 空闲 \< 2% |

* 9.6 万面的彩叶模型载入显存并解码后实际仅占用约 60–130 MB 显存（其中三维网格及形态键约 15–30 MB，贴图纹理展开约 40–100 MB）。  
* 开启闲时自动降帧机制（`Engine.max_fps = 15`）可确保 NVIDIA 独显避免因无动作渲染而长期维持高频率、高功耗档位；在进行本地大型仿真、训练或运行 3D 游戏时，提供一键休眠释放全部显存的控制接口。  
* 当彩叶进入侧边收纳态（`DOCKED`）且完全收起时，可直接暂停渲染循环，此时 GPU 占用可降至 0%。

# **3\. 项目仓库结构与 Third-Party 依赖管理**

## **3.1 推荐命名与 Monorepo 目录结构**

建议使用 Monorepo 统一管理 Godot 前端、管家服务与 MCP 工具，便于 Pi 与 Google Antigravity 在同一根目录协同开发。项目可命名为 `iroha-desk`（或 `iroha-agent`），目录布局如下：

```
iroha-desk/
├── avatar-godot/        # Godot 4 项目（彩叶 VRM、透明窗、Lip-Sync）
│   ├── addons/          # Godot VRM & MToon 插件放这里
│   └── assets/models/   # 彩叶 .vrm 模型（务必加入 .gitignore）
├── daemon/              # 127.0.0.1:9090 管家服务（HTTP/WebSocket + 本地 TTS）
├── mcp-servers/         # 自定义 MCP（桌面点击、带锁状态、notify_user_via_avatar）
├── third_party/         # 外部参考/源码级依赖
├── scripts/             # llama-server 启动脚本、Denial 联调与急停脚本
└── .gitignore
```

## **3.2 `third_party/` 拉取与依赖分层策略**

* **核心必装插件（放入 `avatar-godot/addons/`）**：优先在 Godot 编辑器内置 AssetLib 一键安装 [VRM Importer & MToon Shader（AzPepoze 维护版）](https://godotengine.org/asset-library/asset/5222)（自带预编译的 C++ GDExtension `.so` 动态库，无需手动编译）；如偏好纯源码管理，可将原版 [V-Sekai/godot-vrm](https://github.com/V-Sekai/godot-vrm) 拉取至 `third_party/` 后软链进 `addons/`。  
* **按需拉进 `third_party/` 作开发参考（建议 `git submodule` 或 `--depth 1`）**：  
  * `Liquid4All/cookbook`：参考 LFM3-VL 2D 视觉定位（Grounding）的标准 Prompt 模板与坐标解析格式。  
  * `LFM3-Harness/LFM3-Harness` 或 `morriszdweck/liquid-agent`（二选一）：参考本地桌面 Agent 调度与 Tool Calling 组织方式。  
* **明确不拉进 `third_party/` 的组件**：  
  * `llama.cpp-cuda`、`godot`、`grim`、`dotool` / `ydotool`、`tmux`：全部通过 Arch `pacman` / AUR 安装。  
  * `@modelcontextprotocol/server-filesystem`、`tmux-mcp`、Python `mcp` SDK：直接通过 `npx` / `uv` 依赖管理安装。  
  * 彩叶 `.vrm` / `.pmx` 模型资产：受个人非商用配布条款约束，仅本地存放在 `avatar-godot/assets/models/`，必须在 `.gitignore` 中显式排除 `*.vrm` 和 `*.pmx`，防止误推送到公开仓库。

# **4\. 分阶段实施任务清单**

## **阶段 0：环境前置验证与模型准备**

- [ ] 初始化 Monorepo `iroha-desk/` 目录结构并配置 `.gitignore`（排除 `*.vrm`、`*.pmx` 与本地临时音频），按需拉取 `Liquid4All/cookbook` 至 `third_party/`。  
- [ ] 在 Denial 桌面终端执行屏幕捕捉协议校验：`grim /tmp/test.png`，核验合成器是否原生支持 `wlr-screencopy` 协议；若返回异常，查阅并记录 Denial 提供的内部截图机制或通过 `xdg-desktop-portal` 调用替代方案。  
- [ ] 从 [BOOTH](https://booth.pm/ja/items/8085834) 或 [ニコニ立体](https://3d.nicovideo.jp/works/td96599) 获取「水色の描」版酒寄彩叶模型压缩包，阅读并核对个人非商用二次利用规约，解压并提取 `.vrm` 模型资产。  
- [ ] 通过包管理器安装引擎：`sudo pacman -S godot`。初始化项目后，从 AssetLib 导入并启用 [VRM Importer & MToon Shader（AzPepoze 维护版）](https://godotengine.org/asset-library/asset/5222)，在 Project Settings \-\> Plugins 中确认 VRM 与 MToon 两个扩展插件均处于激活状态。  
- [ ] 在终端运行 `denialctl --help` 检查 Denial 原生 IPC（支持 `--json` 输出，参考 [Denial 插件与控制文档](https://blog.csdn.net/gitblog_00426/article/details/167796915)）是否提供当前工作区/窗口列表查询子命令；若暂未开放，测试安装 `lswt` 验证 Wayland `wlr-foreign-toplevel` 窗口监听作为兜底方案。  
- [ ] **验收标准**：截屏指令成功生成图像文件；彩叶 `.vrm` 模型导入 Godot 后，材质渲染、骨骼权重以及面部表情形态键（Shape Keys）完整解析且无报错。

## **阶段 1：本地 LFM3 推理底座部署**

- [ ] 从 Arch 官方软件仓库或 AUR 安装 `llama.cpp-cuda`，验证运行输出中的版本信息 `>= v0.8.0 / build b11960`，确保对 `lfm3` 原生架构的支持。  
- [ ] 参考 [Hugging Face 官方模型卡](https://huggingface.co/LiquidAI/LFM3-VL-2B) 启动服务，配置 2 槽位并发以及 8-bit KV Cache 量化策略以控制显存：  
  `llama-server -hf LiquidAI/LFM3-VL-2B-GGUF:Q4_0 --host 127.0.0.1 --port 8080 -c 32768 --parallel 2 -ctk q8_0 -ctv q8_0 --jinja --temp 0.1 --top-p 1.0 --top-k 50 --min-p 0.0 --repeat-penalty 1.1 --no-reasoning-preserve`  
- [ ] 分别使用 `curl` 脚本与 Python OpenAI SDK 执行基础功能验证：测试标准文本 Tool Calling，并发送包含桌面截图的多模态请求，测试目标控件的 `0~1000` 归一化坐标识别精度。  
- [ ] **验收标准**：`http://127.0.0.1:8080/v1` 接口正常提供服务；显存占用处于 2.2–3.5 GB 区间内；双并发调用无阻塞卡死。

## **阶段 2：Godot 4 彩叶透明浮窗与 `9090` 管家闭环**

- [ ] 在 Godot 项目的高级设置（Advanced Settings）中调整参数：渲染器指定为 **Mobile (Vulkan)**，勾选 `Borderless`、`Transparent` 以及 `Per Pixel Transparency -> Allowed`，启动程序附加 `--display-driver wayland` 参数以运行在原生 Wayland 管道下。  
- [ ] 编写主场景根节点脚本，在 `_ready()` 阶段设置 `get_viewport().transparent_bg = true`，并根据彩叶的人物轮廓碰撞计算点阵多边形，调用 `DisplayServer.window_set_mouse_passthrough(polygon)` 实现非人物透明区域的鼠标事件完全穿透。  
- [ ] 针对 Wayland 协议中客户端直接调用 `FLAG_ALWAYS_ON_TOP` 无法强制置顶的问题（参见 [Godot Window 文档](https://docs.godotengine.org/en/stable/classes/class_window.html)），在 Denial 合成器规则中指定该窗口为 Floating 状态，并将其绝对定位锚定于屏幕右下角区域（建议尺寸 `300x400`）。  
- [ ] 部署基于 Python 的轻量本地管家服务，暴露 `http://127.0.0.1:9090` 与 `ws://127.0.0.1:9090/ws`：接收外来通知 Payload 后调用本地 LFM3 进行拟人化口语改写，交由本地 TTS 引擎（如 Kokoro 或 Piper）合成音频，向 Godot 推送语音文件路径与情绪标签，同时向桌面触发 `notify-send` 系统通知。  
- [ ] 在 Godot 工程中通过 `WebSocketPeer` 监听管家指令，使用 `AudioStreamPlayer` 加载播放音频；在主音频总线上挂载 `AudioEffectSpectrumAnalyzer`，实时提取频段强度换算驱动 VRM 的 `aa`、`ih`、`ou` 嘴型权重，辅以自动呼吸与随机眨眼逻辑；实现双态自适应刷新率（待机状态 `Engine.max_fps = 15`，播放语音时升至 `60`）。  
- [ ] **实现 Wayland 友好型侧边滑入/滑出（窗口不动、模型动）**：保持 Godot 透明浮窗固定置顶于右下角（如 `320×420`），退回侧边与滑出说话均在 Godot 内部用 `Tween` 平滑移动彩叶模型的 `X` 轴偏移量，同时动态收缩/恢复 `DisplayServer.window_set_mouse_passthrough(polygon)`，确保透明区域完全点击穿透、不遮挡底层 IDE/浏览器。  
- [ ] **接入三态交互状态机（`FULL` / `DOCKED` / `SPEAKING`）**：  
  * `FULL`（无其他应用运行）：完整展示彩叶，跑待机呼吸与随机眨眼，`Engine.max_fps = 15`。  
  * `DOCKED`（检测到当前工作区运行其他应用）：自动平滑退回屏幕右侧边缘（露半边侧影或完全收起仅留边缘唤出条），鼠标点击穿透放开主工作区，降帧至 `10–15 FPS` 或完全暂停渲染（GPU 0%）。  
  * `SPEAKING`（收到 `9090` 通知）：立即切回 `60 FPS` 并平滑滑出 \-\> 播报语音与实时口型/情绪 \-\> 播完停留 2–3 秒 \-\> 若仍有其他应用运行则自动滑回 `DOCKED` 并降帧，若桌面空闲则保持 `FULL`。  
- [ ] **在 `daemon/`（`9090` 管家）中实现窗口状态监听**：按优先级接入「① `denialctl --json` 每 `0.5s` 检查除彩叶外的活跃窗口数 → ② `lswt`（`wlr-foreign-toplevel`）兜底 → ③ 进阶可编写轻量 `denial-plugins` Dart 插件事件推送」，窗口状态变化时通过 WebSocket 向 Godot 推送 `{"type": "workspace_busy", "busy": true/false}`。  
- [ ] **验收标准**：无其他应用时彩叶常显待机；打开任意应用后自动平滑退回右边缘且底层可正常点击；向 `127.0.0.1:9090` 发送测试通知时自动滑出播报并同步口型，播完 2–3 秒后自动退回侧边。

## **阶段 3：多 Agent 协同（Pi \+ Google Antigravity \+ MCP）**

- [ ] 将 Pi Coding Agent 与 Google Antigravity 客户端的模型接入端点统一指向本地的 `http://127.0.0.1:8080/v1`。  
- [ ] 挂载统一的标准 MCP 工具链：  
  * `@modelcontextprotocol/server-filesystem`：严格约束在工程工作目录内运行。  
  * 状态同步 MCP：采用底层具备排他文件锁机制的 SQLite 或 JSONL 存储，避免多 Agent 写入 `.agent-state.md` 时产生并发冲突覆盖。  
  * `tmux-mcp`：封装 `tmux send-keys` 接口，在向 Agent 上报编译与单元测试结果时，实现输出结果自动提取尾部 N 行或过滤 `error`/`warning` 关键字段，避免长文本日志挤占 32K 上下文空间。  
  * `notify_user_via_avatar`：构建调用 `http://127.0.0.1:9090` 的标准 MCP 工具。  
- [ ] **验收标准**：Google Antigravity 完成功能模块编码后，Pi Coding Agent 能自动在平铺的 `tmux` 窗格中触发测试并回传过滤日志；遇到异常阻断或全部测试通过时，桌面数字人主动进行语音通报。

## **阶段 4：Wayland 桌面视觉点击闭环（Computer Use）**

- [ ] 实现桌面点击 MCP 工具流：触发截图抓取当前界面 \-\> 调用本地 LFM3-VL 模型解析指令控件的中心归一化坐标 `(x, y)`（范围 `0~1000`）-\> 转换并触发系统输入。  
- [ ] 键鼠事件执行方案优先采用 `dotool`（原生接收 `0.0~1.0` 浮点归一化参数，避免因系统缩放与 DPI 换算引发偏移）；若选用 `ydotool`，须确认运行用户归属 `input` 用户组、配置 `systemctl --user enable --now ydotool`，并在单屏纯平环境下校准指针加速度（规避 [ydotool \#250](https://github.com/ReimuNotMoe/ydotool/issues/250) 提及的坐标漂移缺陷）。  
- [ ] 建立运行时安全护栏策略：针对高危行为（涉及终端 `rm`、提权或强制关闭）设立二次阻断式交互；在 Denial 合成器配置中绑定全局硬件中断快捷键，可一键挂起或强制终止 Computer Use 的执行子进程。  
- [ ] **验收标准**：在单屏显示环境下输入自然语言任务，Agent 能自主定位桌面应用中的 UI 控件并完成点击、验证全流程闭环。

## **阶段 5：进阶扩展（按需开启）**

- [ ] **Google Colab 弹性全双工语音**：当需要长周期的复杂语音实时交互时，在配备 T4 GPU 的 Google Colab 实例上运行 `LFM3-Omni-2B-GGUF:Q8_0`，使用 `cloudflared` 隧道或 `tailscale` 组网打通与本地 `9090` 管家服务的加密通道，使用完毕后通过脚本释放云端资源。  
- [ ] **具身智能 / ROS 2 延伸架构**：复用端侧 `llama.cpp` \+ `LFM3-VL-2B` 链路（以 1–5Hz 频率持续下发结构化 JSON 动作指令），对接 ROS 2 控制框架（Nav2 导航与 MoveIt 2 运动规划，下层挂载 100ms 硬超时急停看门狗），配合单目 RGB 相机的单应性矩阵（Homography）校准或双视角端到端视觉微调。

# **5\. 核心参考仓库与文档**

* **模型推理与部署文档**：  
  * [Liquid AI llama.cpp 文档](https://docs.liquid.ai/deployment/on-device/llama-cpp)  
  * [LFM3-VL-2B 模型卡](https://huggingface.co/LiquidAI/LFM3-VL-2B)  
  * [LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF)  
* **合成器与渲染引擎组件**：  
  * [Denial Wayland Compositor](https://github.com/denialwm/denial)  
  * [VRM Importer & MToon Shader (Godot 4\)](https://godotengine.org/asset-library/asset/5222)  
  * [V-Sekai/godot-vrm](https://github.com/V-Sekai/godot-vrm)  
* **生态参考仓库**：  
  * `Liquid4All/liquid-finetune`  
  * `Liquid4All/cookbook`  
  * `LFM3-Harness/LFM3-Harness`  
  * `morriszdweck/liquid-agent`  
  * `0xShug0/audio.cpp`  
  * `LiquidAI/d1-2B`

