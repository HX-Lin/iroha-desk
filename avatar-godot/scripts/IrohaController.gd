extends Node3D

const ClothXPBDScript := preload("res://scripts/ClothXPBD.gd")

enum AvatarState { FULL, DOCKED, SPEAKING, SLEEP }

@export var ws_url: String = "ws://127.0.0.1:9090/ws"
@export var api_base_url: String = "http://127.0.0.1:9090"
@export var dock_offset_x: float = -0.58
@export var slide_duration: float = 0.35
@export var post_speak_hold_sec: float = 2.5
@export var idle_fps: int = 15
@export var docked_fps: int = 5
@export var speaking_fps: int = 60
@export var sleep_fps: int = 2

@onready var avatar_pivot: Node3D = $AvatarPivot
@onready var audio_player: AudioStreamPlayer = $AudioStreamPlayer

var state: AvatarState = AvatarState.FULL
var workspace_busy: bool = false
var _slide_tween: Tween = null

# WebSocket client
var _ws := WebSocketPeer.new()
var _ws_connected: bool = false
var _ws_reconnect_timer: float = 0.0

# Audio & Lip-Sync
var _spectrum: AudioEffectSpectrumAnalyzerInstance = null
var _synthetic_speak_timer: float = 0.0
var _post_speak_timer: float = -1.0
var _mouth_aa: float = 0.0
var _mouth_ih: float = 0.0
var _mouth_ou: float = 0.0
var _mouth_ee: float = 0.0
var _mouth_oh: float = 0.0

# Idle animation
var _breath_time: float = 0.0
var _blink_cooldown: float = 2.5
var _blink_progress: float = 0.0
var _is_blinking: bool = false

# Blend shape bindings: canonical_name -> Array of {mesh: MeshInstance3D, idx: int}
var _blend_targets: Dictionary = {}
var _raw_blend_targets: Dictionary = {}
var _current_emotion: String = "neutral"

# Skeleton natural standing pose & JEPA motion playback
var _vrm_instance: Node3D = null
var _skeleton: Skeleton3D = null
var _bone_idx: Dictionary = {}
var _bone_rest_rot: Dictionary = {}
var _bone_global_rest_basis: Dictionary = {}
var _rest_foot_y: float = 0.129
var _rest_toe_y: float = 0.04
var _has_keytar_prop: bool = false
var _cloth_xpbd = null
var _skirt_xpbd = null
var _keytar_mesh: MeshInstance3D = null
var _keytar_attach: BoneAttachment3D = null
var _keytar_mode: String = "front"
var _keytar_snug_z: float = 0.0
var _keytar_shield_colliders: Array[VRMCollider] = []
var _keytar_node: Node3D = null
var _keytar_strap_node: Node3D = null
var _using_forma_keytar: bool = false

var _motion_frames: Array = []
var _motion_bone_names: Array = []
var _motion_face_names: Array = []
var _motion_fps: float = 24.0
var _motion_time: float = 0.0
var _motion_active: bool = false
var _motion_blend: float = 0.0
var _motion_smooth_bones: Dictionary = {}
var _motion_root_pos: Vector3 = Vector3.ZERO
var _motion_root_yaw: float = PI

# Placeholder fallback nodes
var _placeholder_root: Node3D = null
var _placeholder_mouth: MeshInstance3D = null
var _placeholder_eyes: Array[MeshInstance3D] = []

# Subtitle bubble & chat bar UI
var _ui_layer: CanvasLayer = null
var _subtitle_panel: PanelContainer = null
var _subtitle_label: Label = null
var _subtitle_tween: Tween = null
var _chat_bar: PanelContainer = null
var _chat_input: LineEdit = null
var _mic_button: Button = null
var _send_button: Button = null
var _mic_idle_style: StyleBoxFlat = null
var _mic_rec_style: StyleBoxFlat = null
var _chat_http: HTTPRequest = null
var _voice_http: HTTPRequest = null
var _is_recording: bool = false
var _chat_busy: bool = false

# Drag tracking
var _drag_pressing: bool = false
var _drag_started: bool = false
var _drag_press_pos: Vector2 = Vector2.ZERO

const BLEND_ALIASES := {
	"aa": ["aa", "a", "Fcl_MTH_A", "vrc.v_aa"],
	"ih": ["ih", "i", "Fcl_MTH_I", "vrc.v_ih"],
	"ou": ["ou", "u", "Fcl_MTH_U", "vrc.v_ou"],
	"ee": ["ee", "e", "Fcl_MTH_E", "vrc.v_e"],
	"oh": ["oh", "o", "Fcl_MTH_O", "vrc.v_o"],
	"blink": ["blink", "Blink", "Fcl_EYE_Close"],
	"happy": ["happy", "joy", "Joy", "Fcl_ALL_Joy"],
	"angry": ["angry", "Angry", "Fcl_ALL_Angry"],
	"sorrow": ["sorrow", "sad", "Sorrow", "Fcl_ALL_Sorrow"],
	"surprised": ["surprised", "Surprised", "Fcl_ALL_Surprised"],
	"relaxed": ["relaxed", "fun", "Fun", "Fcl_ALL_Fun"],
	"brow_joy": ["Fcl_BRW_Joy"],
	"brow_fun": ["Fcl_BRW_Fun"],
	"eye_joy": ["Fcl_EYE_Joy"],
	"mouth_up": ["Fcl_MTH_Up"],
}


func _ready() -> void:
	_configure_transparent_window()
	_build_subtitle_bubble()
	_build_chat_bar()
	_setup_http_clients()
	_spectrum = AudioServer.get_bus_effect_instance(0, 0) as AudioEffectSpectrumAnalyzerInstance
	_load_avatar_or_placeholder()
	_apply_state(AvatarState.FULL, true)
	_refresh_silhouette_deferred()
	_connect_ws()


func _build_subtitle_bubble() -> void:
	_ui_layer = CanvasLayer.new()
	_ui_layer.layer = 10
	add_child(_ui_layer)

	_subtitle_panel = PanelContainer.new()
	_subtitle_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_subtitle_panel.set_anchors_preset(Control.PRESET_TOP_WIDE)
	_subtitle_panel.offset_left = 12.0
	_subtitle_panel.offset_right = -12.0
	_subtitle_panel.offset_top = 12.0
	_subtitle_panel.offset_bottom = 64.0
	_subtitle_panel.visible = false
	_subtitle_panel.modulate.a = 0.0

	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.08, 0.11, 0.16, 0.82)
	style.border_color = Color(0.45, 0.78, 1.0, 0.55)
	style.set_border_width_all(1)
	style.set_corner_radius_all(12)
	style.content_margin_left = 12.0
	style.content_margin_right = 12.0
	style.content_margin_top = 8.0
	style.content_margin_bottom = 8.0
	_subtitle_panel.add_theme_stylebox_override("panel", style)
	_ui_layer.add_child(_subtitle_panel)

	var sys_font := SystemFont.new()
	sys_font.font_names = PackedStringArray(["Source Han Sans CN", "Noto Sans CJK SC", "Noto Sans CJK JP", "Sans-Serif"])

	_subtitle_label = Label.new()
	_subtitle_label.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_subtitle_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_subtitle_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_subtitle_label.add_theme_font_override("font", sys_font)
	_subtitle_label.add_theme_font_size_override("font_size", 16)
	_subtitle_label.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0, 1.0))
	_subtitle_panel.add_child(_subtitle_label)


func _build_chat_bar() -> void:
	if _ui_layer == null:
		return
	_chat_bar = PanelContainer.new()
	_chat_bar.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	_chat_bar.offset_left = 10.0
	_chat_bar.offset_right = -10.0
	_chat_bar.offset_top = -50.0
	_chat_bar.offset_bottom = -8.0

	var bar_style := StyleBoxFlat.new()
	bar_style.bg_color = Color(0.08, 0.11, 0.16, 0.86)
	bar_style.border_color = Color(0.45, 0.78, 1.0, 0.55)
	bar_style.set_border_width_all(1)
	bar_style.set_corner_radius_all(14)
	bar_style.content_margin_left = 8.0
	bar_style.content_margin_right = 8.0
	bar_style.content_margin_top = 4.0
	bar_style.content_margin_bottom = 4.0
	_chat_bar.add_theme_stylebox_override("panel", bar_style)
	_ui_layer.add_child(_chat_bar)

	var sys_font := SystemFont.new()
	sys_font.font_names = PackedStringArray(["Source Han Sans CN", "Noto Sans CJK SC", "Noto Sans CJK JP", "Sans-Serif"])

	var hbox := HBoxContainer.new()
	hbox.add_theme_constant_override("separation", 6)
	_chat_bar.add_child(hbox)

	_chat_input = LineEdit.new()
	_chat_input.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_chat_input.placeholder_text = "和彩叶说点什么..."
	_chat_input.add_theme_font_override("font", sys_font)
	_chat_input.add_theme_font_size_override("font_size", 14)
	_chat_input.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0, 1.0))
	_chat_input.add_theme_color_override("font_placeholder_color", Color(0.62, 0.72, 0.85, 0.85))
	var input_style := StyleBoxFlat.new()
	input_style.bg_color = Color(0.04, 0.06, 0.10, 0.72)
	input_style.set_corner_radius_all(8)
	input_style.content_margin_left = 8.0
	input_style.content_margin_right = 8.0
	_chat_input.add_theme_stylebox_override("normal", input_style)
	_chat_input.text_submitted.connect(_on_send_text)
	hbox.add_child(_chat_input)

	_mic_idle_style = StyleBoxFlat.new()
	_mic_idle_style.bg_color = Color(0.16, 0.24, 0.36, 0.9)
	_mic_idle_style.set_corner_radius_all(8)
	_mic_idle_style.content_margin_left = 8.0
	_mic_idle_style.content_margin_right = 8.0

	_mic_rec_style = StyleBoxFlat.new()
	_mic_rec_style.bg_color = Color(0.78, 0.20, 0.24, 0.95)
	_mic_rec_style.set_corner_radius_all(8)
	_mic_rec_style.content_margin_left = 8.0
	_mic_rec_style.content_margin_right = 8.0

	_mic_button = Button.new()
	_mic_button.text = "语音"
	_mic_button.custom_minimum_size = Vector2(52, 0)
	_mic_button.add_theme_font_override("font", sys_font)
	_mic_button.add_theme_font_size_override("font_size", 13)
	_mic_button.add_theme_stylebox_override("normal", _mic_idle_style)
	_mic_button.pressed.connect(_on_mic_pressed)
	hbox.add_child(_mic_button)

	var send_style := StyleBoxFlat.new()
	send_style.bg_color = Color(0.18, 0.45, 0.78, 0.92)
	send_style.set_corner_radius_all(8)
	send_style.content_margin_left = 8.0
	send_style.content_margin_right = 8.0

	_send_button = Button.new()
	_send_button.text = "发送"
	_send_button.custom_minimum_size = Vector2(52, 0)
	_send_button.add_theme_font_override("font", sys_font)
	_send_button.add_theme_font_size_override("font_size", 13)
	_send_button.add_theme_stylebox_override("normal", send_style)
	_send_button.pressed.connect(func(): _on_send_text(_chat_input.text))
	hbox.add_child(_send_button)


func _setup_http_clients() -> void:
	_chat_http = HTTPRequest.new()
	_chat_http.timeout = 35.0
	add_child(_chat_http)
	_chat_http.request_completed.connect(_on_chat_http_completed)

	_voice_http = HTTPRequest.new()
	_voice_http.timeout = 45.0
	add_child(_voice_http)
	_voice_http.request_completed.connect(_on_voice_http_completed)


func _set_recording_ui(active: bool) -> void:
	_is_recording = active
	if _mic_button == null:
		return
	_mic_button.text = "停止" if active else "语音"
	_mic_button.add_theme_stylebox_override("normal", _mic_rec_style if active else _mic_idle_style)


func _on_send_text(raw_text: String) -> void:
	var clean := raw_text.strip_edges()
	if clean.is_empty() or _chat_busy or _chat_http == null:
		return
	if _chat_input != null:
		_chat_input.text = ""
	_chat_busy = true
	if _send_button != null:
		_send_button.disabled = true
	_show_subtitle("思考中...")
	var body := JSON.stringify({"message": clean, "speak": true, "desktop_notify": false})
	var headers := PackedStringArray(["Content-Type: application/json"])
	var err := _chat_http.request(api_base_url + "/chat", headers, HTTPClient.METHOD_POST, body)
	if err != OK:
		_chat_busy = false
		if _send_button != null:
			_send_button.disabled = false
		_show_subtitle("发送失败，请检查 9090 服务")


func _on_chat_http_completed(result: int, response_code: int, _headers: PackedStringArray, _body: PackedByteArray) -> void:
	_chat_busy = false
	if _send_button != null:
		_send_button.disabled = false
	if result != HTTPRequest.RESULT_SUCCESS or response_code < 200 or response_code >= 300:
		_show_subtitle("对话请求失败 (" + str(response_code) + ")")


func _on_mic_pressed() -> void:
	if _voice_http == null:
		return
	var headers := PackedStringArray(["Content-Type: application/json"])
	if not _is_recording:
		_set_recording_ui(true)
		_show_subtitle("正在聆听，再次点击“停止”结束...")
		var err := _voice_http.request(api_base_url + "/voice/start", headers, HTTPClient.METHOD_POST, "{}")
		if err != OK:
			_set_recording_ui(false)
			_show_subtitle("无法启动录音")
	else:
		_set_recording_ui(false)
		_show_subtitle("正在识别语音...")
		var body := JSON.stringify({"auto_chat": true, "speak": true})
		var err := _voice_http.request(api_base_url + "/voice/stop", headers, HTTPClient.METHOD_POST, body)
		if err != OK:
			_show_subtitle("语音识别请求失败")


func _on_voice_http_completed(result: int, response_code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
	if result != HTTPRequest.RESULT_SUCCESS or response_code < 200 or response_code >= 300:
		_set_recording_ui(false)
		_show_subtitle("语音服务不可用 (" + str(response_code) + ")")
		return
	var parsed: Variant = JSON.parse_string(body.get_string_from_utf8())
	if typeof(parsed) != TYPE_DICTIONARY:
		return
	var data: Dictionary = parsed
	if data.has("ok") and not bool(data.get("ok", false)):
		_show_subtitle("没听清，再说一次吧~")


func _show_subtitle(text: String) -> void:
	if _subtitle_panel == null or _subtitle_label == null:
		return
	var clean := text.strip_edges()
	if clean.is_empty():
		_hide_subtitle()
		return
	_subtitle_label.text = clean
	_subtitle_panel.visible = true
	if _subtitle_tween != null and _subtitle_tween.is_valid():
		_subtitle_tween.kill()
	_subtitle_tween = create_tween()
	_subtitle_tween.tween_property(_subtitle_panel, "modulate:a", 1.0, 0.2)


func _hide_subtitle() -> void:
	if _subtitle_panel == null or not _subtitle_panel.visible:
		return
	if _subtitle_tween != null and _subtitle_tween.is_valid():
		_subtitle_tween.kill()
	_subtitle_tween = create_tween()
	_subtitle_tween.tween_property(_subtitle_panel, "modulate:a", 0.0, 0.25)
	_subtitle_tween.tween_callback(func(): _subtitle_panel.visible = false)


func _configure_transparent_window() -> void:
	var vp := get_viewport()
	if vp != null:
		vp.transparent_bg = true
	if DisplayServer.get_name() != "headless":
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_TRANSPARENT, true)
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_BORDERLESS, true)
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP, true)


func _load_avatar_or_placeholder() -> void:
	var vrm_path := OS.get_environment("IROHA_VRM_PATH").strip_edges()
	if vrm_path.is_empty():
		if ResourceLoader.exists("res://assets/models/iroha_softcloth.vrm"):
			vrm_path = "res://assets/models/iroha_softcloth.vrm"
		else:
			vrm_path = _find_first_vrm("res://assets/models")

	if not vrm_path.is_empty() and ResourceLoader.exists(vrm_path):
		var packed := ResourceLoader.load(vrm_path)
		if packed is PackedScene:
			var inst: Node = (packed as PackedScene).instantiate()
			if inst is Node3D:
				_vrm_instance = inst as Node3D
				_vrm_instance.rotation_degrees.y = 180.0
			avatar_pivot.add_child(inst)
			_index_blend_shapes(inst)
			_init_skeleton_pose(inst)
			_patch_vrm_spring_colliders(inst)
			set_keytar_mode(_keytar_mode)
			_apply_natural_pose(0.0, false)
			_resolve_arm_keytar_collisions()
			if _cloth_xpbd != null:
				_cloth_xpbd.reset_and_settle(_keytar_mode, 32, _keytar_snug_z, _using_forma_keytar)
			if _skirt_xpbd != null:
				_skirt_xpbd.reset_and_settle(_keytar_mode, 32, _keytar_snug_z, _using_forma_keytar)
			print("[IrohaDesk] Loaded VRM model: ", vrm_path)
			print("[IrohaDesk] Mapped blend shapes: ", _blend_targets.keys())
			return
		push_warning("[IrohaDesk] Failed to instantiate VRM scene at: " + vrm_path)

	print("[IrohaDesk] No .vrm found in res://assets/models/ — using stylized placeholder avatar.")
	_build_placeholder_avatar()


func _make_vrm_collider(bone_key: String, offset: Vector3, radius: float, is_capsule: bool = false, tail: Vector3 = Vector3.ZERO) -> VRMCollider:
	var c := VRMCollider.new()
	c.bone = _skeleton.get_bone_name(_bone_idx[bone_key]) if (_skeleton != null and _bone_idx.has(bone_key)) else bone_key
	c.offset = offset
	c.radius = radius
	c.is_capsule = is_capsule
	c.tail = tail
	return c


func _patch_vrm_spring_colliders(root: Node) -> void:
	if _skeleton == null:
		return
	var ctrl: VRMSpringBoneController = null
	var stack: Array[Node] = [root]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n is VRMSpringBoneController:
			ctrl = n as VRMSpringBoneController
			break
		for child in n.get_children():
			stack.append(child)
	if ctrl == null:
		return

	var torso_shield := VRMColliderGroup.new()
	torso_shield.colliders = [
		_make_vrm_collider("Hips", Vector3(0.0, 0.02, 0.0), 0.145),
		_make_vrm_collider("Spine", Vector3(0.0, 0.05, 0.0), 0.140),
		_make_vrm_collider("Spine", Vector3(0.0, 0.03, -0.10), 0.135),
		_make_vrm_collider("Chest", Vector3(0.0, 0.04, 0.0), 0.145),
		_make_vrm_collider("Chest", Vector3(0.0, 0.01, -0.11), 0.140),
		_make_vrm_collider("UpperChest", Vector3(0.0, 0.03, 0.0), 0.135),
		_make_vrm_collider("Head", Vector3(0.0, 0.07, -0.01), 0.135),
	]

	var leg_shield := VRMColliderGroup.new()
	leg_shield.colliders = [
		_make_vrm_collider("LeftUpperLeg", Vector3(0.0, -0.04, 0.0), 0.085, true, Vector3(0.0, -0.34, 0.0)),
		_make_vrm_collider("RightUpperLeg", Vector3(0.0, -0.04, 0.0), 0.085, true, Vector3(0.0, -0.34, 0.0)),
	]

	var groups: Array[VRMColliderGroup] = ctrl.collider_groups.duplicate()
	groups.append(torso_shield)
	groups.append(leg_shield)

	var keytar_shield: VRMColliderGroup = null
	_keytar_shield_colliders.clear()
	if _has_keytar_prop or _keytar_mesh != null or _keytar_node != null:
		keytar_shield = VRMColliderGroup.new()
		var kz := -0.172 if _using_forma_keytar else (-0.23 + _keytar_snug_z)
		_keytar_shield_colliders = [
			_make_vrm_collider("Spine", Vector3(-0.46, 0.12 if _using_forma_keytar else 0.14, kz), 0.046 if _using_forma_keytar else 0.058),
			_make_vrm_collider("Spine", Vector3(-0.22, 0.06, kz), 0.068 if _using_forma_keytar else 0.092),
			_make_vrm_collider("Spine", Vector3(0.03, -0.01, kz), 0.088 if _using_forma_keytar else 0.115),
			_make_vrm_collider("Spine", Vector3(0.24, -0.05, kz), 0.080 if _using_forma_keytar else 0.105),
		]
		keytar_shield.colliders = _keytar_shield_colliders
		groups.append(keytar_shield)

	for sb in ctrl.spring_bones:
		var cg_list: Array[VRMColliderGroup] = sb.collider_groups.duplicate()
		if not cg_list.has(torso_shield):
			cg_list.append(torso_shield)
		if keytar_shield != null and not cg_list.has(keytar_shield):
			cg_list.append(keytar_shield)
		var tag := (sb.comment + " " + sb.group).to_lower()
		if tag.contains("tail") or tag.contains("upperarm") or tag.contains("sleeve") or tag.contains("skirt") or tag.contains("coat"):
			if not cg_list.has(leg_shield):
				cg_list.append(leg_shield)
		if tag.contains("tail"):
			sb.stiffness_scale = maxf(sb.stiffness_scale, 1.8)
			sb.drag_force_scale = maxf(sb.drag_force_scale, 1.5)
			sb.gravity_dir_default = Vector3(0.0, -0.7, 0.7).normalized()
		elif tag.contains("upperarm") or tag.contains("sleeve"):
			sb.stiffness_scale = maxf(sb.stiffness_scale, 1.35)
			sb.drag_force_scale = maxf(sb.drag_force_scale, 1.35)
		sb.collider_groups = cg_list

	ctrl.collider_groups = groups
	print("[IrohaDesk] Patched SpringBone colliders on ", ctrl.spring_bones.size(), " spring groups")


func _find_first_vrm(dir_path: String) -> String:
	var dir := DirAccess.open(dir_path)
	if dir == null:
		return ""
	dir.list_dir_begin()
	var file_name := dir.get_next()
	while file_name != "":
		if not dir.current_is_dir() and file_name.to_lower().ends_with(".vrm"):
			dir.list_dir_end()
			return dir_path.path_join(file_name)
		file_name = dir.get_next()
	dir.list_dir_end()
	return ""


func _index_blend_shapes(root: Node) -> void:
	_blend_targets.clear()
	_raw_blend_targets.clear()
	var stack: Array[Node] = [root]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n is MeshInstance3D:
			var mi := n as MeshInstance3D
			if mi.mesh != null:
				var count := mi.get_blend_shape_count()
				for idx in range(count):
					var bname: String = str(mi.mesh.get_blend_shape_name(idx))
					if not _raw_blend_targets.has(bname):
						_raw_blend_targets[bname] = []
					_raw_blend_targets[bname].append({"mesh": mi, "idx": idx})
					for canonical in BLEND_ALIASES.keys():
						for alias in BLEND_ALIASES[canonical]:
							if bname.nocasecmp_to(alias) == 0:
								if not _blend_targets.has(canonical):
									_blend_targets[canonical] = []
								_blend_targets[canonical].append({"mesh": mi, "idx": idx})
								break
		for child in n.get_children():
			stack.append(child)


func _set_raw_blend_weight(bname: String, weight: float) -> void:
	if not _raw_blend_targets.has(bname):
		return
	var clamped := clampf(weight, 0.0, 1.0)
	for entry in _raw_blend_targets[bname]:
		var mi: MeshInstance3D = entry["mesh"]
		var idx: int = entry["idx"]
		if is_instance_valid(mi):
			mi.set_blend_shape_value(idx, clamped)


func _set_blend_weight(canonical: String, weight: float) -> void:
	if not _blend_targets.has(canonical):
		return
	var clamped := clampf(weight, 0.0, 1.0)
	for entry in _blend_targets[canonical]:
		var mi: MeshInstance3D = entry["mesh"]
		var idx: int = entry["idx"]
		if is_instance_valid(mi):
			mi.set_blend_shape_value(idx, clamped)


func _build_placeholder_avatar() -> void:
	_placeholder_root = Node3D.new()
	_placeholder_root.name = "PlaceholderAvatar"
	avatar_pivot.add_child(_placeholder_root)

	var body_mat := StandardMaterial3D.new()
	body_mat.albedo_color = Color(0.32, 0.68, 0.95, 1.0)
	body_mat.roughness = 0.45

	var skin_mat := StandardMaterial3D.new()
	skin_mat.albedo_color = Color(0.98, 0.88, 0.84, 1.0)
	skin_mat.roughness = 0.6

	var eye_mat := StandardMaterial3D.new()
	eye_mat.albedo_color = Color(0.12, 0.22, 0.36, 1.0)

	var mouth_mat := StandardMaterial3D.new()
	mouth_mat.albedo_color = Color(0.88, 0.38, 0.45, 1.0)

	var torso := MeshInstance3D.new()
	var torso_mesh := CapsuleMesh.new()
	torso_mesh.radius = 0.26
	torso_mesh.height = 0.72
	torso.mesh = torso_mesh
	torso.material_override = body_mat
	torso.position = Vector3(0.0, 0.62, 0.0)
	_placeholder_root.add_child(torso)

	var head := MeshInstance3D.new()
	var head_mesh := SphereMesh.new()
	head_mesh.radius = 0.24
	head_mesh.height = 0.48
	head.mesh = head_mesh
	head.material_override = skin_mat
	head.position = Vector3(0.0, 1.24, 0.0)
	_placeholder_root.add_child(head)

	for sx in [-0.08, 0.08]:
		var eye := MeshInstance3D.new()
		var eye_mesh := SphereMesh.new()
		eye_mesh.radius = 0.028
		eye_mesh.height = 0.056
		eye.mesh = eye_mesh
		eye.material_override = eye_mat
		eye.position = Vector3(sx, 1.27, 0.21)
		_placeholder_root.add_child(eye)
		_placeholder_eyes.append(eye)

	_placeholder_mouth = MeshInstance3D.new()
	var mouth_mesh := BoxMesh.new()
	mouth_mesh.size = Vector3(0.08, 0.02, 0.02)
	_placeholder_mouth.mesh = mouth_mesh
	_placeholder_mouth.material_override = mouth_mat
	_placeholder_mouth.position = Vector3(0.0, 1.15, 0.22)
	_placeholder_root.add_child(_placeholder_mouth)


func _connect_ws() -> void:
	_ws_connected = false
	_ws.inbound_buffer_size = 1024 * 1024
	_ws.outbound_buffer_size = 256 * 1024
	_ws.max_queued_packets = 64
	var err := _ws.connect_to_url(ws_url)
	if err != OK:
		_ws_reconnect_timer = 2.0


func _process(delta: float) -> void:
	_poll_websocket(delta)
	_update_idle_animation(delta)
	_update_speaking_state(delta)


func _poll_websocket(delta: float) -> void:
	_ws.poll()
	var ws_state := _ws.get_ready_state()
	if ws_state == WebSocketPeer.STATE_OPEN:
		if not _ws_connected:
			_ws_connected = true
		while _ws.get_available_packet_count() > 0:
			var raw := _ws.get_packet().get_string_from_utf8()
			_handle_ws_message(raw)
	elif ws_state == WebSocketPeer.STATE_CLOSED:
		if _ws_connected:
			_ws_connected = false
		_ws_reconnect_timer -= delta
		if _ws_reconnect_timer <= 0.0:
			_ws_reconnect_timer = 2.5
			_ws.inbound_buffer_size = 1024 * 1024
			_ws.outbound_buffer_size = 256 * 1024
			_ws.max_queued_packets = 64
			_ws.connect_to_url(ws_url)


func _handle_ws_message(raw: String) -> void:
	var parsed: Variant = JSON.parse_string(raw)
	if typeof(parsed) != TYPE_DICTIONARY:
		return
	var msg: Dictionary = parsed
	var msg_type: String = str(msg.get("type", ""))
	match msg_type:
		"workspace_busy":
			workspace_busy = bool(msg.get("busy", false))
			if state == AvatarState.FULL or state == AvatarState.DOCKED:
				_apply_state(AvatarState.DOCKED if workspace_busy else AvatarState.FULL)
		"set_state":
			var target := str(msg.get("state", "FULL")).to_upper()
			match target:
				"FULL":
					_apply_state(AvatarState.FULL)
				"DOCKED":
					_apply_state(AvatarState.DOCKED)
				"SLEEP":
					_apply_state(AvatarState.SLEEP)
		"speak":
			var emotion := str(msg.get("emotion", "neutral"))
			var audio_path := str(msg.get("audio_path", ""))
			var duration_hint := float(msg.get("duration_hint", 2.5))
			var display_text := str(msg.get("display_text", msg.get("text", "")))
			_start_speaking(audio_path, emotion, duration_hint, display_text)
		"listening":
			_set_recording_ui(bool(msg.get("active", false)))
		"keytar_mode":
			set_keytar_mode(str(msg.get("mode", "front")))
		"motion":
			if state != AvatarState.SLEEP:
				_start_motion_clip(msg)


func _start_speaking(audio_path: String, emotion: String, duration_hint: float, display_text: String = "") -> void:
	_post_speak_timer = -1.0
	_set_emotion(emotion)
	_apply_state(AvatarState.SPEAKING)
	_show_subtitle(display_text)

	var loaded_stream: AudioStream = null
	if not audio_path.is_empty() and FileAccess.file_exists(audio_path):
		loaded_stream = _load_wav_file(audio_path)

	if loaded_stream != null:
		audio_player.stream = loaded_stream
		audio_player.play()
		_synthetic_speak_timer = 0.0
	else:
		audio_player.stop()
		_synthetic_speak_timer = maxf(duration_hint, 1.0)


func _load_wav_file(path: String) -> AudioStreamWAV:
	var bytes := FileAccess.get_file_as_bytes(path)
	if bytes.size() < 44:
		return null
	if bytes.slice(0, 4).get_string_from_ascii() != "RIFF":
		return null
	if bytes.slice(8, 12).get_string_from_ascii() != "WAVE":
		return null

	var offset := 12
	var channels := 1
	var sample_rate := 22050
	var bits_per_sample := 16
	var pcm_data := PackedByteArray()

	while offset + 8 <= bytes.size():
		var chunk_id := bytes.slice(offset, offset + 4).get_string_from_ascii()
		var chunk_size := bytes.decode_u32(offset + 4)
		var chunk_start := offset + 8
		if chunk_id == "fmt " and chunk_start + 16 <= bytes.size():
			channels = bytes.decode_u16(chunk_start + 2)
			sample_rate = bytes.decode_u32(chunk_start + 4)
			bits_per_sample = bytes.decode_u16(chunk_start + 14)
		elif chunk_id == "data":
			var end_pos := mini(chunk_start + chunk_size, bytes.size())
			pcm_data = bytes.slice(chunk_start, end_pos)
			break
		offset = chunk_start + chunk_size + (chunk_size % 2)

	if pcm_data.is_empty():
		return null

	var stream := AudioStreamWAV.new()
	stream.format = AudioStreamWAV.FORMAT_8_BITS if bits_per_sample == 8 else AudioStreamWAV.FORMAT_16_BITS
	stream.mix_rate = sample_rate
	stream.stereo = channels >= 2
	stream.data = pcm_data
	return stream


func _init_skeleton_pose(root: Node) -> void:
	_skeleton = null
	_bone_idx.clear()
	_bone_rest_rot.clear()
	_bone_global_rest_basis.clear()
	_has_keytar_prop = false
	_cloth_xpbd = null
	_skirt_xpbd = null
	_keytar_mesh = null
	_keytar_attach = null
	_keytar_snug_z = 0.0
	_keytar_node = null
	_keytar_strap_node = null
	_using_forma_keytar = false

	var sleeve_mesh_inst: MeshInstance3D = null
	var skirt_mesh_inst: MeshInstance3D = null
	var stack: Array[Node] = [root]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n is Skeleton3D and _skeleton == null:
			_skeleton = n as Skeleton3D
		elif n is MeshInstance3D:
			var mi := n as MeshInstance3D
			var nm := mi.name.to_lower()
			if nm.contains("irohawidesleeves"):
				sleeve_mesh_inst = mi
			elif nm.contains("irohasoftskirt"):
				skirt_mesh_inst = mi
			elif mi.visible and (nm.contains("tripo") or nm.contains("guitar") or nm.contains("keytar")):
				_keytar_mesh = mi
				_has_keytar_prop = true
		for child in n.get_children():
			stack.append(child)

	if _skeleton == null:
		return

	var wanted := [
		"Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
		"LeftEye", "RightEye",
		"LeftShoulder", "RightShoulder",
		"LeftUpperArm", "RightUpperArm",
		"LeftLowerArm", "RightLowerArm",
		"LeftHand", "RightHand",
		"LeftUpperLeg", "RightUpperLeg",
		"LeftLowerLeg", "RightLowerLeg",
		"LeftFoot", "RightFoot",
		"LeftToes", "RightToes",
	]
	for side in ["Left", "Right"]:
		for finger in ["Index", "Middle", "Ring", "Little"]:
			for seg in ["Proximal", "Intermediate", "Distal"]:
				wanted.append(side + finger + seg)
		wanted.append(side + "ThumbProximal")
		wanted.append(side + "ThumbDistal")
	var wanted_lower := {}
	for w in wanted:
		wanted_lower[w.to_lower()] = w

	for i in range(_skeleton.get_bone_count()):
		var bname := _skeleton.get_bone_name(i)
		var bl := bname.to_lower()
		if wanted_lower.has(bl):
			var canonical: String = wanted_lower[bl]
			_bone_idx[canonical] = i
			_bone_rest_rot[i] = _skeleton.get_bone_rest(i).basis.get_rotation_quaternion()
			_bone_global_rest_basis[i] = _skeleton.get_bone_global_rest(i).basis.orthonormalized()

	if _bone_idx.has("LeftFoot") and _bone_idx.has("RightFoot"):
		_rest_foot_y = minf(
			_skeleton.get_bone_global_rest(_bone_idx["LeftFoot"]).origin.y,
			_skeleton.get_bone_global_rest(_bone_idx["RightFoot"]).origin.y
		)
	if _bone_idx.has("LeftToes") and _bone_idx.has("RightToes"):
		_rest_toe_y = minf(
			_skeleton.get_bone_global_rest(_bone_idx["LeftToes"]).origin.y,
			_skeleton.get_bone_global_rest(_bone_idx["RightToes"]).origin.y
		)

	if sleeve_mesh_inst != null:
		var xpbd = ClothXPBDScript.new()
		if xpbd.setup(_skeleton, sleeve_mesh_inst, _bone_idx, _bone_global_rest_basis, "sleeves"):
			_cloth_xpbd = xpbd
			var backend := "Rust GDExtension (IrohaClothSolver)" if xpbd.is_rust_backend() else "GDScript"
			print("[IrohaDesk] Initialized ClothXPBD for IrohaWideSleeves [%s]" % backend)
	if skirt_mesh_inst != null:
		var sxpbd = ClothXPBDScript.new()
		if sxpbd.setup(_skeleton, skirt_mesh_inst, _bone_idx, _bone_global_rest_basis, "skirt"):
			_skirt_xpbd = sxpbd
			var sbackend := "Rust GDExtension (IrohaClothSolver)" if sxpbd.is_rust_backend() else "GDScript"
			print("[IrohaDesk] Initialized ClothXPBD for IrohaSoftSkirt [%s]" % sbackend)

	if _bone_idx.has("Spine"):
		var has_forma_kt := ResourceLoader.exists("res://assets/models/iroha_keytar_forma.glb")
		var has_forma_acc := ResourceLoader.exists("res://assets/models/iroha_accessories_forma.glb")
		if has_forma_kt or has_forma_acc or (_keytar_mesh != null and _keytar_mesh.skin == null):
			_keytar_attach = BoneAttachment3D.new()
			_keytar_attach.bone_name = _skeleton.get_bone_name(_bone_idx["Spine"])
			_skeleton.add_child(_keytar_attach)

		if has_forma_kt:
			var kt_scene := ResourceLoader.load("res://assets/models/iroha_keytar_forma.glb") as PackedScene
			if kt_scene != null:
				_keytar_node = kt_scene.instantiate() as Node3D
				_keytar_attach.add_child(_keytar_node)
				_using_forma_keytar = true
				_has_keytar_prop = true
				var fstack: Array[Node] = [_keytar_node]
				while not fstack.is_empty():
					var fn: Node = fstack.pop_back()
					if fn is Node3D and fn.name.to_lower().contains("strap"):
						_keytar_strap_node = fn as Node3D
						break
					for fc in fn.get_children():
						fstack.append(fc)
				if _keytar_mesh != null:
					_keytar_mesh.visible = false
				print("[IrohaDesk] Mounted Forma Cyber-Keytar on Spine")

		if has_forma_acc:
			var acc_scene := ResourceLoader.load("res://assets/models/iroha_accessories_forma.glb") as PackedScene
			if acc_scene != null:
				var acc_node := acc_scene.instantiate() as Node3D
				_keytar_attach.add_child(acc_node)
				print("[IrohaDesk] Mounted Forma tactical waist buckles on Spine")

		if not _using_forma_keytar and _keytar_mesh != null and _keytar_mesh.skin == null:
			_keytar_snug_z = 0.032
			if _keytar_mesh.get_parent() != null:
				_keytar_mesh.get_parent().remove_child(_keytar_mesh)
			_keytar_attach.add_child(_keytar_mesh)
			_keytar_mesh.transform = Transform3D.IDENTITY


func set_keytar_mode(mode: String) -> void:
	var m := mode.to_lower().strip_edges()
	if m != "front" and m != "back" and m != "hidden":
		m = "front"
	_keytar_mode = m
	_has_keytar_prop = (m == "front")
	var target_prop: Node3D = _keytar_node if _keytar_node != null else _keytar_mesh
	if target_prop != null:
		match m:
			"front":
				target_prop.visible = true
				target_prop.transform = Transform3D.IDENTITY
				if _keytar_strap_node != null:
					_keytar_strap_node.visible = true
			"back":
				target_prop.visible = true
				if _using_forma_keytar:
					target_prop.transform = Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, 0.06, 0.03))
				else:
					target_prop.transform = Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, -0.06, 0.06))
				if _keytar_strap_node != null:
					_keytar_strap_node.visible = false
			"hidden":
				target_prop.visible = false
	var kz := -0.172 if _using_forma_keytar else (-0.23 + _keytar_snug_z)
	var front_defs := [
		[Vector3(-0.46 if _using_forma_keytar else -0.50, 0.12 if _using_forma_keytar else 0.14, kz), 0.046 if _using_forma_keytar else 0.058],
		[Vector3(-0.22 if _using_forma_keytar else -0.24, 0.06, kz), 0.068 if _using_forma_keytar else 0.092],
		[Vector3(0.03 if _using_forma_keytar else 0.02, -0.01, kz), 0.088 if _using_forma_keytar else 0.115],
		[Vector3(0.24 if _using_forma_keytar else 0.25, -0.05 if _using_forma_keytar else -0.06, kz), 0.080 if _using_forma_keytar else 0.105],
	]
	for i in range(mini(_keytar_shield_colliders.size(), front_defs.size())):
		var c := _keytar_shield_colliders[i]
		var p: Vector3 = front_defs[i][0]
		var r: float = front_defs[i][1]
		if m == "front":
			c.offset = p
			c.radius = r
		elif m == "back":
			if _using_forma_keytar:
				c.offset = Vector3(-p.x, p.y + 0.06, -p.z + 0.03)
			else:
				c.offset = Vector3(-p.x, p.y - 0.06, -p.z + 0.06)
			c.radius = r
		else:
			c.offset = Vector3(0.0, -5.0, 0.0)
			c.radius = 0.001


func _ground_feet_to_floor(weight: float = 1.0) -> void:
	if _skeleton == null or _vrm_instance == null or not _skeleton.is_inside_tree():
		return
	if not (_bone_idx.has("LeftFoot") and _bone_idx.has("RightFoot")):
		return
	var lf_y := (_skeleton.global_transform * _skeleton.get_bone_global_pose(_bone_idx["LeftFoot"]).origin).y
	var rf_y := (_skeleton.global_transform * _skeleton.get_bone_global_pose(_bone_idx["RightFoot"]).origin).y
	var dy := maxf(_rest_foot_y - lf_y, _rest_foot_y - rf_y)
	if _bone_idx.has("LeftToes") and _bone_idx.has("RightToes"):
		var lt_y := (_skeleton.global_transform * _skeleton.get_bone_global_pose(_bone_idx["LeftToes"]).origin).y
		var rt_y := (_skeleton.global_transform * _skeleton.get_bone_global_pose(_bone_idx["RightToes"]).origin).y
		dy = maxf(dy, maxf(_rest_toe_y - lt_y, _rest_toe_y - rt_y))
	_vrm_instance.position.y += dy * clampf(weight, 0.0, 1.0)


func _set_bone_skel_rotation(bone_key: String, q_skel: Quaternion) -> void:
	if _skeleton == null or not _bone_idx.has(bone_key):
		return
	var idx: int = _bone_idx[bone_key]
	var rest_q: Quaternion = _bone_rest_rot[idx]
	var bg: Basis = _bone_global_rest_basis[idx]
	var local_delta: Quaternion = (bg.inverse() * Basis(q_skel) * bg).get_rotation_quaternion()
	_skeleton.set_bone_pose_rotation(idx, (rest_q * local_delta).normalized())


func _get_keytar_spine_frame() -> Transform3D:
	var spine_idx: int = _bone_idx["Spine"]
	var spine_pose: Transform3D = _skeleton.get_bone_global_pose(spine_idx)
	var spine_rest_basis: Basis = _bone_global_rest_basis[spine_idx]
	var keytar_basis: Basis = (spine_pose.basis.orthonormalized() * spine_rest_basis.inverse()).orthonormalized()
	return Transform3D(keytar_basis, spine_pose.origin)


func _apply_bone_skel_delta(bone_key: String, q_delta_skel: Quaternion) -> void:
	if _skeleton == null or not _bone_idx.has(bone_key):
		return
	var idx: int = _bone_idx[bone_key]
	var parent_idx: int = _skeleton.get_bone_parent(idx)
	var b_parent := Basis.IDENTITY
	if parent_idx >= 0:
		b_parent = _skeleton.get_bone_global_pose(parent_idx).basis.orthonormalized()
	var q_delta_local: Quaternion = (b_parent.inverse() * Basis(q_delta_skel) * b_parent).get_rotation_quaternion()
	_skeleton.set_bone_pose_rotation(idx, (q_delta_local * _skeleton.get_bone_pose_rotation(idx)).normalized())


func _push_point_out_of_keytar_obb(
	p_sp: Vector3,
	sh_sp: Vector3,
	max_reach: float,
	side: String,
	radius: float,
	center_k: Vector3,
	half_k: Vector3,
	is_neck: bool
) -> Dictionary:
	var r_tilt := Basis(Vector3.BACK, deg_to_rad(-11.0))
	var p_k := r_tilt.transposed() * p_sp
	var he := half_k + Vector3(radius, radius, radius)
	var d := p_k - center_k
	if absf(d.x) >= he.x or absf(d.y) >= he.y or absf(d.z) >= he.z:
		return {"hit": false, "pos": p_sp, "pen": 0.0}

	var best_cost := 1e9
	var best_k := p_k
	var best_pen := 0.0
	var reach_lim := max_reach * 0.985

	# 1. Back escape (+Z): only allowed outside chest core
	if p_k.z > (center_k.z + half_k.z * 0.35) and absf(p_k.x) > 0.135:
		var p_back := Vector3(p_k.x, p_k.y, center_k.z + he.z)
		var pen_back := (center_k.z + he.z) - p_k.z
		if pen_back < best_cost:
			best_cost = pen_back
			best_k = p_back
			best_pen = pen_back

	# 2. Front escape (-Z) if reachable
	var p_front := Vector3(p_k.x, p_k.y, center_k.z - he.z)
	if (r_tilt * p_front - sh_sp).length() <= reach_lim:
		var pen_front := p_k.z - (center_k.z - he.z)
		var cost_front := pen_front * 0.85
		if cost_front < best_cost:
			best_cost = cost_front
			best_k = p_front
			best_pen = pen_front

	# 3. Up escape (+Y): valid if within reach
	var p_up := Vector3(p_k.x, center_k.y + he.y, p_k.z)
	var pen_up := (center_k.y + he.y) - p_k.y
	if (r_tilt * p_up - sh_sp).length() <= reach_lim and pen_up < best_cost:
		best_cost = pen_up
		best_k = p_up
		best_pen = pen_up

	# 3b. Down escape (-Y) when arm is below keytar midline
	if p_k.y < center_k.y - 0.03:
		var p_down := Vector3(p_k.x, center_k.y - he.y, p_k.z)
		if (r_tilt * p_down - sh_sp).length() <= reach_lim:
			var pen_down := p_k.y - (center_k.y - he.y)
			var cost_down := pen_down * 1.05
			if cost_down < best_cost:
				best_cost = cost_down
				best_k = p_down
				best_pen = pen_down

	# 4. Side escape
	if not is_neck and side == "Right" and p_k.x > 0.10:
		var p_side := Vector3(center_k.x + he.x, p_k.y, p_k.z)
		if (r_tilt * p_side - sh_sp).length() <= reach_lim:
			var pen_side := he.x - absf(d.x)
			if pen_side < best_cost:
				best_cost = pen_side
				best_k = p_side
				best_pen = pen_side
	elif is_neck and side == "Left" and p_k.x < -0.52:
		var p_side_l := Vector3(center_k.x - he.x, p_k.y, p_k.z)
		if (r_tilt * p_side_l - sh_sp).length() <= reach_lim:
			var pen_side_l := he.x - absf(d.x)
			if pen_side_l < best_cost:
				best_cost = pen_side_l
				best_k = p_side_l
				best_pen = pen_side_l

	if best_cost >= 1e8:
		best_k = p_up
		best_pen = pen_up

	return {"hit": true, "pos": r_tilt * best_k, "pen": best_pen}


func _push_point_out_of_obstacles(p_sp: Vector3, sh_sp: Vector3, max_reach: float, side: String, radius: float) -> Dictionary:
	var cur_sp := p_sp
	var hit := false
	var max_pen := 0.0

	# 1. Torso core cylinder in Spine-local space
	if cur_sp.y >= -0.14 and cur_sp.y <= 0.26:
		var cx := 0.0
		var cz := -0.015
		var dx := cur_sp.x - cx
		var dz := cur_sp.z - cz
		var dist_xz := sqrt(dx * dx + dz * dz)
		var r_torso := 0.096 + radius
		if dist_xz < r_torso:
			var pen_t := r_torso - dist_xz
			max_pen = maxf(max_pen, pen_t)
			hit = true
			var dir_xz := Vector2(dx, dz)
			if absf(dx) < 0.04 or dist_xz < 1e-4:
				var out_x := -1.0 if side == "Left" else 1.0
				dir_xz = Vector2(out_x * 0.85, -0.52).normalized()
			else:
				dir_xz = dir_xz.normalized()
			cur_sp.x = cx + dir_xz.x * r_torso
			cur_sp.z = cz + dir_xz.y * r_torso

	# 2. Keytar Body & Neck OBBs
	if _has_keytar_prop:
		var kt_rad := (radius + 0.012) if _using_forma_keytar else radius
		var b_c := Vector3(0.050, -0.015, -0.176) if _using_forma_keytar else Vector3(0.053, -0.020, -0.236 + _keytar_snug_z)
		var b_h := Vector3(0.275, 0.114, 0.034) if _using_forma_keytar else Vector3(0.305, 0.128, 0.098)
		var res_body := _push_point_out_of_keytar_obb(
			cur_sp, sh_sp, max_reach, side, kt_rad, b_c, b_h, false
		)
		if res_body["hit"]:
			hit = true
			cur_sp = res_body["pos"]
			max_pen = maxf(max_pen, float(res_body["pen"]))

		var n_c := Vector3(-0.405, 0.002, -0.175) if _using_forma_keytar else Vector3(-0.469, 0.025, -0.240 + _keytar_snug_z)
		var n_h := Vector3(0.220, 0.042, 0.026) if _using_forma_keytar else Vector3(0.205, 0.085, 0.044)
		var res_neck := _push_point_out_of_keytar_obb(
			cur_sp, sh_sp, max_reach, side, kt_rad, n_c, n_h, true
		)
		if res_neck["hit"]:
			hit = true
			cur_sp = res_neck["pos"]
			max_pen = maxf(max_pen, float(res_neck["pen"]))

	return {"hit": hit, "pos": cur_sp, "pen": max_pen}


func _aim_bone_toward(bone_key: String, joint_pos: Vector3, cur_pt: Vector3, tgt_pt: Vector3, weight: float) -> void:
	var v_cur := cur_pt - joint_pos
	var v_tgt := tgt_pt - joint_pos
	if v_cur.length_squared() < 1e-8 or v_tgt.length_squared() < 1e-8:
		return
	var u_cur := v_cur.normalized()
	var u_tgt := v_tgt.normalized()
	var d := u_cur.dot(u_tgt)
	if d > 0.99999:
		return
	var q_delta: Quaternion
	if d < -0.999:
		var axis := u_cur.cross(Vector3.UP)
		if axis.length_squared() < 1e-6:
			axis = u_cur.cross(Vector3.RIGHT)
		q_delta = Quaternion(axis.normalized(), PI)
	else:
		q_delta = Quaternion(u_cur, u_tgt)
	var q_step := Quaternion.IDENTITY.slerp(q_delta, clampf(weight, 0.0, 1.0)).normalized()
	_apply_bone_skel_delta(bone_key, q_step)


func _resolve_arm_keytar_collisions() -> float:
	if _skeleton == null or not _bone_idx.has("Spine"):
		return 0.0
	var kt_xform := _get_keytar_spine_frame()
	var kt_inv := kt_xform.affine_inverse()

	for side in ["Left", "Right"]:
		var u_key: String = side + "UpperArm"
		var l_key: String = side + "LowerArm"
		var h_key: String = side + "Hand"
		if not (_bone_idx.has(u_key) and _bone_idx.has(l_key) and _bone_idx.has(h_key)):
			continue
		var u_idx: int = _bone_idx[u_key]
		var l_idx: int = _bone_idx[l_key]
		var h_idx: int = _bone_idx[h_key]

		var sh0: Vector3 = _skeleton.get_bone_global_pose(u_idx).origin
		var el0: Vector3 = _skeleton.get_bone_global_pose(l_idx).origin
		var ha0: Vector3 = _skeleton.get_bone_global_pose(h_idx).origin
		var arm_u_len := (el0 - sh0).length()
		var arm_l_len := (ha0 - el0).length()
		var max_reach := arm_u_len + arm_l_len

		for _iter in range(12):
			var sh_skel: Vector3 = _skeleton.get_bone_global_pose(u_idx).origin
			var el_skel: Vector3 = _skeleton.get_bone_global_pose(l_idx).origin
			var ha_skel: Vector3 = _skeleton.get_bone_global_pose(h_idx).origin
			var sh_sp: Vector3 = kt_inv * sh_skel
			var el_sp: Vector3 = kt_inv * el_skel

			var res_el := _push_point_out_of_obstacles(el_sp, sh_sp, arm_u_len, side, 0.036)
			if res_el["hit"]:
				_aim_bone_toward(u_key, sh_skel, el_skel, kt_xform * (res_el["pos"] as Vector3), 0.95)
				sh_skel = _skeleton.get_bone_global_pose(u_idx).origin
				el_skel = _skeleton.get_bone_global_pose(l_idx).origin
				ha_skel = _skeleton.get_bone_global_pose(h_idx).origin
				sh_sp = kt_inv * sh_skel

			var tip_dir := (ha_skel - el_skel).normalized()
			var samples := [
				{"t": 0.45, "pt": el_skel.lerp(ha_skel, 0.45), "r": 0.038, "reach": arm_u_len + 0.45 * arm_l_len, "is_mid1": true, "is_tip": false},
				{"t": 0.78, "pt": el_skel.lerp(ha_skel, 0.78), "r": 0.036, "reach": arm_u_len + 0.78 * arm_l_len, "is_mid1": false, "is_tip": false},
				{"t": 1.00, "pt": ha_skel, "r": 0.036, "reach": max_reach, "is_mid1": false, "is_tip": false},
				{"t": 1.00, "pt": ha_skel + tip_dir * 0.070, "r": 0.030, "reach": max_reach + 0.070, "is_mid1": false, "is_tip": true},
			]

			var best_pen := 0.0
			var best_res := {}
			var best_sample := {}
			for s in samples:
				var p_sp: Vector3 = kt_inv * (s["pt"] as Vector3)
				var res := _push_point_out_of_obstacles(p_sp, sh_sp, float(s["reach"]), side, float(s["r"]))
				if res["hit"] and float(res["pen"]) > best_pen:
					best_pen = float(res["pen"])
					best_res = res
					best_sample = s

			if best_pen > 0.0:
				var tgt_skel: Vector3 = kt_xform * (best_res["pos"] as Vector3)
				var best_pt: Vector3 = best_sample["pt"]
				var unreachable_from_elbow := (tgt_skel - el_skel).length() > arm_l_len * 1.15
				var u_weight := 0.85 if (bool(best_sample["is_mid1"]) or unreachable_from_elbow) else 0.55
				_aim_bone_toward(u_key, sh_skel, best_pt, tgt_skel, u_weight)

				el_skel = _skeleton.get_bone_global_pose(l_idx).origin
				ha_skel = _skeleton.get_bone_global_pose(h_idx).origin
				var cur_pt_after: Vector3
				if bool(best_sample["is_tip"]):
					cur_pt_after = ha_skel + (ha_skel - el_skel).normalized() * 0.070
				else:
					cur_pt_after = el_skel.lerp(ha_skel, float(best_sample["t"]))
				_aim_bone_toward(l_key, el_skel, cur_pt_after, tgt_skel, 1.0)
			elif not res_el["hit"]:
				break

	# Final read-only penetration check
	var max_rem_pen := 0.0
	for side in ["Left", "Right"]:
		var u_key: String = side + "UpperArm"
		var l_key: String = side + "LowerArm"
		var h_key: String = side + "Hand"
		if not (_bone_idx.has(u_key) and _bone_idx.has(l_key) and _bone_idx.has(h_key)):
			continue
		var sh_skel: Vector3 = _skeleton.get_bone_global_pose(_bone_idx[u_key]).origin
		var el_skel: Vector3 = _skeleton.get_bone_global_pose(_bone_idx[l_key]).origin
		var ha_skel: Vector3 = _skeleton.get_bone_global_pose(_bone_idx[h_key]).origin
		var sh_sp: Vector3 = kt_inv * sh_skel
		var arm_u_len := (el_skel - sh_skel).length()
		var arm_l_len := (ha_skel - el_skel).length()
		var max_reach := arm_u_len + arm_l_len
		var tip_pt := ha_skel + (ha_skel - el_skel).normalized() * 0.070
		for chk in [
			{"pt": el_skel, "r": 0.036, "reach": arm_u_len},
			{"pt": el_skel.lerp(ha_skel, 0.45), "r": 0.038, "reach": arm_u_len + 0.45 * arm_l_len},
			{"pt": el_skel.lerp(ha_skel, 0.78), "r": 0.036, "reach": arm_u_len + 0.78 * arm_l_len},
			{"pt": ha_skel, "r": 0.036, "reach": max_reach},
			{"pt": tip_pt, "r": 0.030, "reach": max_reach + 0.070},
		]:
			var res := _push_point_out_of_obstacles(kt_inv * (chk["pt"] as Vector3), sh_sp, float(chk["reach"]), side, float(chk["r"]))
			if res["hit"]:
				max_rem_pen = maxf(max_rem_pen, float(res["pen"]))
	return max_rem_pen


func _apply_natural_pose(breath_phase: float, speaking: bool = false) -> void:
	if _skeleton == null:
		return
	var br := sin(breath_phase * 1.8)
	var sw := sin(breath_phase * 0.75)
	var speak_lift := (1.5 + sin(breath_phase * 5.2) * 1.2) if speaking else 0.0

	for neutral_b in ["Hips", "Spine", "Neck", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg", "LeftFoot", "RightFoot", "LeftToes", "RightToes"]:
		_set_bone_skel_rotation(neutral_b, Quaternion.IDENTITY)

	_set_bone_skel_rotation("LeftShoulder", Quaternion(Vector3.BACK, deg_to_rad(6.0 + br * 0.8)))
	_set_bone_skel_rotation("RightShoulder", Quaternion(Vector3.BACK, deg_to_rad(-6.0 - br * 0.8)))

	_set_bone_skel_rotation(
		"LeftUpperArm",
		Quaternion(Vector3.RIGHT, deg_to_rad(8.0 + speak_lift * 0.6))
			* Quaternion(Vector3.BACK, deg_to_rad(68.0 - br * 1.4 - speak_lift))
	)
	_set_bone_skel_rotation(
		"RightUpperArm",
		Quaternion(Vector3.RIGHT, deg_to_rad(8.0 + speak_lift * 0.6))
			* Quaternion(Vector3.BACK, deg_to_rad(-68.0 + br * 1.4 + speak_lift))
	)

	_set_bone_skel_rotation("LeftLowerArm", Quaternion(Vector3.UP, deg_to_rad(-16.0 - speak_lift * 1.5)))
	_set_bone_skel_rotation("RightLowerArm", Quaternion(Vector3.UP, deg_to_rad(16.0 + speak_lift * 1.5)))

	_set_bone_skel_rotation("LeftHand", Quaternion(Vector3.BACK, deg_to_rad(8.0)))
	_set_bone_skel_rotation("RightHand", Quaternion(Vector3.BACK, deg_to_rad(-8.0)))

	_set_bone_skel_rotation("Chest", Quaternion(Vector3.RIGHT, deg_to_rad(br * 1.2)))
	_set_bone_skel_rotation("UpperChest", Quaternion(Vector3.RIGHT, deg_to_rad(br * 0.8)))

	var head_nod := (sin(breath_phase * 4.2) * 1.8) if speaking else (br * 0.6)
	_set_bone_skel_rotation(
		"Head",
		Quaternion(Vector3.UP, deg_to_rad(sw * 2.5))
			* Quaternion(Vector3.BACK, deg_to_rad(sin(breath_phase * 0.55) * 1.8))
			* Quaternion(Vector3.RIGHT, deg_to_rad(head_nod))
	)

	# Relaxed natural finger curl
	for side in ["Left", "Right"]:
		var sign_z := 1.0 if side == "Left" else -1.0
		for finger in ["Index", "Middle", "Ring", "Little"]:
			var f_scale := 0.85 if finger == "Index" else (1.15 if finger == "Little" else 1.0)
			for seg in ["Proximal", "Intermediate", "Distal"]:
				_set_bone_skel_rotation(side + finger + seg, Quaternion(Vector3.BACK, deg_to_rad(sign_z * 20.0 * f_scale)))
		_set_bone_skel_rotation(side + "ThumbProximal", Quaternion(Vector3.UP, deg_to_rad(-sign_z * 14.0)))
		_set_bone_skel_rotation(side + "ThumbDistal", Quaternion(Vector3.UP, deg_to_rad(-sign_z * 12.0)))

	# Subtle natural eye saccades + gentle cursor gaze when active
	var gaze_yaw := sin(breath_phase * 1.9) * 0.035 + sin(breath_phase * 4.7) * 0.012
	var gaze_pitch := cos(breath_phase * 1.4) * 0.025
	if DisplayServer.get_name() != "headless" and (state == AvatarState.FULL or state == AvatarState.SPEAKING):
		var vp := get_viewport()
		if vp != null:
			var sz := Vector2(vp.get_visible_rect().size)
			if sz.x > 0.0 and sz.y > 0.0:
				var mpos := vp.get_mouse_position()
				gaze_yaw += clampf((mpos.x / sz.x - 0.5) * 0.25, -0.18, 0.18)
				gaze_pitch += clampf((0.3 - mpos.y / sz.y) * 0.18, -0.14, 0.14)
	var q_eye := Quaternion.from_euler(Vector3(gaze_pitch, gaze_yaw, 0.0))
	_set_bone_skel_rotation("LeftEye", q_eye)
	_set_bone_skel_rotation("RightEye", q_eye)


func _set_emotion(emotion: String) -> void:
	for key in ["happy", "angry", "sorrow", "surprised", "relaxed", "brow_joy", "brow_fun", "eye_joy", "mouth_up"]:
		_set_blend_weight(key, 0.0)
	_current_emotion = emotion.to_lower()
	match _current_emotion:
		"happy":
			_set_blend_weight("happy", 0.75)
			_set_blend_weight("brow_joy", 0.45)
			_set_blend_weight("mouth_up", 0.40)
		"alert", "angry":
			_set_blend_weight("surprised", 0.55)
		"thinking":
			_set_blend_weight("relaxed", 0.4)
			_set_blend_weight("brow_fun", 0.35)
		"sad", "sorrow":
			_set_blend_weight("sorrow", 0.65)
		_:
			_set_blend_weight("brow_fun", 0.20)
			_set_blend_weight("mouth_up", 0.20)


func _start_motion_clip(msg: Dictionary) -> void:
	var frames: Variant = msg.get("frames", [])
	if typeof(frames) != TYPE_ARRAY or (frames as Array).is_empty():
		return
	_motion_frames = frames as Array
	_motion_bone_names = msg.get("bone_names", [])
	_motion_face_names = msg.get("face_names", [])
	_motion_fps = maxf(float(msg.get("fps", 24.0)), 1.0)
	_motion_time = 0.0
	_motion_active = true
	Engine.max_fps = maxi(Engine.max_fps, 30)
	print("[IrohaDesk] Playing motion: ", str(msg.get("intent", "unknown")), " (", _motion_frames.size(), " frames)")


func _blend_bone_skel_rotation(bone_key: String, q_skel: Quaternion, weight: float) -> void:
	if _skeleton == null or not _bone_idx.has(bone_key):
		return
	var idx: int = _bone_idx[bone_key]
	var rest_q: Quaternion = _bone_rest_rot[idx]
	var bg: Basis = _bone_global_rest_basis[idx]
	var local_delta: Quaternion = (bg.inverse() * Basis(q_skel) * bg).get_rotation_quaternion()
	var target_pose := (rest_q * local_delta).normalized()
	var cur_pose := _skeleton.get_bone_pose_rotation(idx)
	_skeleton.set_bone_pose_rotation(idx, cur_pose.slerp(target_pose, clampf(weight, 0.0, 1.0)).normalized())


func _stop_motion_clip() -> void:
	_motion_active = false
	_motion_blend = 0.0
	_motion_frames = []
	_motion_smooth_bones.clear()
	_motion_root_pos = Vector3.ZERO
	_motion_root_yaw = PI
	if _vrm_instance != null:
		_vrm_instance.position = Vector3.ZERO
		_vrm_instance.rotation.y = PI
	for bname in ["Hips", "Spine", "Neck", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg", "LeftFoot", "RightFoot", "LeftToes", "RightToes"]:
		_set_bone_skel_rotation(bname, Quaternion.IDENTITY)
	for bs_name in [
		"Fcl_EYE_Close_L", "Fcl_EYE_Close_R", "Fcl_EYE_Joy_L", "Fcl_EYE_Joy_R",
		"Fcl_EYE_Surprised", "Fcl_EYE_Angry", "Fcl_EYE_Sorrow",
		"Fcl_BRW_Joy", "Fcl_BRW_Surprised", "Fcl_BRW_Angry", "Fcl_BRW_Sorrow", "Fcl_BRW_Fun",
		"Fcl_MTH_Up", "Fcl_MTH_Down", "Fcl_MTH_Fun", "Fcl_MTH_Surprised"
	]:
		_set_raw_blend_weight(bs_name, 0.0)
	_set_emotion(_current_emotion)


func _update_motion_clip(delta: float) -> bool:
	if not _motion_active and _motion_blend <= 0.005:
		return false
	if _motion_frames.is_empty() or _skeleton == null or _vrm_instance == null:
		_stop_motion_clip()
		return false

	var dur := float(_motion_frames.size()) / _motion_fps
	if _motion_active:
		_motion_time += delta
		_motion_blend = minf(1.0, _motion_blend + delta / 0.45)
		if _motion_time >= dur:
			_motion_active = false
	else:
		_motion_blend = maxf(0.0, _motion_blend - delta / 0.75)
		if _motion_blend <= 0.001:
			_stop_motion_clip()
			if state == AvatarState.DOCKED:
				Engine.max_fps = docked_fps
			elif state == AvatarState.FULL:
				Engine.max_fps = idle_fps
			_refresh_silhouette_deferred()
			return false

	var smooth_w := 0.5 - 0.5 * cos(PI * clampf(_motion_blend, 0.0, 1.0))
	var clamped_t := clampf(_motion_time, 0.0, maxf(dur - 0.001, 0.0))
	var f_float := clamped_t * _motion_fps
	var f0 := mini(int(floorf(f_float)), _motion_frames.size() - 1)
	var f1 := mini(f0 + 1, _motion_frames.size() - 1)
	var alpha := f_float - floorf(f_float)
	var kf0: Dictionary = _motion_frames[f0]
	var kf1: Dictionary = _motion_frames[f1]

	var damp := 1.0 - exp(-18.0 * delta)
	if _motion_active:
		var cp0: Array = kf0.get("p", kf0.get("cum_pos", [0.0, 0.0, 0.0]))
		var cp1: Array = kf1.get("p", kf1.get("cum_pos", [0.0, 0.0, 0.0]))
		var x_lim := 0.10 if state == AvatarState.DOCKED else 0.22
		var z_lim := 0.08 if state == AvatarState.DOCKED else 0.14
		var target_pos := Vector3(
			clampf(-lerpf(float(cp0[0]), float(cp1[0]), alpha), -x_lim, x_lim),
			lerpf(float(cp0[1]), float(cp1[1]), alpha),
			clampf(-lerpf(float(cp0[2]), float(cp1[2]), alpha), -z_lim, z_lim)
		)
		var y0 := float(kf0.get("y", kf0.get("cum_yaw_rad", 0.0)))
		var y1 := float(kf1.get("y", kf1.get("cum_yaw_rad", 0.0)))
		var target_yaw := PI + lerpf(y0, y1, alpha)
		_motion_root_pos = _motion_root_pos.lerp(target_pos, damp)
		_motion_root_yaw = lerp_angle(_motion_root_yaw, target_yaw, damp)
	_vrm_instance.position = _motion_root_pos * smooth_w
	_vrm_instance.rotation.y = lerp_angle(PI, _motion_root_yaw, smooth_w)

	if kf0.has("b") and not _motion_bone_names.is_empty():
		var b0: Array = kf0["b"]
		var b1: Array = kf1.get("b", b0)
		var bn_cnt := mini(_motion_bone_names.size(), int(b0.size() / 4))
		for j in range(bn_cnt):
			var bname := str(_motion_bone_names[j])
			var off := j * 4
			var q0 := Quaternion(float(b0[off]), float(b0[off + 1]), float(b0[off + 2]), float(b0[off + 3])).normalized()
			var q1 := Quaternion(float(b1[off]), float(b1[off + 1]), float(b1[off + 2]), float(b1[off + 3])).normalized()
			var prev: Quaternion = _motion_smooth_bones.get(bname, q0)
			var sm := prev.slerp(q0.slerp(q1, alpha), damp)
			_motion_smooth_bones[bname] = sm
			_blend_bone_skel_rotation(bname, sm, smooth_w)
	else:
		var bones0: Dictionary = kf0.get("bones", {})
		var bones1: Dictionary = kf1.get("bones", {})
		for bname in bones0.keys():
			var a0: Array = bones0[bname]
			var a1: Array = bones1.get(bname, a0)
			var q0 := Quaternion(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3])).normalized()
			var q1 := Quaternion(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])).normalized()
			var prev: Quaternion = _motion_smooth_bones.get(bname, q0)
			var sm := prev.slerp(q0.slerp(q1, alpha), damp)
			_motion_smooth_bones[bname] = sm
			_blend_bone_skel_rotation(bname, sm, smooth_w)

	_ground_feet_to_floor(smooth_w)

	if kf0.has("f") and not _motion_face_names.is_empty():
		var f_arr0: Array = kf0["f"]
		var f_arr1: Array = kf1.get("f", f_arr0)
		var fn_cnt := mini(_motion_face_names.size(), f_arr0.size())
		for j in range(fn_cnt):
			var bs_name := str(_motion_face_names[j])
			var w := lerpf(float(f_arr0[j]), float(f_arr1[j]), alpha) * smooth_w
			if bs_name == "Fcl_MTH_Surprised" and state == AvatarState.SPEAKING:
				w *= 0.25
			_set_raw_blend_weight(bs_name, w)
	else:
		var fb0: Dictionary = kf0.get("face_bs", {})
		var fb1: Dictionary = kf1.get("face_bs", fb0)
		for bs_name in fb0.keys():
			var w := lerpf(float(fb0[bs_name]), float(fb1.get(bs_name, fb0[bs_name])), alpha) * smooth_w
			if bs_name == "Fcl_MTH_Surprised" and state == AvatarState.SPEAKING:
				w *= 0.25
			_set_raw_blend_weight(bs_name, w)

	var gz0: Array = kf0.get("g", kf0.get("gaze", [0.0, 0.0]))
	var gz1: Array = kf1.get("g", kf1.get("gaze", gz0))
	var q_eye := Quaternion.from_euler(Vector3(
		lerpf(float(gz0[1]), float(gz1[1]), alpha),
		lerpf(float(gz0[0]), float(gz1[0]), alpha),
		0.0
	))
	_blend_bone_skel_rotation("LeftEye", q_eye, smooth_w)
	_blend_bone_skel_rotation("RightEye", q_eye, smooth_w)
	return true


func _update_idle_animation(delta: float) -> void:
	if state == AvatarState.SLEEP:
		return

	_breath_time += delta
	if _skeleton != null:
		avatar_pivot.position.y = 0.0
		_apply_natural_pose(_breath_time, state == AvatarState.SPEAKING)
		_update_motion_clip(delta)
		_resolve_arm_keytar_collisions()
		if _cloth_xpbd != null:
			_cloth_xpbd.step(delta, _keytar_mode, _keytar_snug_z, _using_forma_keytar)
		if _skirt_xpbd != null:
			_skirt_xpbd.step(delta, _keytar_mode, _keytar_snug_z, _using_forma_keytar)
	else:
		avatar_pivot.position.y = sin(_breath_time * 1.8) * 0.012

	if _is_blinking:
		_blink_progress += delta * 9.0
		var blink_val := sin(minf(_blink_progress, PI))
		_apply_blink(blink_val)
		if _blink_progress >= PI:
			_is_blinking = false
			_apply_blink(0.0)
			_blink_cooldown = randf_range(2.2, 5.2)
	else:
		_blink_cooldown -= delta
		if _blink_cooldown <= 0.0:
			_is_blinking = true
			_blink_progress = 0.0


func _apply_blink(weight: float) -> void:
	_set_blend_weight("blink", weight)
	for eye in _placeholder_eyes:
		if is_instance_valid(eye):
			eye.scale.y = lerpf(1.0, 0.1, clampf(weight, 0.0, 1.0))


func _update_speaking_state(delta: float) -> void:
	if state != AvatarState.SPEAKING:
		_mouth_aa = lerpf(_mouth_aa, 0.0, minf(delta * 12.0, 1.0))
		_mouth_ih = lerpf(_mouth_ih, 0.0, minf(delta * 12.0, 1.0))
		_mouth_ou = lerpf(_mouth_ou, 0.0, minf(delta * 12.0, 1.0))
		_mouth_ee = lerpf(_mouth_ee, 0.0, minf(delta * 12.0, 1.0))
		_mouth_oh = lerpf(_mouth_oh, 0.0, minf(delta * 12.0, 1.0))
		_apply_mouth()
		return

	var speaking_active := false
	if audio_player.playing and _spectrum != null:
		speaking_active = true
		var low := _spectrum.get_magnitude_for_frequency_range(200.0, 550.0).length()
		var low_mid := _spectrum.get_magnitude_for_frequency_range(550.0, 950.0).length()
		var mid := _spectrum.get_magnitude_for_frequency_range(950.0, 1600.0).length()
		var high_mid := _spectrum.get_magnitude_for_frequency_range(1600.0, 2600.0).length()
		var high := _spectrum.get_magnitude_for_frequency_range(2600.0, 4000.0).length()
		var k := minf(delta * 18.0, 1.0)
		_mouth_ou = lerpf(_mouth_ou, clampf(low * 13.0, 0.0, 1.0), k)
		_mouth_oh = lerpf(_mouth_oh, clampf(low_mid * 15.0, 0.0, 1.0), k)
		_mouth_aa = lerpf(_mouth_aa, clampf(mid * 18.0, 0.0, 1.0), k)
		_mouth_ee = lerpf(_mouth_ee, clampf(high_mid * 19.0, 0.0, 1.0), k)
		_mouth_ih = lerpf(_mouth_ih, clampf(high * 22.0, 0.0, 1.0), k)
	elif _synthetic_speak_timer > 0.0:
		speaking_active = true
		_synthetic_speak_timer -= delta
		var wave := absf(sin(_breath_time * 14.0))
		_mouth_aa = wave * 0.70
		_mouth_oh = wave * 0.30
		_mouth_ou = (1.0 - wave) * 0.35
		_mouth_ee = (1.0 - wave) * 0.25
		_mouth_ih = wave * 0.20

	_apply_mouth()

	if not speaking_active:
		if _post_speak_timer < 0.0:
			_post_speak_timer = post_speak_hold_sec
		else:
			_post_speak_timer -= delta
			if _post_speak_timer <= 0.0:
				_post_speak_timer = -1.0
				_set_emotion("neutral")
				_hide_subtitle()
				_apply_state(AvatarState.DOCKED if workspace_busy else AvatarState.FULL)


func _apply_mouth() -> void:
	_set_blend_weight("aa", _mouth_aa)
	_set_blend_weight("ih", _mouth_ih)
	_set_blend_weight("ou", _mouth_ou)
	_set_blend_weight("ee", _mouth_ee)
	_set_blend_weight("oh", _mouth_oh)
	if is_instance_valid(_placeholder_mouth):
		var open_amount := clampf(_mouth_aa + _mouth_oh * 0.7 + _mouth_ou * 0.6, 0.0, 1.0)
		_placeholder_mouth.scale.y = 1.0 + open_amount * 2.8


func _apply_state(next_state: AvatarState, immediate: bool = false) -> void:
	state = next_state
	var target_x := 0.0
	match state:
		AvatarState.FULL:
			avatar_pivot.visible = true
			Engine.max_fps = maxi(idle_fps, 30) if (_motion_active or _motion_blend > 0.005) else idle_fps
			target_x = 0.0
			if _chat_bar != null:
				_chat_bar.visible = true
		AvatarState.DOCKED:
			avatar_pivot.visible = true
			Engine.max_fps = maxi(docked_fps, 30) if (_motion_active or _motion_blend > 0.005) else docked_fps
			target_x = dock_offset_x
			_hide_subtitle()
			if _chat_bar != null:
				_chat_bar.visible = false
		AvatarState.SPEAKING:
			avatar_pivot.visible = true
			Engine.max_fps = speaking_fps
			target_x = 0.0
			if _chat_bar != null:
				_chat_bar.visible = true
		AvatarState.SLEEP:
			_stop_motion_clip()
			avatar_pivot.visible = false
			Engine.max_fps = sleep_fps
			target_x = dock_offset_x
			_hide_subtitle()
			if _chat_bar != null:
				_chat_bar.visible = false

	if immediate:
		avatar_pivot.position.x = target_x
		_update_mouse_passthrough()
		_refresh_silhouette_deferred()
	else:
		if _slide_tween != null and _slide_tween.is_valid():
			_slide_tween.kill()
		_slide_tween = create_tween().set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_OUT)
		_slide_tween.tween_property(avatar_pivot, "position:x", target_x, slide_duration)
		_slide_tween.finished.connect(_refresh_silhouette_deferred)
		_update_mouse_passthrough()


func _refresh_silhouette_deferred() -> void:
	if DisplayServer.get_name() == "headless":
		return
	await get_tree().process_frame
	await get_tree().process_frame
	if is_inside_tree():
		_update_mouse_passthrough()


func _build_alpha_silhouette_polygon(sz: Vector2, include_bottom_bar: bool = false) -> PackedVector2Array:
	var vp := get_viewport()
	if vp == null or vp.get_texture() == null:
		return PackedVector2Array()
	var img := vp.get_texture().get_image()
	if img == null or img.is_empty():
		return PackedVector2Array()

	var iw := img.get_width()
	var ih := img.get_height()
	if iw <= 0 or ih <= 0:
		return PackedVector2Array()

	var sx := sz.x / float(iw)
	var sy := sz.y / float(ih)
	var step := 8
	var pad := 6.0
	var left_pts: Array[Vector2] = []
	var right_pts: Array[Vector2] = []

	for y in range(0, ih, step):
		var min_x := -1
		var max_x := -1
		for x in range(0, iw, 4):
			if img.get_pixel(x, y).a > 0.12:
				if min_x < 0:
					min_x = x
				max_x = x
		var vy := float(y) * sy
		var in_bar := include_bottom_bar and vy >= sz.y - 56.0
		if min_x >= 0 or in_bar:
			var lx := maxf(0.0, float(min_x) * sx - pad) if min_x >= 0 else 8.0
			var rx := minf(sz.x, float(max_x) * sx + pad) if min_x >= 0 else (sz.x - 8.0)
			if in_bar:
				lx = minf(lx, 8.0)
				rx = maxf(rx, sz.x - 8.0)
			left_pts.append(Vector2(lx, vy))
			right_pts.append(Vector2(rx, vy))

	if right_pts.size() < 2:
		return PackedVector2Array()

	var poly := PackedVector2Array()
	for pt in right_pts:
		poly.append(pt)
	for i in range(left_pts.size() - 1, -1, -1):
		poly.append(left_pts[i])
	return poly


func _build_alpha_input_rects(sz: Vector2, include_chat_bar: bool) -> Array:
	var rects: Array = []
	var vp := get_viewport()
	if vp != null and vp.get_texture() != null:
		var img := vp.get_texture().get_image()
		if img != null and not img.is_empty():
			var iw := img.get_width()
			var ih := img.get_height()
			if iw > 0 and ih > 0:
				var sx := sz.x / float(iw)
				var sy := sz.y / float(ih)
				var step := 8
				var pad := 3
				var row_h := maxi(1, int(ceil(float(step) * sy)))
				for y in range(0, ih, step):
					var min_x := -1
					var max_x := -1
					for x in range(0, iw, 2):
						if img.get_pixel(x, y).a > 0.12:
							if min_x < 0:
								min_x = x
							max_x = x
					if min_x >= 0:
						var rx := maxi(0, int(floor(float(min_x) * sx)) - pad)
						var rx2 := mini(int(sz.x), int(ceil(float(max_x) * sx)) + pad)
						var ry := maxi(0, int(floor(float(y) * sy)))
						var rw := rx2 - rx
						if rw > 0:
							if not rects.is_empty():
								var prev: Array = rects[rects.size() - 1]
								if prev[1] + prev[3] >= ry - 1 and abs(prev[0] - rx) <= 6 and abs((prev[0] + prev[2]) - rx2) <= 6:
									var merged_x := mini(prev[0], rx)
									var merged_x2 := maxi(prev[0] + prev[2], rx2)
									prev[0] = merged_x
									prev[2] = merged_x2 - merged_x
									prev[3] = (ry + row_h) - prev[1]
									continue
							rects.append([rx, ry, rw, row_h])

	if include_chat_bar:
		rects.append([10, int(sz.y - 50.0), int(sz.x - 20.0), 42])
	return rects


func _write_input_region_rects(rects: Array) -> void:
	var region_file := OS.get_environment("IROHA_INPUT_REGION_FILE").strip_edges()
	if region_file.is_empty():
		return
	var tmp_file := region_file + ".tmp"
	var f := FileAccess.open(tmp_file, FileAccess.WRITE)
	if f != null:
		f.store_string(JSON.stringify(rects))
		f.close()
		DirAccess.rename_absolute(tmp_file, region_file)


func _update_mouse_passthrough() -> void:
	if DisplayServer.get_name() == "headless":
		return
	var sz := Vector2(get_viewport().get_visible_rect().size)
	if sz.x <= 0.0 or sz.y <= 0.0:
		sz = Vector2(440.0, 580.0)

	var poly := PackedVector2Array()
	var region_rects: Array = []
	match state:
		AvatarState.FULL, AvatarState.SPEAKING:
			var show_bar := _chat_bar != null and _chat_bar.visible
			poly = _build_alpha_silhouette_polygon(sz, show_bar)
			region_rects = _build_alpha_input_rects(sz, show_bar)
			if poly.is_empty():
				poly = PackedVector2Array([
					Vector2(sz.x * 0.24, sz.y * 0.14),
					Vector2(sz.x * 0.76, sz.y * 0.14),
					Vector2(sz.x * 0.76, sz.y * 0.96),
					Vector2(sz.x * 0.24, sz.y * 0.96),
				])
		AvatarState.DOCKED:
			# Only her visible peeking body on the right edge captures clicks.
			region_rects = _build_alpha_input_rects(sz, false)
			poly = PackedVector2Array([
				Vector2(sz.x - 140.0, sz.y * 0.10),
				Vector2(sz.x, sz.y * 0.10),
				Vector2(sz.x, sz.y),
				Vector2(sz.x - 140.0, sz.y),
			])
		AvatarState.SLEEP:
			region_rects = []
			poly = PackedVector2Array([
				Vector2(sz.x - 1.0, sz.y - 1.0),
				Vector2(sz.x, sz.y - 1.0),
				Vector2(sz.x, sz.y),
				Vector2(sz.x - 1.0, sz.y),
			])
	DisplayServer.window_set_mouse_passthrough(poly)
	_write_input_region_rects(region_rects)


func _is_over_chat_bar(pos: Vector2) -> bool:
	return _chat_bar != null and _chat_bar.visible and _chat_bar.get_global_rect().has_point(pos)


func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		if _is_over_chat_bar(event.position):
			_drag_pressing = false
			_drag_started = false
			return
		if event.pressed:
			_drag_pressing = true
			_drag_started = false
			_drag_press_pos = event.position
		else:
			var was_drag := _drag_started
			_drag_pressing = false
			_drag_started = false
			if not was_drag:
				if state == AvatarState.DOCKED:
					_apply_state(AvatarState.FULL)
				elif state == AvatarState.FULL and workspace_busy:
					_apply_state(AvatarState.DOCKED)
	elif event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_G:
		if _chat_input == null or not _chat_input.has_focus():
			var next_mode := "back" if _keytar_mode == "front" else ("hidden" if _keytar_mode == "back" else "front")
			set_keytar_mode(next_mode)
			print("[IrohaDesk] Keytar mode -> ", _keytar_mode)
	elif event is InputEventMouseMotion and _drag_pressing and not _drag_started:
		if (state == AvatarState.FULL or state == AvatarState.SPEAKING) and event.position.distance_to(_drag_press_pos) > 6.0:
			_drag_started = true
			DisplayServer.window_start_drag()
