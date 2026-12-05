extends SceneTree

var _sequences: Array = []
var _seq_idx: int = 0
var _fps: float = 30.0
var _time: float = 0.0
var _paused: bool = false
var _frame_count: int = 0
var _quit_frames: int = 0

var _vrm_root: Node3D = null
var _skeleton: Skeleton3D = null
var _bone_idx: Dictionary = {}
var _bone_rest_rot: Dictionary = {}
var _bone_global_rest_basis: Dictionary = {}
var _blend_targets: Dictionary = {}
var _hud_label: Label = null

# Spring-damper state for fluid bone transitions
var _smooth_bones: Dictionary = {}
var _smooth_pos: Vector3 = Vector3.ZERO
var _smooth_yaw: float = PI
var _blink_timer: float = 2.4
var _blink_prog: float = 0.0
var _blinking: bool = false
var _prev_yaw: float = 0.0
var _rest_foot_y: float = 0.129
var _rest_toe_y: float = 0.04


func _initialize() -> void:
	var demo_path := OS.get_environment("JEPA_DEMO_JSON").strip_edges()
	if demo_path.is_empty():
		demo_path = "/tmp/jepa_live_demo.json"

	var f := FileAccess.open(demo_path, FileAccess.READ)
	if f == null:
		push_error("Missing demo JSON: " + demo_path)
		quit(1)
		return
	var parsed: Variant = JSON.parse_string(f.get_as_text())
	f.close()
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("Invalid demo JSON")
		quit(1)
		return

	_fps = float(parsed.get("fps", 30.0))
	_sequences = parsed.get("sequences", [])
	if _sequences.is_empty():
		push_error("No sequences in demo JSON")
		quit(1)
		return

	var qf_str := OS.get_environment("JEPA_PREVIEW_QUIT_FRAMES").strip_edges()
	if not qf_str.is_empty():
		_quit_frames = int(qf_str)

	var root := get_root()
	if DisplayServer.get_name() != "headless":
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_TRANSPARENT, false)
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_BORDERLESS, false)
		DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_ALWAYS_ON_TOP, false)
		DisplayServer.window_set_size(Vector2i(640, 720))
		DisplayServer.window_set_title("Iroha Motion-JEPA 3D Preview")

	root.transparent_bg = false

	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.09, 0.12, 0.17, 1.0)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.92, 0.94, 0.98, 1.0)
	env.ambient_light_energy = 0.35
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 0.95

	var we := WorldEnvironment.new()
	we.environment = env
	root.add_child(we)

	var light := DirectionalLight3D.new()
	light.transform = Transform3D(Basis.from_euler(Vector3(deg_to_rad(-30.0), deg_to_rad(30.0), 0.0)), Vector3(1.5, 2.4, 2.0))
	light.light_energy = 0.65
	root.add_child(light)

	var floor_mesh := PlaneMesh.new()
	floor_mesh.size = Vector2(4.0, 4.0)
	var floor_mat := StandardMaterial3D.new()
	floor_mat.albedo_color = Color(0.14, 0.18, 0.25, 1.0)
	floor_mat.roughness = 0.85
	var floor_node := MeshInstance3D.new()
	floor_node.mesh = floor_mesh
	floor_node.material_override = floor_mat
	root.add_child(floor_node)

	var cam := Camera3D.new()
	cam.position = Vector3(0.0, 0.95, 3.3)
	cam.fov = 34.0
	cam.current = true
	root.add_child(cam)

	var packed := ResourceLoader.load("res://assets/models/iroha.vrm") as PackedScene
	_vrm_root = packed.instantiate() as Node3D
	_vrm_root.rotation_degrees.y = 180.0
	root.add_child(_vrm_root)
	_init_skeleton_and_face(_vrm_root)

	var layer := CanvasLayer.new()
	root.add_child(layer)
	_hud_label = Label.new()
	_hud_label.position = Vector2(14, 12)
	_hud_label.add_theme_font_size_override("font_size", 15)
	_hud_label.add_theme_color_override("font_color", Color(0.95, 0.98, 1.0, 1.0))
	layer.add_child(_hud_label)

	_apply_interpolated_frame(0.0, 1.0)


func _init_skeleton_and_face(root_node: Node) -> void:
	var stack: Array[Node] = [root_node]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n is Skeleton3D:
			_skeleton = n as Skeleton3D
		elif n is MeshInstance3D and n.mesh != null:
			var mi := n as MeshInstance3D
			for idx in range(mi.get_blend_shape_count()):
				var bname := str(mi.mesh.get_blend_shape_name(idx))
				if not _blend_targets.has(bname):
					_blend_targets[bname] = []
				_blend_targets[bname].append({"mesh": mi, "idx": idx})
		for c in n.get_children():
			stack.append(c)

	if _skeleton == null:
		return
	for i in range(_skeleton.get_bone_count()):
		var bname := _skeleton.get_bone_name(i)
		_bone_idx[bname] = i
		_bone_rest_rot[i] = _skeleton.get_bone_rest(i).basis.get_rotation_quaternion()
		_bone_global_rest_basis[i] = _skeleton.get_bone_global_rest(i).basis.orthonormalized()

	if _bone_idx.has("LeftFoot") and _bone_idx.has("RightFoot"):
		var lf_r := _skeleton.get_bone_global_rest(_bone_idx["LeftFoot"]).origin.y
		var rf_r := _skeleton.get_bone_global_rest(_bone_idx["RightFoot"]).origin.y
		_rest_foot_y = minf(lf_r, rf_r)
	if _bone_idx.has("LeftToes") and _bone_idx.has("RightToes"):
		var lt_r := _skeleton.get_bone_global_rest(_bone_idx["LeftToes"]).origin.y
		var rt_r := _skeleton.get_bone_global_rest(_bone_idx["RightToes"]).origin.y
		_rest_toe_y = minf(lt_r, rt_r)
	_patch_vrm_spring_colliders(root_node)


func _make_vrm_collider(bone_name: String, offset: Vector3, radius: float, is_capsule: bool = false, tail: Vector3 = Vector3.ZERO) -> VRMCollider:
	var c := VRMCollider.new()
	c.bone = bone_name
	c.offset = offset
	c.radius = radius
	c.is_capsule = is_capsule
	c.tail = tail
	return c


func _patch_vrm_spring_colliders(root_node: Node) -> void:
	var ctrl: VRMSpringBoneController = null
	var stack: Array[Node] = [root_node]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n is VRMSpringBoneController:
			ctrl = n as VRMSpringBoneController
			break
		for c in n.get_children():
			stack.append(c)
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
	for sb in ctrl.spring_bones:
		var cg_list: Array[VRMColliderGroup] = sb.collider_groups.duplicate()
		if not cg_list.has(torso_shield):
			cg_list.append(torso_shield)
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


func _ground_feet_to_floor() -> void:
	if _skeleton == null or _vrm_root == null or not _skeleton.is_inside_tree():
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
	_vrm_root.position.y += dy


func _set_bs(bname: String, weight: float) -> void:
	if not _blend_targets.has(bname):
		return
	var w := clampf(weight, 0.0, 1.0)
	for entry in _blend_targets[bname]:
		var mi: MeshInstance3D = entry["mesh"]
		if is_instance_valid(mi):
			mi.set_blend_shape_value(entry["idx"], w)


func _set_skel_rot(bname: String, q_vrm: Quaternion, damp: float) -> void:
	if not _bone_idx.has(bname) or _skeleton == null:
		return
	var prev: Quaternion = _smooth_bones.get(bname, q_vrm)
	var smoothed := prev.slerp(q_vrm, damp)
	_smooth_bones[bname] = smoothed
	var idx: int = _bone_idx[bname]
	var rest_q: Quaternion = _bone_rest_rot[idx]
	var bg: Basis = _bone_global_rest_basis[idx]
	var local_delta: Quaternion = (bg.inverse() * Basis(smoothed) * bg).get_rotation_quaternion()
	_skeleton.set_bone_pose_rotation(idx, (rest_q * local_delta).normalized())


func _apply_finger_curl(intent_name: String, damp: float) -> void:
	var curl_deg := 10.0 if intent_name == "wave" else 22.0
	for side in ["Left", "Right"]:
		var sign_z := 1.0 if side == "Left" else -1.0
		var s_curl := (8.0 if (intent_name == "wave" and side == "Right") else curl_deg)
		for finger in ["Index", "Middle", "Ring", "Little"]:
			var f_scale := 0.85 if finger == "Index" else (1.15 if finger == "Little" else 1.0)
			for seg in ["Proximal", "Intermediate", "Distal"]:
				var q := Quaternion(Vector3.BACK, deg_to_rad(sign_z * s_curl * f_scale))
				_set_skel_rot(side + finger + seg, q, damp)
		_set_skel_rot(side + "ThumbProximal", Quaternion(Vector3.UP, deg_to_rad(-sign_z * 14.0)), damp)
		_set_skel_rot(side + "ThumbDistal", Quaternion(Vector3.UP, deg_to_rad(-sign_z * 12.0)), damp)


func _update_face_and_gaze(
	intent_name: String,
	kf0: Dictionary,
	kf1: Dictionary,
	alpha: float,
	yaw_now: float,
	yaw_future: float,
	delta: float,
	damp: float
) -> void:
	# 1. Gaze: combine neural BEAT2 eye gaze + Eye-Lead-Head lookahead + subtle saccade
	var gz0: Array = kf0.get("gaze", [0.0, 0.0])
	var gz1: Array = kf1.get("gaze", gz0)
	var neural_yaw := lerpf(float(gz0[0]), float(gz1[0]), alpha)
	var neural_pitch := lerpf(float(gz0[1]), float(gz1[1]), alpha)
	var lead_yaw := clampf((yaw_future - yaw_now) * 1.4, -0.25, 0.25)
	var saccade_x := sin(_time * 2.7) * 0.02 + sin(_time * 6.3) * 0.008
	var saccade_y := cos(_time * 1.9) * 0.015
	var q_eye := Quaternion.from_euler(Vector3(neural_pitch + saccade_y, neural_yaw + lead_yaw + saccade_x, 0.0))
	_set_skel_rot("LeftEye", q_eye, damp)
	_set_skel_rot("RightEye", q_eye, damp)

	# 2. Natural blink fallback if neural blink stays < 0.05 for > 4s
	var turn_rate := absf(yaw_now - _prev_yaw) / maxf(delta, 0.001)
	_prev_yaw = yaw_now
	if not _blinking and turn_rate > 1.8:
		_blinking = true
		_blink_prog = 0.0
	if _blinking:
		_blink_prog += delta * 9.5
		if _blink_prog >= PI:
			_blinking = false
			_blink_timer = randf_range(3.5, 5.2)
	else:
		_blink_timer -= delta
		if _blink_timer <= 0.0:
			_blinking = true
			_blink_prog = 0.0
	var fallback_blink := sin(minf(_blink_prog, PI)) if _blinking else 0.0

	# 3. Neural BEAT2 FLAME -> VRoid facial blendshapes
	var fb0: Dictionary = kf0.get("face_bs", {})
	var fb1: Dictionary = kf1.get("face_bs", fb0)
	if not fb0.is_empty():
		for bs_name in fb0.keys():
			var w := lerpf(float(fb0[bs_name]), float(fb1.get(bs_name, fb0[bs_name])), alpha)
			if bs_name == "Fcl_EYE_Close_L" or bs_name == "Fcl_EYE_Close_R":
				w = maxf(w, fallback_blink)
			_set_bs(bs_name, w)
	else:
		_set_bs("Fcl_EYE_Close", fallback_blink)
		_set_bs("Fcl_BRW_Fun", 0.30)
		_set_bs("Fcl_MTH_Up", 0.35 if intent_name != "wave" else 0.65)


func _apply_interpolated_frame(t: float, delta: float) -> void:
	var seq: Dictionary = _sequences[_seq_idx]
	var frames: Array = seq.get("frames", [])
	if frames.is_empty() or _skeleton == null or _vrm_root == null:
		return

	var intent_name := str(seq.get("name", ""))
	var total_dur := float(frames.size()) / _fps
	var wrapped := fposmod(t, maxf(total_dur, 0.01))
	var f_float := wrapped * _fps
	var f0 := mini(int(floorf(f_float)), frames.size() - 1)
	var f1 := (f0 + 1) % frames.size()
	var f_look := mini(f0 + 5, frames.size() - 1)
	var alpha: float = f_float - floorf(f_float)
	if f1 == 0:
		alpha = 0.0

	var damp := 1.0 if delta >= 0.5 else (1.0 - exp(-18.0 * delta))

	var kf0: Dictionary = frames[f0]
	var kf1: Dictionary = frames[f1]
	var kflook: Dictionary = frames[f_look]

	var cp0: Array = kf0.get("cum_pos", [0.0, 0.0, 0.0])
	var cp1: Array = kf1.get("cum_pos", [0.0, 0.0, 0.0])
	var target_pos := Vector3(
		-lerpf(float(cp0[0]), float(cp1[0]), alpha),
		lerpf(float(cp0[1]), float(cp1[1]), alpha),
		-lerpf(float(cp0[2]), float(cp1[2]), alpha)
	)
	var yaw := lerpf(float(kf0.get("cum_yaw_rad", 0.0)), float(kf1.get("cum_yaw_rad", 0.0)), alpha)
	var yaw_future := float(kflook.get("cum_yaw_rad", yaw))

	_smooth_pos = _smooth_pos.lerp(target_pos, damp)
	_smooth_yaw = lerp_angle(_smooth_yaw, PI + yaw, damp)
	_vrm_root.position = _smooth_pos
	_vrm_root.rotation.y = _smooth_yaw

	var bones0: Dictionary = kf0.get("bones", {})
	var bones1: Dictionary = kf1.get("bones", {})
	for bname in bones0.keys():
		var a0: Array = bones0[bname]
		var a1: Array = bones1.get(bname, a0)
		var q0 := Quaternion(float(a0[0]), float(a0[1]), float(a0[2]), float(a0[3])).normalized()
		var q1 := Quaternion(float(a1[0]), float(a1[1]), float(a1[2]), float(a1[3])).normalized()
		_set_skel_rot(bname, q0.slerp(q1, alpha), damp)

	_apply_finger_curl(intent_name, damp)
	_ground_feet_to_floor()
	_update_face_and_gaze(intent_name, kf0, kf1, alpha, yaw, yaw_future, delta, damp)

	if _hud_label != null:
		_hud_label.text = "[1-4] Switch Intent  |  [Space] Pause  |  [R] Reset  |  [Esc] Quit\nIntent (%d/%d): %s  —  %s  (Frame %d/%d)" % [
			_seq_idx + 1, _sequences.size(), intent_name, str(seq.get("caption", "")), f0 + 1, frames.size()
		]


func _process(delta: float) -> bool:
	_frame_count += 1
	if _quit_frames > 0 and _frame_count >= _quit_frames:
		quit(0)
		return true

	if Input.is_key_pressed(KEY_ESCAPE):
		quit(0)
		return true
	if Input.is_key_pressed(KEY_1) and _sequences.size() >= 1:
		_seq_idx = 0; _time = 0.0
	elif Input.is_key_pressed(KEY_2) and _sequences.size() >= 2:
		_seq_idx = 1; _time = 0.0
	elif Input.is_key_pressed(KEY_3) and _sequences.size() >= 3:
		_seq_idx = 2; _time = 0.0
	elif Input.is_key_pressed(KEY_4) and _sequences.size() >= 4:
		_seq_idx = 3; _time = 0.0
	elif Input.is_key_pressed(KEY_R):
		_time = 0.0

	if not _paused:
		_time += delta
	_apply_interpolated_frame(_time, delta)
	return false