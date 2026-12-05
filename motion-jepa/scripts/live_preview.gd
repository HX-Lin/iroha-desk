extends SceneTree

const ClothXPBDScript := preload("res://scripts/ClothXPBD.gd")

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
var _g_was_pressed: bool = false
var _max_cloth_arm_pen: float = 0.0
var _max_cloth_torso_pen: float = 0.0
var _max_cloth_keytar_pen: float = 0.0
var _max_cloth_edge_keytar_pen: float = 0.0
var _max_skirt_leg_pen: float = 0.0
var _mean_drape_sum: float = 0.0
var _max_drape_peak: float = 0.0
var _max_stretch_err: float = 0.0
var _soft_samples: int = 0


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
	env.glow_enabled = true
	env.glow_intensity = 0.32
	env.glow_bloom = 0.06
	env.glow_hdr_threshold = 1.05

	var we := WorldEnvironment.new()
	we.environment = env
	root.add_child(we)

	var light := DirectionalLight3D.new()
	light.transform = Transform3D(Basis.from_euler(Vector3(deg_to_rad(-30.0), deg_to_rad(30.0), 0.0)), Vector3(1.5, 2.4, 2.0))
	light.light_energy = 0.65
	root.add_child(light)

	var rim := DirectionalLight3D.new()
	rim.transform = Transform3D(Basis.from_euler(Vector3(deg_to_rad(-30.0), deg_to_rad(-150.0), 0.0)), Vector3(-1.5, 2.0, -2.0))
	rim.light_color = Color(0.76, 0.90, 1.0, 1.0)
	rim.light_energy = 0.30
	root.add_child(rim)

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

	var vrm_path := "res://assets/models/iroha_softcloth.vrm"
	if not ResourceLoader.exists(vrm_path):
		vrm_path = "res://assets/models/iroha.vrm"
	var packed := ResourceLoader.load(vrm_path) as PackedScene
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
	var sleeve_mesh_inst: MeshInstance3D = null
	var skirt_mesh_inst: MeshInstance3D = null
	var stack: Array[Node] = [root_node]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n is Skeleton3D:
			_skeleton = n as Skeleton3D
		elif n is MeshInstance3D and n.mesh != null:
			var mi := n as MeshInstance3D
			var nm := mi.name.to_lower()
			if nm.contains("irohawidesleeves"):
				sleeve_mesh_inst = mi
			elif nm.contains("irohasoftskirt"):
				skirt_mesh_inst = mi
			elif mi.visible and (nm.contains("tripo") or nm.contains("guitar") or nm.contains("keytar")):
				_keytar_mesh = mi
				_has_keytar_prop = true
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
	if sleeve_mesh_inst != null:
		var xpbd = ClothXPBDScript.new()
		if xpbd.setup(_skeleton, sleeve_mesh_inst, _bone_idx, _bone_global_rest_basis, "sleeves"):
			_cloth_xpbd = xpbd
	if skirt_mesh_inst != null:
		var sxpbd = ClothXPBDScript.new()
		if sxpbd.setup(_skeleton, skirt_mesh_inst, _bone_idx, _bone_global_rest_basis, "skirt"):
			_skirt_xpbd = sxpbd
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
		if has_forma_acc:
			var acc_scene := ResourceLoader.load("res://assets/models/iroha_accessories_forma.glb") as PackedScene
			if acc_scene != null:
				_keytar_attach.add_child(acc_scene.instantiate() as Node3D)
		if not _using_forma_keytar and _keytar_mesh != null and _keytar_mesh.skin == null:
			_keytar_snug_z = 0.032
			if _keytar_mesh.get_parent() != null:
				_keytar_mesh.get_parent().remove_child(_keytar_mesh)
			_keytar_attach.add_child(_keytar_mesh)
			_keytar_mesh.transform = Transform3D.IDENTITY
	_patch_vrm_spring_colliders(root_node)
	_set_keytar_mode(_keytar_mode)


func _set_keytar_mode(mode: String) -> void:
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
	var keytar_shield: VRMColliderGroup = null
	_keytar_shield_colliders.clear()
	if _has_keytar_prop or _keytar_mesh != null or _keytar_node != null:
		keytar_shield = VRMColliderGroup.new()
		var kz := -0.172 if _using_forma_keytar else (-0.23 + _keytar_snug_z)
		_keytar_shield_colliders = [
			_make_vrm_collider("Spine", Vector3(-0.46 if _using_forma_keytar else -0.50, 0.12 if _using_forma_keytar else 0.14, kz), 0.046 if _using_forma_keytar else 0.058),
			_make_vrm_collider("Spine", Vector3(-0.22 if _using_forma_keytar else -0.24, 0.06, kz), 0.068 if _using_forma_keytar else 0.092),
			_make_vrm_collider("Spine", Vector3(0.03 if _using_forma_keytar else 0.02, -0.01, kz), 0.088 if _using_forma_keytar else 0.115),
			_make_vrm_collider("Spine", Vector3(0.24 if _using_forma_keytar else 0.25, -0.05 if _using_forma_keytar else -0.06, kz), 0.080 if _using_forma_keytar else 0.105),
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

	if p_k.z > (center_k.z + he.z * 0.35) and absf(p_k.x) > 0.135:
		var p_back := Vector3(p_k.x, p_k.y, center_k.z + he.z)
		var pen_back := (center_k.z + he.z) - p_k.z
		if pen_back < best_cost:
			best_cost = pen_back
			best_k = p_back
			best_pen = pen_back

	var p_front := Vector3(p_k.x, p_k.y, center_k.z - he.z)
	if (r_tilt * p_front - sh_sp).length() <= reach_lim:
		var pen_front := p_k.z - (center_k.z - he.z)
		var cost_front := pen_front * 0.85
		if cost_front < best_cost:
			best_cost = cost_front
			best_k = p_front
			best_pen = pen_front

	var p_up := Vector3(p_k.x, center_k.y + he.y, p_k.z)
	var pen_up := (center_k.y + he.y) - p_k.y
	if (r_tilt * p_up - sh_sp).length() <= reach_lim and pen_up < best_cost:
		best_cost = pen_up
		best_k = p_up
		best_pen = pen_up

	if p_k.y < center_k.y - 0.03:
		var p_down := Vector3(p_k.x, center_k.y - he.y, p_k.z)
		if (r_tilt * p_down - sh_sp).length() <= reach_lim:
			var pen_down := p_k.y - (center_k.y - he.y)
			var cost_down := pen_down * 1.05
			if cost_down < best_cost:
				best_cost = cost_down
				best_k = p_down
				best_pen = pen_down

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

	return 0.0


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
	_resolve_arm_keytar_collisions()
	if _cloth_xpbd != null:
		_cloth_xpbd.step(delta, _keytar_mode, _keytar_snug_z, _using_forma_keytar)
		var cpen: Dictionary = _cloth_xpbd.measure_max_penetration(_keytar_mode, _keytar_snug_z, _using_forma_keytar)
		_max_cloth_arm_pen = maxf(_max_cloth_arm_pen, float(cpen.get("arm", 0.0)))
		_max_cloth_torso_pen = maxf(_max_cloth_torso_pen, float(cpen.get("torso", 0.0)))
		_max_cloth_keytar_pen = maxf(_max_cloth_keytar_pen, float(cpen.get("keytar", 0.0)))
		_max_cloth_edge_keytar_pen = maxf(_max_cloth_edge_keytar_pen, float(cpen.get("edge_keytar", 0.0)))
		var soft: Dictionary = _cloth_xpbd.measure_softness()
		_mean_drape_sum += float(soft.get("mean_drape", 0.0))
		_max_drape_peak = maxf(_max_drape_peak, float(soft.get("max_drape", 0.0)))
		_max_stretch_err = maxf(_max_stretch_err, float(soft.get("stretch_err", 0.0)))
		_soft_samples += 1
	if _skirt_xpbd != null:
		_skirt_xpbd.step(delta, _keytar_mode, _keytar_snug_z, _using_forma_keytar)
		var spen: Dictionary = _skirt_xpbd.measure_max_penetration(_keytar_mode, _keytar_snug_z, _using_forma_keytar)
		_max_skirt_leg_pen = maxf(_max_skirt_leg_pen, float(spen.get("leg", 0.0)))
	_ground_feet_to_floor()
	_update_face_and_gaze(intent_name, kf0, kf1, alpha, yaw, yaw_future, delta, damp)

	if _hud_label != null:
		_hud_label.text = "[1-4] Switch Intent  |  [Space] Pause  |  [R] Reset  |  [Esc] Quit\nIntent (%d/%d): %s  —  %s  (Frame %d/%d)" % [
			_seq_idx + 1, _sequences.size(), intent_name, str(seq.get("caption", "")), f0 + 1, frames.size()
		]


func _process(delta: float) -> bool:
	_frame_count += 1
	if _quit_frames > 0 and _frame_count >= _quit_frames:
		print("Live Cloth pen: arm=%.4f, torso=%.4f, keytar=%.4f, edge_keytar=%.4f, skirt_leg=%.4f" % [_max_cloth_arm_pen, _max_cloth_torso_pen, _max_cloth_keytar_pen, _max_cloth_edge_keytar_pen, _max_skirt_leg_pen])
		if _soft_samples > 0:
			print("Live Cloth softness: mean_drape=%.4f, max_drape=%.4f, stretch_err=%.4f" % [_mean_drape_sum / float(_soft_samples), _max_drape_peak, _max_stretch_err])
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
	var g_now := Input.is_key_pressed(KEY_G)
	if g_now and not _g_was_pressed:
		var next_m := "back" if _keytar_mode == "front" else ("hidden" if _keytar_mode == "back" else "front")
		_set_keytar_mode(next_m)
	_g_was_pressed = g_now

	if not _paused:
		_time += delta
	_apply_interpolated_frame(_time, delta)
	return false