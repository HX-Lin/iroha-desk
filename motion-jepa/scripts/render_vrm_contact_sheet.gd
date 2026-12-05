extends SceneTree

const ClothXPBDScript := preload("res://scripts/ClothXPBD.gd")
const CELL_W := 240
const CELL_H := 320
const ORDER := ["walk", "wave", "turn", "squat"]

var _data: Dictionary = {}
var _tasks: Array = []
var _task_idx: int = 0
var _wait_frames: int = 0
var _sheet: Image = null

var _vrm_root: Node3D = null
var _skeleton: Skeleton3D = null
var _bone_idx: Dictionary = {}
var _bone_rest_rot: Dictionary = {}
var _bone_global_rest_basis: Dictionary = {}
var _blend_targets: Dictionary = {}
var _rest_foot_y: float = 0.129
var _rest_toe_y: float = 0.04
var _has_keytar_prop: bool = false
var _cloth_xpbd = null
var _skirt_xpbd = null
var _cloth_time_usec: int = 0
var _cloth_frames: int = 0
var _keytar_mesh: MeshInstance3D = null
var _keytar_attach: BoneAttachment3D = null
var _keytar_mode: String = "front"
var _keytar_snug_z: float = 0.0
var _keytar_shield_colliders: Array[VRMCollider] = []
var _keytar_node: Node3D = null
var _keytar_strap_node: Node3D = null
var _using_forma_keytar: bool = false
var _max_pen_before: float = 0.0
var _max_pen_after: float = 0.0
var _max_cloth_arm_pen: float = 0.0
var _max_cloth_torso_pen: float = 0.0
var _max_cloth_keytar_pen: float = 0.0
var _max_cloth_edge_keytar_pen: float = 0.0
var _max_skirt_leg_pen: float = 0.0
var _mean_drape_sum: float = 0.0
var _max_drape_peak: float = 0.0
var _max_stretch_err: float = 0.0
var _continuous_motion: bool = false


func _initialize() -> void:
	_continuous_motion = OS.get_environment("JEPA_CONTINUOUS_MOTION").strip_edges() == "1"
	var f := FileAccess.open("/tmp/jepa_vrm_preview.json", FileAccess.READ)
	if f == null:
		push_error("Missing /tmp/jepa_vrm_preview.json")
		quit(1)
		return
	var parsed: Variant = JSON.parse_string(f.get_as_text())
	f.close()
	if typeof(parsed) != TYPE_DICTIONARY:
		push_error("Invalid JSON in /tmp/jepa_vrm_preview.json")
		quit(1)
		return
	_data = parsed

	var order: Array[String] = []
	var order_env := OS.get_environment("JEPA_SHEET_ORDER").strip_edges()
	if not order_env.is_empty():
		for item in order_env.split(",", false):
			var trimmed := item.strip_edges()
			if not trimmed.is_empty():
				order.append(trimmed)
	if order.is_empty():
		for item in ORDER:
			order.append(item)

	for row_i in range(order.size()):
		var name: String = order[row_i]
		var kfs: Array = _data.get(name, [])
		for col_i in range(mini(5, kfs.size())):
			_tasks.append({"row": row_i, "col": col_i, "intent": name, "kf": kfs[col_i]})

	_sheet = Image.create_empty(5 * CELL_W, maxi(1, order.size()) * CELL_H, false, Image.FORMAT_RGBA8)
	_sheet.fill(Color(0.08, 0.11, 0.16, 1.0))

	var root := get_root()
	root.size = Vector2i(CELL_W, CELL_H)
	root.transparent_bg = false

	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.10, 0.13, 0.18, 1.0)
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

	var km_env := OS.get_environment("JEPA_KEYTAR_MODE").strip_edges().to_lower()
	if km_env == "back" or km_env == "hidden" or km_env == "front":
		_keytar_mode = km_env

	var vrm_path := "res://assets/models/iroha_softcloth.vrm"
	if not ResourceLoader.exists(vrm_path):
		vrm_path = "res://assets/models/iroha.vrm"
	var packed := ResourceLoader.load(vrm_path) as PackedScene
	_vrm_root = packed.instantiate() as Node3D
	_vrm_root.rotation_degrees.y = 180.0
	root.add_child(_vrm_root)

	_init_skeleton_and_face(_vrm_root)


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


func _set_bs(bname: String, w: float) -> void:
	if not _blend_targets.has(bname):
		return
	for entry in _blend_targets[bname]:
		var mi: MeshInstance3D = entry["mesh"]
		if is_instance_valid(mi):
			mi.set_blend_shape_value(entry["idx"], clampf(w, 0.0, 1.0))


func _set_skel_rot(bname: String, q_vrm: Quaternion) -> void:
	if not _bone_idx.has(bname) or _skeleton == null:
		return
	var idx: int = _bone_idx[bname]
	var rest_q: Quaternion = _bone_rest_rot[idx]
	var bg: Basis = _bone_global_rest_basis[idx]
	var local_delta: Quaternion = (bg.inverse() * Basis(q_vrm) * bg).get_rotation_quaternion()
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


func _measure_arm_penetration() -> float:
	if _skeleton == null or not _bone_idx.has("Spine"):
		return 0.0
	var kt_xform := _get_keytar_spine_frame()
	var kt_inv := kt_xform.affine_inverse()
	var max_pen := 0.0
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
				max_pen = maxf(max_pen, float(res["pen"]))
	return max_pen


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

	return _measure_arm_penetration()


func _apply_keyframe(intent_name: String, kf: Dictionary) -> void:
	if _skeleton == null or _vrm_root == null:
		return
	var cp: Array = kf.get("cum_pos", [0.0, 0.0, 0.0])
	var yaw: float = float(kf.get("cum_yaw_rad", 0.0))
	_vrm_root.position = Vector3(-float(cp[0]), float(cp[1]), -float(cp[2]))
	_vrm_root.rotation.y = PI + yaw

	var bones: Dictionary = kf.get("bones", {})
	for bname in bones.keys():
		var qarr: Array = bones[bname]
		var q_vrm := Quaternion(float(qarr[0]), float(qarr[1]), float(qarr[2]), float(qarr[3])).normalized()
		_set_skel_rot(bname, q_vrm)

	var curl_deg := 10.0 if intent_name == "wave" else 22.0
	for side in ["Left", "Right"]:
		var sign_z := 1.0 if side == "Left" else -1.0
		var s_curl := (8.0 if (intent_name == "wave" and side == "Right") else curl_deg)
		for finger in ["Index", "Middle", "Ring", "Little"]:
			var f_scale := 0.85 if finger == "Index" else (1.15 if finger == "Little" else 1.0)
			for seg in ["Proximal", "Intermediate", "Distal"]:
				_set_skel_rot(side + finger + seg, Quaternion(Vector3.BACK, deg_to_rad(sign_z * s_curl * f_scale)))

	var fb: Dictionary = kf.get("face_bs", {})
	if not fb.is_empty():
		for bs_name in fb.keys():
			_set_bs(bs_name, float(fb[bs_name]))
	else:
		for bs in ["Fcl_BRW_Joy", "Fcl_BRW_Fun", "Fcl_EYE_Joy", "Fcl_MTH_Up"]:
			_set_bs(bs, 0.0)
		if intent_name == "wave":
			_set_bs("Fcl_BRW_Joy", 0.55)
			_set_bs("Fcl_EYE_Joy", 0.35)
			_set_bs("Fcl_MTH_Up", 0.65)
		else:
			_set_bs("Fcl_BRW_Fun", 0.30)
			_set_bs("Fcl_MTH_Up", 0.35)

	var gz: Array = kf.get("gaze", [0.0, 0.0])
	var q_eye := Quaternion.from_euler(Vector3(float(gz[1]), float(gz[0]), 0.0))
	_set_skel_rot("LeftEye", q_eye)
	_set_skel_rot("RightEye", q_eye)

	var pen_before := _measure_arm_penetration()
	var pen_after := _resolve_arm_keytar_collisions()
	_max_pen_before = maxf(_max_pen_before, pen_before)
	_max_pen_after = maxf(_max_pen_after, pen_after)
	if not _continuous_motion or _cloth_frames == 0:
		if _cloth_xpbd != null:
			_cloth_xpbd.reset_and_settle(_keytar_mode, 32, _keytar_snug_z, _using_forma_keytar)
		if _skirt_xpbd != null:
			_skirt_xpbd.reset_and_settle(_keytar_mode, 32, _keytar_snug_z, _using_forma_keytar)
	var t0_us := Time.get_ticks_usec()
	var n_steps := 3 if _continuous_motion else 1
	for _si in range(n_steps):
		if _cloth_xpbd != null:
			_cloth_xpbd.step(1.0 / 60.0, _keytar_mode, _keytar_snug_z, _using_forma_keytar)
		if _skirt_xpbd != null:
			_skirt_xpbd.step(1.0 / 60.0, _keytar_mode, _keytar_snug_z, _using_forma_keytar)
	_cloth_time_usec += (Time.get_ticks_usec() - t0_us) / n_steps
	_cloth_frames += 1
	if _cloth_xpbd != null:
		var cpen: Dictionary = _cloth_xpbd.measure_max_penetration(_keytar_mode, _keytar_snug_z, _using_forma_keytar)
		_max_cloth_arm_pen = maxf(_max_cloth_arm_pen, float(cpen.get("arm", 0.0)))
		_max_cloth_torso_pen = maxf(_max_cloth_torso_pen, float(cpen.get("torso", 0.0)))
		_max_cloth_keytar_pen = maxf(_max_cloth_keytar_pen, float(cpen.get("keytar", 0.0)))
		_max_cloth_edge_keytar_pen = maxf(_max_cloth_edge_keytar_pen, float(cpen.get("edge_keytar", 0.0)))
		var soft: Dictionary = _cloth_xpbd.measure_softness()
		_mean_drape_sum += float(soft.get("mean_drape", 0.0))
		_max_drape_peak = maxf(_max_drape_peak, float(soft.get("max_drape", 0.0)))
		_max_stretch_err = maxf(_max_stretch_err, float(soft.get("stretch_err", 0.0)))
	if _skirt_xpbd != null:
		var spen: Dictionary = _skirt_xpbd.measure_max_penetration(_keytar_mode, _keytar_snug_z, _using_forma_keytar)
		_max_skirt_leg_pen = maxf(_max_skirt_leg_pen, float(spen.get("leg", 0.0)))
	_ground_feet_to_floor()


var _task_applied: bool = false


func _process(_delta: float) -> bool:
	if not _task_applied and not _tasks.is_empty():
		_apply_keyframe(_tasks[_task_idx]["intent"], _tasks[_task_idx]["kf"])
		_task_applied = true
		_wait_frames = 0
		return false
	_wait_frames += 1
	if _wait_frames < 4:
		return false
	_wait_frames = 0

	var task: Dictionary = _tasks[_task_idx]
	var img := get_root().get_texture().get_image()
	if img != null and not img.is_empty():
		if img.get_width() != CELL_W or img.get_height() != CELL_H:
			img.resize(CELL_W, CELL_H)
		_sheet.blit_rect(img, Rect2i(0, 0, CELL_W, CELL_H), Vector2i(int(task["col"]) * CELL_W, int(task["row"]) * CELL_H))

	_task_idx += 1
	if _task_idx >= _tasks.size():
		var out_path := OS.get_environment("JEPA_SHEET_OUT").strip_edges()
		if out_path.is_empty():
			out_path = "/home/lin/data/workspace/Monorepo/motion-jepa/outputs/v2_expressive/jepa_v2_upright_preview.png"
		_sheet.save_png(out_path)
		print("Keytar arm clearance: max_pen_before=%.4f, max_pen_after=%.4f" % [_max_pen_before, _max_pen_after])
		print("Cloth pen: arm=%.4f, torso=%.4f, keytar=%.4f, edge_keytar=%.4f, skirt_leg=%.4f" % [_max_cloth_arm_pen, _max_cloth_torso_pen, _max_cloth_keytar_pen, _max_cloth_edge_keytar_pen, _max_skirt_leg_pen])
		if _cloth_frames > 0:
			print("Cloth softness: mean_drape=%.4f, max_drape=%.4f, stretch_err=%.4f" % [_mean_drape_sum / float(_cloth_frames), _max_drape_peak, _max_stretch_err])
			print("ClothXPBD dual-zone step: %.2f ms/frame" % [(float(_cloth_time_usec) / float(_cloth_frames)) / 1000.0])
		print("Saved contact sheet -> ", out_path, " (", _sheet.get_width(), "x", _sheet.get_height(), ")")
		quit(0)
		return true

	_apply_keyframe(_tasks[_task_idx]["intent"], _tasks[_task_idx]["kf"])
	_wait_frames = 0
	return false