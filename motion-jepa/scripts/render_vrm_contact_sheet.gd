extends SceneTree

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


func _initialize() -> void:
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

	for row_i in range(ORDER.size()):
		var name: String = ORDER[row_i]
		var kfs: Array = _data.get(name, [])
		for col_i in range(mini(5, kfs.size())):
			_tasks.append({"row": row_i, "col": col_i, "intent": name, "kf": kfs[col_i]})

	_sheet = Image.create_empty(5 * CELL_W, 4 * CELL_H, false, Image.FORMAT_RGBA8)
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
		print("Saved contact sheet -> ", out_path, " (", _sheet.get_width(), "x", _sheet.get_height(), ")")
		quit(0)
		return true

	_apply_keyframe(_tasks[_task_idx]["intent"], _tasks[_task_idx]["kf"])
	_wait_frames = 0
	return false