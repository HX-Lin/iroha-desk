class_name ClothXPBD
extends RefCounted

var _skeleton: Skeleton3D = null
var _mesh_inst: MeshInstance3D = null
var _mesh: ArrayMesh = null
var _bone_idx: Dictionary = {}
var _bone_global_rest_basis: Dictionary = {}

var _mat0: Material = null
var _mat1: Material = null

var _uv0: PackedVector2Array = PackedVector2Array()
var _uv1: PackedVector2Array = PackedVector2Array()
var _idx0: PackedInt32Array = PackedInt32Array()
var _idx1: PackedInt32Array = PackedInt32Array()

var _v2p0: PackedInt32Array = PackedInt32Array()
var _v2p1: PackedInt32Array = PackedInt32Array()

var _n_part: int = 0
var _pos: PackedVector3Array = PackedVector3Array()
var _prev_pos: PackedVector3Array = PackedVector3Array()
var _rest_pos: PackedVector3Array = PackedVector3Array()
var _skin_pos: PackedVector3Array = PackedVector3Array()
var _normals: PackedVector3Array = PackedVector3Array()
var _pin: PackedFloat32Array = PackedFloat32Array()
var _max_tether: PackedFloat32Array = PackedFloat32Array()

# Skinning per particle (4 bones + 4 weights packed)
var _part_bones: PackedInt32Array = PackedInt32Array()
var _part_weights: PackedFloat32Array = PackedFloat32Array()
var _active_bones: PackedInt32Array = PackedInt32Array()
var _inv_bind: Dictionary = {}
var _bone_mats: Dictionary = {}

# Structural & bending constraints
var _edge_a: PackedInt32Array = PackedInt32Array()
var _edge_b: PackedInt32Array = PackedInt32Array()
var _edge_len: PackedFloat32Array = PackedFloat32Array()
var _bend_a: PackedInt32Array = PackedInt32Array()
var _bend_b: PackedInt32Array = PackedInt32Array()
var _bend_len: PackedFloat32Array = PackedFloat32Array()

# Surface 0 particle-indexed triangles for fast normal calculation
var _tri0_p: PackedInt32Array = PackedInt32Array()

# Reusable vertex output buffers
var _out_v0: PackedVector3Array = PackedVector3Array()
var _out_n0: PackedVector3Array = PackedVector3Array()
var _out_v1: PackedVector3Array = PackedVector3Array()
var _out_n1: PackedVector3Array = PackedVector3Array()

var _r_tilt: Basis = Basis(Vector3.BACK, deg_to_rad(-11.0))
var _r_tilt_t: Basis = _r_tilt.transposed()


func setup(
	skeleton: Skeleton3D,
	sleeve_mesh_inst: MeshInstance3D,
	bone_idx: Dictionary,
	bone_global_rest_basis: Dictionary
) -> bool:
	if skeleton == null or sleeve_mesh_inst == null or sleeve_mesh_inst.mesh == null:
		return false
	var src_mesh := sleeve_mesh_inst.mesh
	if src_mesh.get_surface_count() < 2:
		return false

	_skeleton = skeleton
	_mesh_inst = sleeve_mesh_inst
	_bone_idx = bone_idx
	_bone_global_rest_basis = bone_global_rest_basis

	_mat0 = sleeve_mesh_inst.get_active_material(0)
	if _mat0 == null:
		_mat0 = src_mesh.surface_get_material(0)
	_mat1 = sleeve_mesh_inst.get_active_material(1)
	if _mat1 == null:
		_mat1 = src_mesh.surface_get_material(1)

	var arr0 := src_mesh.surface_get_arrays(0)
	var arr1 := src_mesh.surface_get_arrays(1)
	var v0: PackedVector3Array = arr0[Mesh.ARRAY_VERTEX]
	var v1: PackedVector3Array = arr1[Mesh.ARRAY_VERTEX]
	_uv0 = arr0[Mesh.ARRAY_TEX_UV]
	_uv1 = arr1[Mesh.ARRAY_TEX_UV]
	_idx0 = arr0[Mesh.ARRAY_INDEX]
	_idx1 = arr1[Mesh.ARRAY_INDEX]
	var b0: PackedInt32Array = arr0[Mesh.ARRAY_BONES]
	var w0: PackedFloat32Array = arr0[Mesh.ARRAY_WEIGHTS]
	var b1: PackedInt32Array = arr1[Mesh.ARRAY_BONES]
	var w1: PackedFloat32Array = arr1[Mesh.ARRAY_WEIGHTS]

	# Map skin bind indices to skeleton bone indices
	var skin := sleeve_mesh_inst.skin
	var bind_to_skel := {}
	if skin != null:
		for bi in range(skin.get_bind_count()):
			var sk_b := skin.get_bind_bone(bi)
			if sk_b < 0:
				var bname := skin.get_bind_name(bi)
				if not bname.is_empty():
					sk_b = _skeleton.find_bone(bname)
			if sk_b >= 0:
				bind_to_skel[bi] = sk_b
				_inv_bind[sk_b] = skin.get_bind_pose(bi)

	# Weld coincident rest positions across surface 0 & 1 within 6.5 mm
	var cell_sz := 0.0065
	var grid := {}
	var p_list: Array[Vector3] = []
	var pb_list: Array[int] = []
	var pw_list: Array[float] = []
	var active_set := {}

	_v2p0.resize(v0.size())
	_v2p1.resize(v1.size())

	var weld_vertex := func(pos_v: Vector3, bi_off: int, bones_arr: PackedInt32Array, weights_arr: PackedFloat32Array) -> int:
		var gx := int(floorf(pos_v.x / cell_sz))
		var gy := int(floorf(pos_v.y / cell_sz))
		var gz := int(floorf(pos_v.z / cell_sz))
		var best_p := -1
		var best_d2 := cell_sz * cell_sz
		for dx in range(-1, 2):
			for dy in range(-1, 2):
				for dz in range(-1, 2):
					var key := Vector3i(gx + dx, gy + dy, gz + dz)
					if grid.has(key):
						for cand_p in grid[key]:
							var d2 := (p_list[cand_p] - pos_v).length_squared()
							if d2 < best_d2:
								best_d2 = d2
								best_p = cand_p
		if best_p >= 0:
			return best_p

		var pid := p_list.size()
		p_list.append(pos_v)
		var gkey := Vector3i(gx, gy, gz)
		if not grid.has(gkey):
			grid[gkey] = []
		grid[gkey].append(pid)

		for k in range(4):
			var raw_b := bones_arr[bi_off + k]
			var sk_b: int = bind_to_skel.get(raw_b, raw_b)
			var wt := weights_arr[bi_off + k]
			if wt > 0.0001 and sk_b >= 0:
				if not _inv_bind.has(sk_b):
					_inv_bind[sk_b] = _skeleton.get_bone_global_rest(sk_b).affine_inverse()
				active_set[sk_b] = true
			else:
				sk_b = 0
				wt = 0.0
			pb_list.append(sk_b)
			pw_list.append(wt)
		return pid

	for i in range(v0.size()):
		_v2p0[i] = weld_vertex.call(v0[i], i * 4, b0, w0)
	for i in range(v1.size()):
		_v2p1[i] = weld_vertex.call(v1[i], i * 4, b1, w1)

	_n_part = p_list.size()
	_pos = PackedVector3Array(p_list)
	_rest_pos = PackedVector3Array(p_list)
	_prev_pos = PackedVector3Array(p_list)
	_skin_pos = PackedVector3Array(p_list)
	_normals.resize(_n_part)
	_pin.resize(_n_part)
	_max_tether.resize(_n_part)
	_part_bones = PackedInt32Array(pb_list)
	_part_weights = PackedFloat32Array(pw_list)
	_active_bones = PackedInt32Array(active_set.keys())

	for p in range(_n_part):
		var rp := _rest_pos[p]
		var ax := absf(rp.x)
		var rad := Vector2(rp.y - 1.2984, rp.z - 0.0183).length()
		var pin_val := 0.0
		if ax < 0.190:
			pin_val = 1.0
		elif ax < 0.220:
			var t := clampf((0.220 - ax) / 0.030, 0.0, 1.0)
			pin_val = t * t * (3.0 - 2.0 * t)
		if rad < 0.078 and rp.y > 1.325:
			var t2 := clampf((0.078 - rad) / 0.020, 0.0, 1.0)
			pin_val = maxf(pin_val, t2 * t2 * (3.0 - 2.0 * t2) * 0.55)
		_pin[p] = pin_val
		var bell_t := clampf((ax - 0.22) / 0.30, 0.0, 1.0)
		_max_tether[p] = lerpf(0.28, 0.38, bell_t)

	# Build structural stretch edges & bending edges from surface 0 triangles
	_tri0_p.resize(_idx0.size())
	var edge_opp := {}
	var edge_seen := {}
	var ea: Array[int] = []
	var eb: Array[int] = []
	var elen: Array[float] = []
	var ba: Array[int] = []
	var bb: Array[int] = []
	var blen: Array[float] = []

	for ti in range(0, _idx0.size(), 3):
		var p0 := _v2p0[_idx0[ti]]
		var p1 := _v2p0[_idx0[ti + 1]]
		var p2 := _v2p0[_idx0[ti + 2]]
		_tri0_p[ti] = p0
		_tri0_p[ti + 1] = p1
		_tri0_p[ti + 2] = p2

		var pairs := [[p0, p1, p2], [p1, p2, p0], [p2, p0, p1]]
		for pair in pairs:
			var a: int = pair[0]
			var b: int = pair[1]
			var opp: int = pair[2]
			if a == b:
				continue
			var lo := mini(a, b)
			var hi := maxi(a, b)
			var ekey := Vector2i(lo, hi)
			if not edge_seen.has(ekey):
				var rest_d := (_rest_pos[lo] - _rest_pos[hi]).length()
				if rest_d > 1e-5:
					edge_seen[ekey] = true
					ea.append(lo)
					eb.append(hi)
					elen.append(rest_d)
			if edge_opp.has(ekey):
				var other_opp: int = edge_opp[ekey]
				if other_opp != opp:
					var b_lo := mini(opp, other_opp)
					var b_hi := maxi(opp, other_opp)
					var bkey := Vector2i(b_lo, b_hi)
					if not edge_seen.has(bkey):
						var bd := (_rest_pos[b_lo] - _rest_pos[b_hi]).length()
						if bd > 1e-5:
							edge_seen[bkey] = true
							ba.append(b_lo)
							bb.append(b_hi)
							blen.append(bd)
			else:
				edge_opp[ekey] = opp

	_edge_a = PackedInt32Array(ea)
	_edge_b = PackedInt32Array(eb)
	_edge_len = PackedFloat32Array(elen)
	_bend_a = PackedInt32Array(ba)
	_bend_b = PackedInt32Array(bb)
	_bend_len = PackedFloat32Array(blen)

	_out_v0.resize(v0.size())
	_out_n0.resize(v0.size())
	_out_v1.resize(v1.size())
	_out_n1.resize(v1.size())

	# Detach GPU skinning and reparent sleeve mesh directly under Skeleton3D
	_mesh_inst.skin = null
	if _mesh_inst.get_parent() != _skeleton:
		if _mesh_inst.get_parent() != null:
			_mesh_inst.get_parent().remove_child(_mesh_inst)
		_skeleton.add_child(_mesh_inst)
	_mesh_inst.transform = Transform3D.IDENTITY

	_mesh = ArrayMesh.new()
	_mesh_inst.mesh = _mesh
	_eval_skin_positions()
	_pos = _skin_pos.duplicate()
	_prev_pos = _skin_pos.duplicate()
	_upload_mesh()
	return true


func _eval_skin_positions() -> void:
	for b in _active_bones:
		_bone_mats[b] = _skeleton.get_bone_global_pose(b) * (_inv_bind[b] as Transform3D)
	for p in range(_n_part):
		var rp := _rest_pos[p]
		var off := p * 4
		var acc := Vector3.ZERO
		var wsum := 0.0
		for k in range(4):
			var w := _part_weights[off + k]
			if w > 0.0001:
				var b := _part_bones[off + k]
				acc += (_bone_mats[b] as Transform3D) * rp * w
				wsum += w
		_skin_pos[p] = acc if wsum > 0.001 else rp


func _closest_point_on_segment(pt: Vector3, a: Vector3, b: Vector3) -> Vector3:
	var ab := b - a
	var ab2 := ab.length_squared()
	if ab2 < 1e-8:
		return a
	var t := clampf((pt - a).dot(ab) / ab2, 0.0, 1.0)
	return a + ab * t


func _push_capsule(pt: Vector3, a: Vector3, b: Vector3, radius: float) -> Vector3:
	var cp := _closest_point_on_segment(pt, a, b)
	var d := pt - cp
	var dist2 := d.length_squared()
	if dist2 < radius * radius:
		var dist := sqrt(dist2)
		if dist < 1e-5:
			return cp + Vector3(0.0, radius, 0.0)
		return cp + d * (radius / dist)
	return pt


func _push_obb(pt_sp: Vector3, center_k: Vector3, half_k: Vector3) -> Vector3:
	var p_k := _r_tilt_t * pt_sp
	var d := p_k - center_k
	if absf(d.x) >= half_k.x or absf(d.y) >= half_k.y or absf(d.z) >= half_k.z:
		return pt_sp
	var px := half_k.x - absf(d.x)
	var py := half_k.y - absf(d.y)
	var pz := half_k.z - absf(d.z)
	if pz <= px and pz <= py:
		p_k.z = center_k.z + (half_k.z if d.z >= 0.0 else -half_k.z)
	elif py <= px:
		p_k.y = center_k.y + (half_k.y if d.y >= 0.0 else -half_k.y)
	else:
		p_k.x = center_k.x + (half_k.x if d.x >= 0.0 else -half_k.x)
	return _r_tilt * p_k


func _get_keytar_spine_frame() -> Transform3D:
	var spine_idx: int = _bone_idx["Spine"]
	var spine_pose := _skeleton.get_bone_global_pose(spine_idx)
	var spine_rest_basis: Basis = _bone_global_rest_basis[spine_idx]
	var keytar_basis := (spine_pose.basis.orthonormalized() * spine_rest_basis.inverse()).orthonormalized()
	return Transform3D(keytar_basis, spine_pose.origin)


func _resolve_arm_collisions(
	pt: Vector3,
	has_lu: bool, lua: Vector3, lla: Vector3,
	has_lh: bool, lha: Vector3,
	has_ru: bool, rua: Vector3, rla: Vector3,
	has_rh: bool, rha: Vector3
) -> Vector3:
	if has_lu:
		pt = _push_capsule(pt, lua, lla, 0.064)
		var d_le := pt - lla
		if d_le.length_squared() < 0.066 * 0.066:
			pt = lla + (d_le.normalized() if d_le.length_squared() > 1e-10 else Vector3.UP) * 0.066
	if has_lh:
		pt = _push_capsule(pt, lla, lha, 0.062)
		var d_lh := pt - lha
		if d_lh.length_squared() < 0.052 * 0.052:
			pt = lha + (d_lh.normalized() if d_lh.length_squared() > 1e-10 else Vector3.UP) * 0.052
	if has_ru:
		pt = _push_capsule(pt, rua, rla, 0.064)
		var d_re := pt - rla
		if d_re.length_squared() < 0.066 * 0.066:
			pt = rla + (d_re.normalized() if d_re.length_squared() > 1e-10 else Vector3.UP) * 0.066
	if has_rh:
		pt = _push_capsule(pt, rla, rha, 0.062)
		var d_rh := pt - rha
		if d_rh.length_squared() < 0.052 * 0.052:
			pt = rha + (d_rh.normalized() if d_rh.length_squared() > 1e-10 else Vector3.UP) * 0.052
	return pt


func reset_and_settle(keytar_mode: String, steps: int = 40, keytar_snug_z: float = 0.032, using_forma_keytar: bool = false) -> void:
	if _skeleton == null or _n_part == 0:
		return
	_eval_skin_positions()
	_pos = _skin_pos.duplicate()
	_prev_pos = _skin_pos.duplicate()
	for _i in range(steps):
		step(1.0 / 60.0, keytar_mode, keytar_snug_z, using_forma_keytar)


func step(delta: float, keytar_mode: String, keytar_snug_z: float = 0.032, using_forma_keytar: bool = false) -> void:
	if _skeleton == null or _n_part == 0:
		return
	_eval_skin_positions()

	var g_skel := Vector3(0.0, -9.8, 0.0)
	if _skeleton.is_inside_tree():
		g_skel = _skeleton.global_transform.basis.orthonormalized().inverse() * Vector3(0.0, -9.8, 0.0)

	# Gather frame collision primitives in skeleton space
	var has_torso := _bone_idx.has("Hips") and _bone_idx.has("UpperChest")
	var torso_a := _skeleton.get_bone_global_pose(_bone_idx["Hips"]).origin if has_torso else Vector3.ZERO
	var torso_b := _skeleton.get_bone_global_pose(_bone_idx["UpperChest"]).origin if has_torso else Vector3.ZERO

	var has_head := _bone_idx.has("Head")
	var head_c := (_skeleton.get_bone_global_pose(_bone_idx["Head"]).origin + Vector3(0.0, 0.07, 0.0)) if has_head else Vector3.ZERO

	var has_lu := _bone_idx.has("LeftUpperArm") and _bone_idx.has("LeftLowerArm")
	var lua := _skeleton.get_bone_global_pose(_bone_idx["LeftUpperArm"]).origin if has_lu else Vector3.ZERO
	var lla := _skeleton.get_bone_global_pose(_bone_idx["LeftLowerArm"]).origin if has_lu else Vector3.ZERO
	var has_lh := _bone_idx.has("LeftLowerArm") and _bone_idx.has("LeftHand")
	var lha := _skeleton.get_bone_global_pose(_bone_idx["LeftHand"]).origin if has_lh else Vector3.ZERO

	var has_ru := _bone_idx.has("RightUpperArm") and _bone_idx.has("RightLowerArm")
	var rua := _skeleton.get_bone_global_pose(_bone_idx["RightUpperArm"]).origin if has_ru else Vector3.ZERO
	var rla := _skeleton.get_bone_global_pose(_bone_idx["RightLowerArm"]).origin if has_ru else Vector3.ZERO
	var has_rh := _bone_idx.has("RightLowerArm") and _bone_idx.has("RightHand")
	var rha := _skeleton.get_bone_global_pose(_bone_idx["RightHand"]).origin if has_rh else Vector3.ZERO

	var has_ll := _bone_idx.has("LeftUpperLeg") and _bone_idx.has("LeftLowerLeg")
	var lla_leg := _skeleton.get_bone_global_pose(_bone_idx["LeftUpperLeg"]).origin if has_ll else Vector3.ZERO
	var llb_leg := _skeleton.get_bone_global_pose(_bone_idx["LeftLowerLeg"]).origin if has_ll else Vector3.ZERO
	var has_rl := _bone_idx.has("RightUpperLeg") and _bone_idx.has("RightLowerLeg")
	var rla_leg := _skeleton.get_bone_global_pose(_bone_idx["RightUpperLeg"]).origin if has_rl else Vector3.ZERO
	var rlb_leg := _skeleton.get_bone_global_pose(_bone_idx["RightLowerLeg"]).origin if has_rl else Vector3.ZERO

	var check_keytar := (keytar_mode == "front" or keytar_mode == "back") and _bone_idx.has("Spine")
	var kt_xform := Transform3D.IDENTITY
	var kt_inv := Transform3D.IDENTITY
	if check_keytar:
		kt_xform = _get_keytar_spine_frame()
		if keytar_mode == "back":
			if using_forma_keytar:
				kt_xform = kt_xform * Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, 0.02, -0.02))
			else:
				kt_xform = kt_xform * Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, -0.06, 0.06))
		kt_inv = kt_xform.affine_inverse()

	var kt_body_c := Vector3(0.04, -0.015, -0.172) if using_forma_keytar else Vector3(0.053, -0.020, -0.236 + keytar_snug_z)
	var kt_body_h := Vector3(0.285, 0.120, 0.052) if using_forma_keytar else Vector3(0.313, 0.136, 0.106)
	var kt_neck_c := Vector3(-0.43, 0.035, -0.172) if using_forma_keytar else Vector3(-0.469, 0.025, -0.240 + keytar_snug_z)
	var kt_neck_h := Vector3(0.228, 0.062, 0.040) if using_forma_keytar else Vector3(0.213, 0.093, 0.052)

	var dt_sub := clampf(delta, 0.001, 0.033) / 3.0
	var g_step := g_skel * (dt_sub * dt_sub)
	var damping := 0.985
	var stretch_k := 0.85
	var bend_k := 0.05

	for _sub in range(3):
		for p in range(_n_part):
			var pin := _pin[p]
			var sp := _skin_pos[p]
			if pin >= 0.999:
				_prev_pos[p] = sp
				_pos[p] = sp
			else:
				var cur := _pos[p]
				var vel := (cur - _prev_pos[p]) * damping
				_prev_pos[p] = cur
				var nxt := cur + vel + g_step
				nxt = nxt.lerp(sp, 0.004 * (1.0 - pin) + pin * 0.85)
				_pos[p] = nxt

		# 3 Gauss-Seidel stretch passes
		for _gs in range(3):
			for ei in range(_edge_a.size()):
				var ia := _edge_a[ei]
				var ib := _edge_b[ei]
				var pa := _pos[ia]
				var pb := _pos[ib]
				var d := pb - pa
				var dist := d.length()
				if dist < 1e-6:
					continue
				var wa := 1.0 - _pin[ia]
				var wb := 1.0 - _pin[ib]
				var wsum := wa + wb
				if wsum < 1e-6:
					continue
				var corr := d * (((dist - _edge_len[ei]) / dist) * stretch_k / wsum)
				if wa > 0.0:
					_pos[ia] = pa + corr * wa
				if wb > 0.0:
					_pos[ib] = pb - corr * wb

		# 1 bending pass
		for bi in range(_bend_a.size()):
			var ia := _bend_a[bi]
			var ib := _bend_b[bi]
			var pa := _pos[ia]
			var pb := _pos[ib]
			var d := pb - pa
			var dist := d.length()
			if dist < 1e-6:
				continue
			var wa := 1.0 - _pin[ia]
			var wb := 1.0 - _pin[ib]
			var wsum := wa + wb
			if wsum < 1e-6:
				continue
			var corr := d * (((dist - _bend_len[bi]) / dist) * bend_k / wsum)
			if wa > 0.0:
				_pos[ia] = pa + corr * wa
			if wb > 0.0:
				_pos[ib] = pb - corr * wb

		# Tether cap + collision constraints
		for p in range(_n_part):
			if _pin[p] >= 0.999:
				continue
			var pt := _pos[p]
			var sp := _skin_pos[p]
			var diff := pt - sp
			var max_d := _max_tether[p]
			if diff.length_squared() > max_d * max_d:
				pt = sp + diff.normalized() * max_d

			if has_torso:
				pt = _push_capsule(pt, torso_a, torso_b, 0.114)
			if has_head and (pt - head_c).length_squared() < 0.130 * 0.130:
				pt = head_c + (pt - head_c).normalized() * 0.130
			if has_ll:
				pt = _push_capsule(pt, lla_leg, llb_leg, 0.078)
			if has_rl:
				pt = _push_capsule(pt, rla_leg, rlb_leg, 0.078)

			if check_keytar:
				var p_sp := kt_inv * pt
				var p_out := _push_obb(p_sp, kt_body_c, kt_body_h)
				p_out = _push_obb(p_out, kt_neck_c, kt_neck_h)
				if p_out != p_sp:
					pt = kt_xform * p_out

			pt = _resolve_arm_collisions(pt, has_lu, lua, lla, has_lh, lha, has_ru, rua, rla, has_rh, rha)
			_pos[p] = pt

	# Final post-substep arm clearance guarantee before mesh upload
	for p in range(_n_part):
		if _pin[p] < 0.999:
			_pos[p] = _resolve_arm_collisions(_pos[p], has_lu, lua, lla, has_lh, lha, has_ru, rua, rla, has_rh, rha)

	_upload_mesh()


func _upload_mesh() -> void:
	for p in range(_n_part):
		_normals[p] = Vector3.ZERO

	for ti in range(0, _tri0_p.size(), 3):
		var p0 := _tri0_p[ti]
		var p1 := _tri0_p[ti + 1]
		var p2 := _tri0_p[ti + 2]
		var e1 := _pos[p1] - _pos[p0]
		var e2 := _pos[p2] - _pos[p0]
		var fn := e2.cross(e1)
		_normals[p0] += fn
		_normals[p1] += fn
		_normals[p2] += fn

	for p in range(_n_part):
		var n := _normals[p]
		_normals[p] = n.normalized() if n.length_squared() > 1e-10 else Vector3.UP

	for i in range(_v2p0.size()):
		var p := _v2p0[i]
		var n := _normals[p]
		_out_v0[i] = _pos[p] + n * 0.0010
		_out_n0[i] = n

	for i in range(_v2p1.size()):
		var p := _v2p1[i]
		var n := _normals[p]
		_out_v1[i] = _pos[p] - n * 0.0010
		_out_n1[i] = n

	_mesh.clear_surfaces()
	var arr0 := []
	arr0.resize(Mesh.ARRAY_MAX)
	arr0[Mesh.ARRAY_VERTEX] = _out_v0
	arr0[Mesh.ARRAY_NORMAL] = _out_n0
	arr0[Mesh.ARRAY_TEX_UV] = _uv0
	arr0[Mesh.ARRAY_INDEX] = _idx0
	_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr0)
	if _mat0 != null:
		_mesh.surface_set_material(0, _mat0)

	var arr1 := []
	arr1.resize(Mesh.ARRAY_MAX)
	arr1[Mesh.ARRAY_VERTEX] = _out_v1
	arr1[Mesh.ARRAY_NORMAL] = _out_n1
	arr1[Mesh.ARRAY_TEX_UV] = _uv1
	arr1[Mesh.ARRAY_INDEX] = _idx1
	_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr1)
	if _mat1 != null:
		_mesh.surface_set_material(1, _mat1)
