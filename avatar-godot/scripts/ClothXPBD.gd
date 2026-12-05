class_name ClothXPBD
extends RefCounted

var _skeleton: Skeleton3D = null
var _mesh_inst: MeshInstance3D = null
var _mesh: ArrayMesh = null
var _bone_idx: Dictionary = {}
var _bone_global_rest_basis: Dictionary = {}
var _zone: String = "sleeves"

var _surf_count: int = 0
var _mats: Array = []
var _uvs: Array = []
var _idxs: Array = []
var _v2ps: Array = []
var _out_vs: Array = []
var _out_ns: Array = []

var _n_part: int = 0
var _pos: PackedVector3Array = PackedVector3Array()
var _prev_pos: PackedVector3Array = PackedVector3Array()
var _rest_pos: PackedVector3Array = PackedVector3Array()
var _skin_pos: PackedVector3Array = PackedVector3Array()
var _prev_skin_pos: PackedVector3Array = PackedVector3Array()
var _normals: PackedVector3Array = PackedVector3Array()
var _pin: PackedFloat32Array = PackedFloat32Array()
var _max_tether: PackedFloat32Array = PackedFloat32Array()
var _part_arm_side: PackedInt32Array = PackedInt32Array()
var _part_is_top: PackedByteArray = PackedByteArray()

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

# Particle-indexed triangles for fast normal calculation
var _tri_p_surfs: Array = []
var _all_tri_p_surfs: Array = []

var _r_tilt: Basis = Basis(Vector3.BACK, deg_to_rad(-11.0))
var _r_tilt_t: Basis = _r_tilt.transposed()


func setup(
	skeleton: Skeleton3D,
	mesh_inst: MeshInstance3D,
	bone_idx: Dictionary,
	bone_global_rest_basis: Dictionary,
	zone: String = "sleeves"
) -> bool:
	if skeleton == null or mesh_inst == null or mesh_inst.mesh == null:
		return false
	var src_mesh := mesh_inst.mesh
	_surf_count = src_mesh.get_surface_count()
	if _surf_count < 1:
		return false
	if zone == "sleeves" and _surf_count < 2:
		return false

	_skeleton = skeleton
	_mesh_inst = mesh_inst
	_bone_idx = bone_idx
	_bone_global_rest_basis = bone_global_rest_basis
	_zone = zone

	_mats.clear()
	_uvs.clear()
	_idxs.clear()
	_v2ps.clear()
	_out_vs.clear()
	_out_ns.clear()
	_tri_p_surfs.clear()
	_all_tri_p_surfs.clear()
	_inv_bind.clear()
	_bone_mats.clear()

	# Map skin bind indices to skeleton bone indices
	var skin := mesh_inst.skin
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

	var cell_sz := 0.0065 if _zone == "sleeves" else 0.0040
	var grid := {}
	var p_list: Array[Vector3] = []
	var pb_list: Array[int] = []
	var pw_list: Array[float] = []
	var active_set := {}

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

	for si in range(_surf_count):
		var mat := mesh_inst.get_active_material(si)
		if mat == null:
			mat = src_mesh.surface_get_material(si)
		_mats.append(mat)
		var arr := src_mesh.surface_get_arrays(si)
		var vs: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
		_uvs.append(arr[Mesh.ARRAY_TEX_UV])
		_idxs.append(arr[Mesh.ARRAY_INDEX])
		var bs: PackedInt32Array = arr[Mesh.ARRAY_BONES]
		var ws: PackedFloat32Array = arr[Mesh.ARRAY_WEIGHTS]
		var v2p := PackedInt32Array()
		v2p.resize(vs.size())
		for i in range(vs.size()):
			v2p[i] = weld_vertex.call(vs[i], i * 4, bs, ws)
		_v2ps.append(v2p)
		var ov := PackedVector3Array()
		ov.resize(vs.size())
		_out_vs.append(ov)
		var on := PackedVector3Array()
		on.resize(vs.size())
		_out_ns.append(on)

	_n_part = p_list.size()
	_pos = PackedVector3Array(p_list)
	_rest_pos = PackedVector3Array(p_list)
	_prev_pos = PackedVector3Array(p_list)
	_skin_pos = PackedVector3Array(p_list)
	_prev_skin_pos = PackedVector3Array(p_list)
	_normals.resize(_n_part)
	_pin.resize(_n_part)
	_max_tether.resize(_n_part)
	_part_arm_side.resize(_n_part)
	_part_is_top.resize(_n_part)
	_part_bones = PackedInt32Array(pb_list)
	_part_weights = PackedFloat32Array(pw_list)
	_active_bones = PackedInt32Array(active_set.keys())

	for p in range(_n_part):
		var rp := _rest_pos[p]
		if _zone == "sleeves":
			var ax := absf(rp.x)
			var rad := Vector2(rp.y - 1.2984, rp.z - 0.0183).length()
			var dz := rp.z - 0.0183
			var pin_val := 0.0
			var tether_val := 0.24
			if ax < 0.195:
				pin_val = 1.0
				tether_val = 0.01
			elif ax < 0.230:
				var t := clampf((0.230 - ax) / 0.035, 0.0, 1.0)
				pin_val = t * t * (3.0 - 2.0 * t)
				tether_val = lerpf(0.06, 0.01, pin_val)
			else:
				if rad < 0.088 and dz < 0.065:
					var tr := clampf((0.088 - rad) / 0.025, 0.0, 1.0)
					var tz := clampf((0.065 - dz) / 0.035, 0.0, 1.0)
					pin_val = 0.55 * tr * tz
					tether_val = lerpf(0.18, 0.045, tr * tz)
				else:
					var bell_t := clampf((ax - 0.22) / 0.30, 0.0, 1.0)
					tether_val = lerpf(0.18, 0.30, bell_t)
			_pin[p] = pin_val
			_max_tether[p] = tether_val
			_part_arm_side[p] = -1 if rp.x < 0.0 else 1
			_part_is_top[p] = 1 if (rp.y - 1.2984) > -0.015 else 0
		else:
			var py := rp.y
			var pin_sk := 0.0
			if py >= 0.915:
				pin_sk = 1.0
			elif py >= 0.865:
				var ts := clampf((py - 0.865) / 0.050, 0.0, 1.0)
				pin_sk = ts * ts * (3.0 - 2.0 * ts)
			_pin[p] = pin_sk
			var hem_t := clampf((0.915 - py) / 0.30, 0.0, 1.0)
			_max_tether[p] = lerpf(0.06, 0.22, hem_t)
			_part_arm_side[p] = 0
			_part_is_top[p] = 0

	# Build structural stretch edges & bending edges across ALL surfaces
	var edge_opp := {}
	var edge_seen := {}
	var ea: Array[int] = []
	var eb: Array[int] = []
	var elen: Array[float] = []
	var ba: Array[int] = []
	var bb: Array[int] = []
	var blen: Array[float] = []
	var deg := PackedInt32Array()
	deg.resize(_n_part)
	deg.fill(0)

	var norm_surfs := 1 if _zone == "sleeves" else _surf_count
	for si in range(_surf_count):
		var idxs: PackedInt32Array = _idxs[si]
		var v2p: PackedInt32Array = _v2ps[si]
		var tri_p := PackedInt32Array()
		tri_p.resize(idxs.size())
		for ti in range(0, idxs.size(), 3):
			var p0 := v2p[idxs[ti]]
			var p1 := v2p[idxs[ti + 1]]
			var p2 := v2p[idxs[ti + 2]]
			tri_p[ti] = p0
			tri_p[ti + 1] = p1
			tri_p[ti + 2] = p2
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
						deg[lo] += 1
						deg[hi] += 1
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
		_all_tri_p_surfs.append(tri_p)
		if si < norm_surfs:
			_tri_p_surfs.append(tri_p)

	# Pin any orphan particle (0 stretch edges) to prevent dangling spikes
	for p in range(_n_part):
		if deg[p] == 0:
			_pin[p] = 1.0

	_edge_a = PackedInt32Array(ea)
	_edge_b = PackedInt32Array(eb)
	_edge_len = PackedFloat32Array(elen)
	_bend_a = PackedInt32Array(ba)
	_bend_b = PackedInt32Array(bb)
	_bend_len = PackedFloat32Array(blen)

	# Detach GPU skinning and reparent mesh directly under Skeleton3D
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
	_prev_skin_pos = _skin_pos.duplicate()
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


func _push_obb_front_safe(pt_sp: Vector3, center_k: Vector3, half_k: Vector3, keytar_mode: String) -> Vector3:
	var p_k := _r_tilt_t * pt_sp
	var d := p_k - center_k
	if absf(d.x) >= half_k.x or absf(d.y) >= half_k.y or absf(d.z) >= half_k.z:
		return pt_sp
	var px := half_k.x - absf(d.x)
	var py := half_k.y - absf(d.y)
	if keytar_mode == "front" and absf(p_k.x) < 0.175:
		var pz_front := half_k.z + d.z
		if pz_front <= px and pz_front <= py:
			p_k.z = center_k.z - half_k.z
		elif py <= px:
			p_k.y = center_k.y + (half_k.y if d.y >= 0.0 else -half_k.y)
		else:
			p_k.x = center_k.x + (half_k.x if d.x >= 0.0 else -half_k.x)
	else:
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
	p_idx: int,
	has_lu: bool, lua: Vector3, lla: Vector3,
	has_lh: bool, lha: Vector3,
	has_ru: bool, rua: Vector3, rla: Vector3,
	has_rh: bool, rha: Vector3
) -> Vector3:
	var side := _part_arm_side[p_idx]
	if side == -1:
		if (has_ru or has_rh) and (pt - rla).length_squared() < 0.34 * 0.34:
			if has_ru:
				pt = _push_capsule(pt, rua, rla, 0.040)
			if has_rh:
				pt = _push_capsule(pt, rla, rha, 0.038)
		if has_lu:
			pt = _push_capsule(pt, lua, lla, 0.052)
		if has_lh:
			pt = _push_capsule(pt, lla, lha, 0.050)
		if has_lu:
			var d_le := pt - lla
			if d_le.length_squared() < 0.054 * 0.054:
				pt = lla + (d_le.normalized() if d_le.length_squared() > 1e-10 else Vector3.UP) * 0.054
		if has_lh:
			var d_lh := pt - lha
			if d_lh.length_squared() < 0.044 * 0.044:
				pt = lha + (d_lh.normalized() if d_lh.length_squared() > 1e-10 else Vector3.UP) * 0.044
	else:
		if (has_lu or has_lh) and (pt - lla).length_squared() < 0.34 * 0.34:
			if has_lu:
				pt = _push_capsule(pt, lua, lla, 0.040)
			if has_lh:
				pt = _push_capsule(pt, lla, lha, 0.038)
		if has_ru:
			pt = _push_capsule(pt, rua, rla, 0.052)
		if has_rh:
			pt = _push_capsule(pt, rla, rha, 0.050)
		if has_ru:
			var d_re := pt - rla
			if d_re.length_squared() < 0.054 * 0.054:
				pt = rla + (d_re.normalized() if d_re.length_squared() > 1e-10 else Vector3.UP) * 0.054
		if has_rh:
			var d_rh := pt - rha
			if d_rh.length_squared() < 0.044 * 0.044:
				pt = rha + (d_rh.normalized() if d_rh.length_squared() > 1e-10 else Vector3.UP) * 0.044
	return pt


func _resolve_all_sleeve_obstacles(
	pt: Vector3,
	p_idx: int,
	has_torso: bool, torso_a: Vector3, torso_b: Vector3,
	has_head: bool, head_c: Vector3,
	has_ll: bool, lla_leg: Vector3, llb_leg: Vector3,
	has_rl: bool, rla_leg: Vector3, rlb_leg: Vector3,
	check_keytar: bool, kt_xform: Transform3D, kt_inv: Transform3D,
	kt_body_c: Vector3, kt_body_h: Vector3,
	kt_neck_c: Vector3, kt_neck_h: Vector3,
	keytar_mode: String,
	has_lu: bool, lua: Vector3, lla: Vector3,
	has_lh: bool, lha: Vector3,
	has_ru: bool, rua: Vector3, rla: Vector3,
	has_rh: bool, rha: Vector3
) -> Vector3:
	if has_torso:
		pt = _push_capsule(pt, torso_a, torso_b, 0.082)
	if has_head and pt.y > head_c.y - 0.14 and (pt - head_c).length_squared() < 0.125 * 0.125:
		pt = head_c + (pt - head_c).normalized() * 0.125
	if has_ll and pt.y < lla_leg.y + 0.08:
		pt = _push_capsule(pt, lla_leg, llb_leg, 0.074)
	if has_rl and pt.y < rla_leg.y + 0.08:
		pt = _push_capsule(pt, rla_leg, rlb_leg, 0.074)
	pt = _resolve_arm_collisions(pt, p_idx, has_lu, lua, lla, has_lh, lha, has_ru, rua, rla, has_rh, rha)
	if check_keytar:
		var p_sp := kt_inv * pt
		var p_out := _push_obb_front_safe(p_sp, kt_body_c, kt_body_h, keytar_mode)
		p_out = _push_obb_front_safe(p_out, kt_neck_c, kt_neck_h, keytar_mode)
		if p_out != p_sp:
			pt = kt_xform * p_out
	return pt


func _resolve_skirt_collisions(
	pt: Vector3,
	has_pelvis: bool, hips_p: Vector3, spine_p: Vector3,
	has_ll: bool, lla_leg: Vector3, llb_leg: Vector3,
	has_rl: bool, rla_leg: Vector3, rlb_leg: Vector3
) -> Vector3:
	if has_pelvis:
		pt = _push_capsule(pt, hips_p, spine_p, 0.104)
	if has_ll:
		var dl := pt - lla_leg
		if dl.length_squared() < 0.078 * 0.078:
			pt = lla_leg + (dl.normalized() if dl.length_squared() > 1e-10 else Vector3.FORWARD) * 0.078
		pt = _push_capsule(pt, lla_leg, llb_leg, 0.074)
	if has_rl:
		var dr := pt - rla_leg
		if dr.length_squared() < 0.078 * 0.078:
			pt = rla_leg + (dr.normalized() if dr.length_squared() > 1e-10 else Vector3.FORWARD) * 0.078
		pt = _push_capsule(pt, rla_leg, rlb_leg, 0.074)
	return pt


func reset_and_settle(keytar_mode: String, steps: int = 32, keytar_snug_z: float = 0.032, using_forma_keytar: bool = false) -> void:
	if _skeleton == null or _n_part == 0:
		return
	_eval_skin_positions()
	_pos = _skin_pos.duplicate()
	_prev_pos = _skin_pos.duplicate()
	_prev_skin_pos = _skin_pos.duplicate()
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
	var torso_top_key := "Chest" if _bone_idx.has("Chest") else "UpperChest"
	var has_torso := _bone_idx.has("Hips") and _bone_idx.has(torso_top_key)
	var torso_a := (_skeleton.get_bone_global_pose(_bone_idx["Hips"]).origin + Vector3(0.0, 0.0, -0.015)) if has_torso else Vector3.ZERO
	var torso_b := (_skeleton.get_bone_global_pose(_bone_idx[torso_top_key]).origin + Vector3(0.0, 0.0, -0.015)) if has_torso else Vector3.ZERO
	var has_pelvis := _bone_idx.has("Hips") and _bone_idx.has("Spine")
	var hips_p := _skeleton.get_bone_global_pose(_bone_idx["Hips"]).origin if has_pelvis else Vector3.ZERO
	var spine_p := _skeleton.get_bone_global_pose(_bone_idx["Spine"]).origin if has_pelvis else Vector3.ZERO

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

	var check_keytar := (_zone == "sleeves") and (keytar_mode == "front" or keytar_mode == "back") and _bone_idx.has("Spine")
	var kt_xform := Transform3D.IDENTITY
	var kt_inv := Transform3D.IDENTITY
	if check_keytar:
		kt_xform = _get_keytar_spine_frame()
		if keytar_mode == "back":
			if using_forma_keytar:
				kt_xform = kt_xform * Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, 0.06, 0.03))
			else:
				kt_xform = kt_xform * Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, -0.06, 0.06))
		kt_inv = kt_xform.affine_inverse()

	var kt_body_c := Vector3(0.050, -0.015, -0.176) if using_forma_keytar else Vector3(0.053, -0.020, -0.236 + keytar_snug_z)
	var kt_body_h := Vector3(0.276, 0.115, 0.035) if using_forma_keytar else Vector3(0.313, 0.136, 0.106)
	var kt_neck_c := Vector3(-0.405, 0.002, -0.175) if using_forma_keytar else Vector3(-0.469, 0.025, -0.240 + keytar_snug_z)
	var kt_neck_h := Vector3(0.221, 0.043, 0.027) if using_forma_keytar else Vector3(0.213, 0.093, 0.052)

	var n_sub := 2
	var dt_sub := clampf(delta, 0.001, 0.033) / float(n_sub)
	var g_step := g_skel * (dt_sub * dt_sub)
	var damping := 0.96
	var stretch_k := 0.88
	var bend_k := 0.05
	var carry_frac := 0.72 / float(n_sub)

	for _sub in range(n_sub):
		for p in range(_n_part):
			var pin := _pin[p]
			var sp := _skin_pos[p]
			if pin >= 0.999:
				_prev_pos[p] = sp
				_pos[p] = sp
			else:
				var d_skin := sp - _prev_skin_pos[p]
				if d_skin.length_squared() > 0.18 * 0.18:
					d_skin = d_skin.normalized() * 0.18
				var carry := d_skin * carry_frac
				var cur := _pos[p] + carry
				var vel := (_pos[p] - _prev_pos[p]) * damping
				_prev_pos[p] = cur
				var nxt := cur + vel + g_step
				nxt = nxt.lerp(sp, 0.004 * (1.0 - pin) + pin * 0.85)
				_pos[p] = nxt

		# 2 Gauss-Seidel stretch passes
		for _gs in range(2):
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

			if _zone == "sleeves":
				pt = _resolve_all_sleeve_obstacles(
					pt, p,
					has_torso, torso_a, torso_b,
					has_head, head_c,
					has_ll, lla_leg, llb_leg,
					has_rl, rla_leg, rlb_leg,
					check_keytar, kt_xform, kt_inv,
					kt_body_c, kt_body_h, kt_neck_c, kt_neck_h, keytar_mode,
					has_lu, lua, lla, has_lh, lha,
					has_ru, rua, rla, has_rh, rha
				)
			else:
				pt = _resolve_skirt_collisions(pt, has_pelvis, hips_p, spine_p, has_ll, lla_leg, llb_leg, has_rl, rla_leg, rlb_leg)

			_pos[p] = pt

	# Final post-substep clearance guarantee before mesh upload
	if _zone == "sleeves":
		for p in range(_n_part):
			if _pin[p] < 0.999:
				_pos[p] = _resolve_all_sleeve_obstacles(
					_pos[p], p,
					has_torso, torso_a, torso_b,
					has_head, head_c,
					has_ll, lla_leg, llb_leg,
					has_rl, rla_leg, rlb_leg,
					check_keytar, kt_xform, kt_inv,
					kt_body_c, kt_body_h, kt_neck_c, kt_neck_h, keytar_mode,
					has_lu, lua, lla, has_lh, lha,
					has_ru, rua, rla, has_rh, rha
				)
	else:
		for p in range(_n_part):
			if _pin[p] < 0.999:
				_pos[p] = _resolve_skirt_collisions(_pos[p], has_pelvis, hips_p, spine_p, has_ll, lla_leg, llb_leg, has_rl, rla_leg, rlb_leg)

	_prev_skin_pos = _skin_pos.duplicate()
	_upload_mesh()


func _capsule_pen(pt: Vector3, a: Vector3, b: Vector3, radius: float) -> float:
	var cp := _closest_point_on_segment(pt, a, b)
	return maxf(0.0, radius - pt.distance_to(cp))


func _obb_pen(pt_sp: Vector3, center_k: Vector3, half_k: Vector3) -> float:
	var p_k := _r_tilt_t * pt_sp
	var d := p_k - center_k
	if absf(d.x) >= half_k.x or absf(d.y) >= half_k.y or absf(d.z) >= half_k.z:
		return 0.0
	var px := half_k.x - absf(d.x)
	var py := half_k.y - absf(d.y)
	var pz := half_k.z - absf(d.z)
	return minf(px, minf(py, pz))


func measure_max_penetration(keytar_mode: String = "none", keytar_snug_z: float = 0.04, using_forma_keytar: bool = false) -> Dictionary:
	var out := {"arm": 0.0, "torso": 0.0, "keytar": 0.0, "leg": 0.0}
	if _skeleton == null or _n_part == 0:
		return out

	var torso_top_key := "Chest" if _bone_idx.has("Chest") else "UpperChest"
	var has_torso := _bone_idx.has("Hips") and _bone_idx.has(torso_top_key)
	var torso_a := (_skeleton.get_bone_global_pose(_bone_idx["Hips"]).origin + Vector3(0.0, 0.0, -0.015)) if has_torso else Vector3.ZERO
	var torso_b := (_skeleton.get_bone_global_pose(_bone_idx[torso_top_key]).origin + Vector3(0.0, 0.0, -0.015)) if has_torso else Vector3.ZERO
	var has_pelvis := _bone_idx.has("Hips") and _bone_idx.has("Spine")
	var hips_p := _skeleton.get_bone_global_pose(_bone_idx["Hips"]).origin if has_pelvis else Vector3.ZERO
	var spine_p := _skeleton.get_bone_global_pose(_bone_idx["Spine"]).origin if has_pelvis else Vector3.ZERO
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

	var check_keytar := (_zone == "sleeves") and (keytar_mode == "front" or keytar_mode == "back") and _bone_idx.has("Spine")
	var kt_inv := Transform3D.IDENTITY
	if check_keytar:
		var kt_xform := _get_keytar_spine_frame()
		if keytar_mode == "back":
			if using_forma_keytar:
				kt_xform = kt_xform * Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, 0.06, 0.03))
			else:
				kt_xform = kt_xform * Transform3D(Basis(Vector3.UP, PI), Vector3(0.0, -0.06, 0.06))
		kt_inv = kt_xform.affine_inverse()
	var kt_body_c := Vector3(0.050, -0.015, -0.176) if using_forma_keytar else Vector3(0.053, -0.020, -0.236 + keytar_snug_z)
	var kt_body_h := Vector3(0.276, 0.115, 0.035) if using_forma_keytar else Vector3(0.313, 0.136, 0.106)
	var kt_neck_c := Vector3(-0.405, 0.002, -0.175) if using_forma_keytar else Vector3(-0.469, 0.025, -0.240 + keytar_snug_z)
	var kt_neck_h := Vector3(0.221, 0.043, 0.027) if using_forma_keytar else Vector3(0.213, 0.093, 0.052)

	var max_arm := 0.0
	var max_torso := 0.0
	var max_keytar := 0.0
	var max_leg := 0.0
	for p in range(_n_part):
		if _pin[p] >= 0.999:
			continue
		var pt := _pos[p]
		if _zone == "sleeves":
			var side := _part_arm_side[p]
			if side == -1:
				if (has_ru or has_rh) and (pt - rla).length_squared() < 0.34 * 0.34:
					if has_ru:
						max_arm = maxf(max_arm, _capsule_pen(pt, rua, rla, 0.040))
					if has_rh:
						max_arm = maxf(max_arm, _capsule_pen(pt, rla, rha, 0.038))
				if has_lu:
					max_arm = maxf(max_arm, _capsule_pen(pt, lua, lla, 0.052))
					max_arm = maxf(max_arm, maxf(0.0, 0.054 - pt.distance_to(lla)))
				if has_lh:
					max_arm = maxf(max_arm, _capsule_pen(pt, lla, lha, 0.050))
					max_arm = maxf(max_arm, maxf(0.0, 0.044 - pt.distance_to(lha)))
			else:
				if (has_lu or has_lh) and (pt - lla).length_squared() < 0.34 * 0.34:
					if has_lu:
						max_arm = maxf(max_arm, _capsule_pen(pt, lua, lla, 0.040))
					if has_lh:
						max_arm = maxf(max_arm, _capsule_pen(pt, lla, lha, 0.038))
				if has_ru:
					max_arm = maxf(max_arm, _capsule_pen(pt, rua, rla, 0.052))
					max_arm = maxf(max_arm, maxf(0.0, 0.054 - pt.distance_to(rla)))
				if has_rh:
					max_arm = maxf(max_arm, _capsule_pen(pt, rla, rha, 0.050))
					max_arm = maxf(max_arm, maxf(0.0, 0.044 - pt.distance_to(rha)))
			if has_torso:
				max_torso = maxf(max_torso, _capsule_pen(pt, torso_a, torso_b, 0.082))
			if has_head and pt.y > head_c.y - 0.14:
				max_torso = maxf(max_torso, maxf(0.0, 0.125 - pt.distance_to(head_c)))
			if has_ll and pt.y < lla_leg.y + 0.08:
				max_torso = maxf(max_torso, _capsule_pen(pt, lla_leg, llb_leg, 0.074))
			if has_rl and pt.y < rla_leg.y + 0.08:
				max_torso = maxf(max_torso, _capsule_pen(pt, rla_leg, rlb_leg, 0.074))
			if check_keytar:
				var p_sp := kt_inv * pt
				max_keytar = maxf(max_keytar, _obb_pen(p_sp, kt_body_c, kt_body_h))
				max_keytar = maxf(max_keytar, _obb_pen(p_sp, kt_neck_c, kt_neck_h))
		else:
			if has_pelvis:
				max_leg = maxf(max_leg, _capsule_pen(pt, hips_p, spine_p, 0.104))
			if has_ll:
				max_leg = maxf(max_leg, maxf(0.0, 0.078 - pt.distance_to(lla_leg)))
				max_leg = maxf(max_leg, _capsule_pen(pt, lla_leg, llb_leg, 0.074))
			if has_rl:
				max_leg = maxf(max_leg, maxf(0.0, 0.078 - pt.distance_to(rla_leg)))
				max_leg = maxf(max_leg, _capsule_pen(pt, rla_leg, rlb_leg, 0.074))

	out["arm"] = max_arm
	out["torso"] = max_torso
	out["keytar"] = max_keytar
	out["leg"] = max_leg
	return out


func _upload_mesh() -> void:
	for p in range(_n_part):
		_normals[p] = Vector3.ZERO

	for tri_p in _tri_p_surfs:
		var tarr: PackedInt32Array = tri_p
		for ti in range(0, tarr.size(), 3):
			var p0 := tarr[ti]
			var p1 := tarr[ti + 1]
			var p2 := tarr[ti + 2]
			var e1 := _pos[p1] - _pos[p0]
			var e2 := _pos[p2] - _pos[p0]
			var fn := e2.cross(e1)
			_normals[p0] += fn
			_normals[p1] += fn
			_normals[p2] += fn

	for p in range(_n_part):
		var n := _normals[p]
		if n.length_squared() > 1e-10:
			_normals[p] = n.normalized()
		else:
			_normals[p] = Vector3.ZERO

	# Fallback normals for any surface-1-only boundary particles
	if _all_tri_p_surfs.size() > _tri_p_surfs.size():
		var need_fb := false
		for p in range(_n_part):
			if _normals[p] == Vector3.ZERO:
				need_fb = true
				break
		if need_fb:
			for si in range(_tri_p_surfs.size(), _all_tri_p_surfs.size()):
				var tarr: PackedInt32Array = _all_tri_p_surfs[si]
				for ti in range(0, tarr.size(), 3):
					var p0 := tarr[ti]
					var p1 := tarr[ti + 1]
					var p2 := tarr[ti + 2]
					if _normals[p0] == Vector3.ZERO or _normals[p1] == Vector3.ZERO or _normals[p2] == Vector3.ZERO:
						var fn := (_pos[p2] - _pos[p0]).cross(_pos[p1] - _pos[p0])
						if _normals[p0].length_squared() < 1e-10:
							_normals[p0] += fn
						if _normals[p1].length_squared() < 1e-10:
							_normals[p1] += fn
						if _normals[p2].length_squared() < 1e-10:
							_normals[p2] += fn
			for p in range(_n_part):
				var n := _normals[p]
				_normals[p] = n.normalized() if n.length_squared() > 1e-10 else Vector3.UP
	else:
		for p in range(_n_part):
			if _normals[p] == Vector3.ZERO:
				_normals[p] = Vector3.UP

	_mesh.clear_surfaces()
	for si in range(_surf_count):
		var v2p: PackedInt32Array = _v2ps[si]
		var ov: PackedVector3Array = _out_vs[si]
		var on: PackedVector3Array = _out_ns[si]
		var off := 0.0
		if _zone == "sleeves":
			off = 0.0010 if si == 0 else -0.0010
		for i in range(v2p.size()):
			var p := v2p[i]
			var n := _normals[p]
			ov[i] = _pos[p] + n * off
			on[i] = n

		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = ov
		arr[Mesh.ARRAY_NORMAL] = on
		arr[Mesh.ARRAY_TEX_UV] = _uvs[si]
		arr[Mesh.ARRAY_INDEX] = _idxs[si]
		_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
		if _mats[si] != null:
			_mesh.surface_set_material(si, _mats[si])
